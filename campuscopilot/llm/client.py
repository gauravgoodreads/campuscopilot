"""OpenAI-compatible chat client targeting Groq.

Handles 429 rate limits with exponential backoff plus jitter, honouring the
Retry-After header when Groq supplies one. Callers get a typed exception when
the LLM is genuinely unavailable so they can take a degradation path rather
than emitting a fabricated answer.
"""

from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..config import Config, get_config

log = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    """Raised when the LLM cannot be reached or refuses the request."""


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0
    retries: int = 0
    rate_limit_sleep_s: float = 0.0


@dataclass
class ChatResponse:
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient:
    """Minimal chat-completions client with tool-calling support."""

    def __init__(self, config: Config | None = None, api_key: str | None = None) -> None:
        self.cfg = config or get_config()
        self._api_key = api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")
        self.model = self.cfg.llm_model
        self.usage = LLMUsage()
        self._client = httpx.Client(timeout=self.cfg.llm_timeout)

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def list_models(self) -> list[str]:
        resp = self._client.get(
            f"{self.cfg.llm_base_url}/models",
            headers={"Authorization": f"Bearer {self._api_key}"},
        )
        resp.raise_for_status()
        return sorted(m["id"] for m in resp.json().get("data", []))

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResponse:
        """One chat-completions call, retrying transient failures.

        Raises:
            LLMUnavailable: no API key, or all retries exhausted.
        """
        if not self._api_key:
            raise LLMUnavailable("GROQ_API_KEY is not set")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.cfg.llm_temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if response_format:
            payload["response_format"] = response_format

        url = f"{self.cfg.llm_base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        last_error = "unknown error"

        for attempt in range(self.cfg.llm_max_retries):
            try:
                self.usage.requests += 1
                resp = self._client.post(url, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"transport error: {exc}"
                delay = self._backoff(attempt)
                log.warning("llm transport error, retrying",
                            extra={"attempt": attempt, "sleep_s": delay, "error": str(exc)})
                self.usage.retries += 1
                time.sleep(delay)
                continue

            if resp.status_code == 200:
                return self._parse(resp.json())

            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = resp.headers.get("retry-after")
                try:
                    delay = float(retry_after) if retry_after else self._backoff(attempt)
                except ValueError:
                    delay = self._backoff(attempt)
                # Cap so a long server-side hint cannot stall an eval run.
                delay = min(delay, 60.0)
                self.usage.retries += 1
                self.usage.rate_limit_sleep_s += delay
                log.warning(
                    "llm rate limited or server error, backing off",
                    extra={"status": resp.status_code, "attempt": attempt, "sleep_s": delay},
                )
                time.sleep(delay)
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                continue

            # 4xx other than 429 will not succeed on retry.
            raise LLMUnavailable(f"HTTP {resp.status_code}: {resp.text[:300]}")

        raise LLMUnavailable(f"exhausted {self.cfg.llm_max_retries} retries: {last_error}")

    @staticmethod
    def _backoff(attempt: int) -> float:
        return min(2.0 ** attempt, 32.0) + random.uniform(0.0, 1.0)

    def _parse(self, body: dict[str, Any]) -> ChatResponse:
        usage = body.get("usage") or {}
        self.usage.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        self.usage.completion_tokens += int(usage.get("completion_tokens", 0) or 0)

        choice = (body.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        return ChatResponse(
            content=message.get("content") or "",
            tool_calls=message.get("tool_calls") or [],
            finish_reason=choice.get("finish_reason") or "stop",
            raw=body,
        )

    def close(self) -> None:
        self._client.close()
