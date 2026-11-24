"""Environment-driven configuration for CampusCopilot."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_DOTENV_LOADED = False


def load_dotenv(path: str | Path = ".env") -> None:
    """Populate os.environ from a .env file without clobbering real env vars.

    Variables already exported in the shell win, so CI and container settings
    always override the local file.
    """
    global _DOTENV_LOADED
    env_path = Path(path)
    if _DOTENV_LOADED or not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
    _DOTENV_LOADED = True


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Config:
    """All tunable knobs, resolved from environment variables."""

    # --- storage ---
    store_backend: str = field(
        default_factory=lambda: _env_str("CC_STORE_BACKEND", "postgres")
    )
    pg_dsn: str = field(
        default_factory=lambda: _env_str(
            "CC_PG_DSN", "postgresql://campus:campus@localhost:55432/campuscopilot"
        )
    )
    sqlite_path: str = field(
        default_factory=lambda: _env_str("CC_SQLITE_PATH", "data/campuscopilot.sqlite3")
    )

    # --- corpus / ingestion ---
    corpus_dir: str = field(default_factory=lambda: _env_str("CC_CORPUS_DIR", "data/corpus"))
    manifest_path: str = field(
        default_factory=lambda: _env_str("CC_MANIFEST", "data/manifest.json")
    )
    chunk_tokens: int = field(default_factory=lambda: _env_int("CC_CHUNK_TOKENS", 160))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CC_CHUNK_OVERLAP", 32))
    min_chunk_tokens: int = field(default_factory=lambda: _env_int("CC_MIN_CHUNK_TOKENS", 30))

    # --- embeddings ---
    embedding_model: str = field(
        default_factory=lambda: _env_str("CC_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    embedding_backend: str = field(
        default_factory=lambda: _env_str("CC_EMBED_BACKEND", "sentence-transformers")
    )
    embedding_batch_size: int = field(default_factory=lambda: _env_int("CC_EMBED_BATCH", 64))

    # --- retrieval ---
    top_k: int = field(default_factory=lambda: _env_int("CC_TOP_K", 10))
    candidate_k: int = field(default_factory=lambda: _env_int("CC_CANDIDATE_K", 50))
    rerank_enabled: bool = field(default_factory=lambda: _env_bool("CC_RERANK", True))
    rrf_k: int = field(default_factory=lambda: _env_int("CC_RRF_K", 60))

    # --- generation / grounding ---
    llm_model: str = field(
        default_factory=lambda: _env_str("CC_LLM_MODEL", "llama-3.3-70b-versatile")
    )
    llm_base_url: str = field(
        default_factory=lambda: _env_str("CC_LLM_BASE_URL", "https://api.groq.com/openai/v1")
    )
    llm_temperature: float = field(default_factory=lambda: _env_float("CC_LLM_TEMPERATURE", 0.0))
    llm_max_retries: int = field(default_factory=lambda: _env_int("CC_LLM_MAX_RETRIES", 6))
    llm_timeout: float = field(default_factory=lambda: _env_float("CC_LLM_TIMEOUT", 90.0))
    max_tool_iterations: int = field(default_factory=lambda: _env_int("CC_MAX_TOOL_ITERS", 4))

    # Abstain threshold on the confidence score in [0, 1]. Calibrated from data
    # by campuscopilot/eval/calibrate.py; see results/SUMMARY.md.
    abstain_threshold: float = field(
        default_factory=lambda: _env_float("CC_ABSTAIN_THRESHOLD", 0.35)
    )
    grounding_enforced: bool = field(default_factory=lambda: _env_bool("CC_GROUNDING", True))

    # --- ops ---
    log_level: str = field(default_factory=lambda: _env_str("CC_LOG_LEVEL", "INFO"))

    @property
    def groq_api_key(self) -> str:
        """Read the API key lazily so it is never captured in a dataclass repr."""
        return os.environ.get("GROQ_API_KEY", "")

    def resolve(self, path_str: str) -> Path:
        return Path(path_str).expanduser()


_config: Config | None = None


def get_config(refresh: bool = False) -> Config:
    """Process-wide config singleton."""
    global _config
    if _config is None or refresh:
        load_dotenv()
        _config = Config()
    return _config
