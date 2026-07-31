"""Agent behaviour: tool calling, abstention and graceful degradation.

The LLM is stubbed throughout, so these tests never touch the network.
"""

from __future__ import annotations

import json

import pytest

from campuscopilot.eval.calibrate import calibrate_threshold
from campuscopilot.llm.client import ChatResponse, LLMUnavailable
from campuscopilot.rag.agent import ABSTAIN_MESSAGE, Agent
from campuscopilot.rag.confidence import score_confidence
from campuscopilot.rag.retriever import Retriever


class StubLLM:
    """Returns a scripted sequence of ChatResponses and records the calls."""

    def __init__(self, responses: list[ChatResponse]):
        self._responses = list(responses)
        self.calls: list[dict] = []

        class _Usage:
            requests = retries = prompt_tokens = completion_tokens = 0
            rate_limit_sleep_s = 0.0

        self.usage = _Usage()

    def chat(self, messages, tools=None, **kwargs) -> ChatResponse:
        self.calls.append({"messages": messages, "tools": tools})
        if not self._responses:
            return ChatResponse(content="no more scripted responses")
        return self._responses.pop(0)

    def close(self) -> None:
        pass


class FailingLLM:
    def __init__(self):
        class _Usage:
            requests = retries = prompt_tokens = completion_tokens = 0
            rate_limit_sleep_s = 0.0

        self.usage = _Usage()

    def chat(self, *args, **kwargs):
        raise LLMUnavailable("stubbed outage")

    def close(self) -> None:
        pass


def make_agent(store, embedder, config, llm) -> Agent:
    retriever = Retriever(store, embedder, config)
    return Agent(store, retriever, embedder, llm, config)


GOOD_ANSWER = (
    "The Transformer relies entirely on self attention mechanisms to draw global "
    "dependencies between input and output [Attention_Is_All_You_Need.pdf p.2]."
)


def test_agent_returns_a_cited_answer(store, embedder, config):
    config.abstain_threshold = 0.0
    agent = make_agent(store, embedder, config, StubLLM([ChatResponse(content=GOOD_ANSWER)]))

    result = agent.answer("What does the Transformer rely on?")

    assert result.abstained is False
    assert result.citations == ["[Attention_Is_All_You_Need.pdf p.2]"]
    assert result.degraded is False
    assert result.latency_ms >= 0


def test_agent_executes_a_tool_call_then_answers(store, embedder, config):
    config.abstain_threshold = 0.0
    tool_response = ChatResponse(
        content="",
        tool_calls=[
            {
                "id": "call_1",
                "function": {
                    "name": "search_docs",
                    "arguments": json.dumps({"query": "self attention", "top_k": 3}),
                },
            }
        ],
    )
    llm = StubLLM([tool_response, ChatResponse(content=GOOD_ANSWER)])
    agent = make_agent(store, embedder, config, llm)

    result = agent.answer("What does the Transformer rely on?")

    assert [c["name"] for c in result.tool_calls] == ["search_docs"]
    assert len(llm.calls) == 2
    # The tool result must be fed back to the model.
    assert any(m.get("role") == "tool" for m in llm.calls[1]["messages"])
    assert result.abstained is False


def test_low_confidence_question_abstains_before_calling_the_llm(store, embedder, config):
    config.abstain_threshold = 0.99
    llm = StubLLM([ChatResponse(content="should never be used")])
    agent = make_agent(store, embedder, config, llm)

    result = agent.answer("What is the offside rule in association football?")

    assert result.abstained is True
    assert result.answer == ABSTAIN_MESSAGE
    assert llm.calls == [], "abstain path must not spend an LLM call"


def test_grounding_disabled_skips_the_abstain_gate(store, embedder, config):
    config.abstain_threshold = 0.99
    llm = StubLLM([ChatResponse(content="An uncited answer about football tactics.")])
    agent = make_agent(store, embedder, config, llm)

    result = agent.answer("What is the offside rule?", grounding=False)

    assert result.abstained is False
    assert len(llm.calls) == 1


def test_answer_with_only_unresolvable_citations_is_forced_to_abstain(
    store, embedder, config
):
    config.abstain_threshold = 0.0
    llm = StubLLM([ChatResponse(content="A confident claim [Nonexistent_Paper.pdf p.7].")])
    agent = make_agent(store, embedder, config, llm)

    result = agent.answer("What does the Transformer rely on?")

    assert result.abstained is True
    assert result.answer == ABSTAIN_MESSAGE


def test_uncited_answer_is_forced_to_abstain_when_grounding_is_on(store, embedder, config):
    config.abstain_threshold = 0.0
    llm = StubLLM([ChatResponse(content="The Transformer uses attention everywhere.")])
    agent = make_agent(store, embedder, config, llm)

    assert agent.answer("What does the Transformer rely on?").abstained is True


def test_llm_outage_degrades_to_extractive_answer(store, embedder, config):
    config.abstain_threshold = 0.0
    agent = make_agent(store, embedder, config, FailingLLM())

    result = agent.answer("What does the Transformer rely on?")

    assert result.degraded is True
    assert result.error == "stubbed outage"
    assert "LLM generation is unavailable" in result.answer
    assert result.citations, "the degraded path must still cite its sources"


def test_session_memory_is_persisted_and_replayed(store, embedder, config):
    config.abstain_threshold = 0.0
    llm = StubLLM([ChatResponse(content=GOOD_ANSWER), ChatResponse(content=GOOD_ANSWER)])
    agent = make_agent(store, embedder, config, llm)

    agent.answer("First question about attention?", session_id="sess-1")
    agent.answer("And the follow up?", session_id="sess-1")

    messages = store.get_messages("sess-1")
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    # The second call must have seen the first turn as history.
    second_call_contents = [m.get("content") for m in llm.calls[1]["messages"]]
    assert "First question about attention?" in second_call_contents


def test_answer_serialises_to_json_safe_dict(store, embedder, config):
    config.abstain_threshold = 0.0
    agent = make_agent(store, embedder, config, StubLLM([ChatResponse(content=GOOD_ANSWER)]))

    payload = agent.answer("What does the Transformer rely on?").as_dict()
    json.dumps(payload)

    assert set(payload) >= {"answer", "abstained", "confidence", "citations", "latency_ms"}


# --- confidence and calibration -------------------------------------------


def test_confidence_is_higher_for_an_on_topic_query(store, embedder, config):
    retriever = Retriever(store, embedder, config)
    on_topic = score_confidence(
        "self attention mechanisms",
        retriever.retrieve("self attention mechanisms", top_k=3).hits,
        embedder,
    )
    off_topic = score_confidence(
        "medieval crop rotation practices",
        retriever.retrieve("medieval crop rotation practices", top_k=3).hits,
        embedder,
    )
    assert on_topic.score > off_topic.score


def test_confidence_of_no_evidence_is_zero(embedder):
    report = score_confidence("anything", [], embedder)
    assert report.score == 0.0
    assert report.n_evidence == 0


def test_calibration_picks_a_separating_threshold():
    result = calibrate_threshold(
        in_scope_scores=[0.8, 0.75, 0.9, 0.85],
        out_of_scope_scores=[0.1, 0.2, 0.15, 0.05],
    )
    assert 0.2 < result.threshold <= 0.75
    assert result.calibration_balanced_accuracy == 1.0


def test_calibration_requires_both_classes():
    with pytest.raises(ValueError):
        calibrate_threshold([0.5], [])
