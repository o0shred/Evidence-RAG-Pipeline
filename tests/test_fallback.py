import json
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.requests import Request

from backend import agent, fallback, main
from backend.config import Settings
from backend.models import ChatRequest


@pytest.fixture
def enabled(monkeypatch):
    settings = Settings(_env_file=None, ai_fallback_enabled=True)
    monkeypatch.setattr(fallback, "get_settings", lambda: settings)
    monkeypatch.setattr(fallback.shutil, "which", lambda _: "codex.exe")
    return settings


@pytest.mark.asyncio
async def test_disabled_fallback_never_launches_cli(monkeypatch):
    monkeypatch.setattr(
        fallback, "get_settings", lambda: Settings(_env_file=None, ai_fallback_enabled=False)
    )
    assert await fallback.generate_codex_fallback("question") == (None, "disabled")


@pytest.mark.asyncio
async def test_missing_cli_retains_abstention(enabled, monkeypatch):
    monkeypatch.setattr(fallback.shutil, "which", lambda _: None)
    assert await fallback.generate_codex_fallback("question") == (None, "not_configured")


@pytest.mark.asyncio
async def test_success_returns_answer_without_visible_prefix(enabled, monkeypatch):
    monkeypatch.setattr(fallback, "_run_codex", lambda *args: "A general knowledge answer.")
    answer, status = await fallback.generate_codex_fallback("question")
    assert status == "used"
    assert answer == "A general knowledge answer."


@pytest.mark.asyncio
async def test_timeout_returns_failed_status(enabled, monkeypatch):
    def timeout(*args):
        raise subprocess.TimeoutExpired("codex", 1)

    monkeypatch.setattr(fallback, "_run_codex", timeout)
    assert await fallback.generate_codex_fallback("question") == (None, "failed")


@pytest.mark.parametrize("extra", [[], [{"type": "turn.failed"}]])
def test_cli_requires_completed_turn(monkeypatch, extra):
    events = [{"type": "item.completed", "item": {"type": "agent_message", "text": "Hi"}}]
    events += extra
    monkeypatch.setattr(
        fallback.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="\n".join(json.dumps(e) for e in events)
        ),
    )
    assert fallback._run_codex("codex", "question", 1) is None


def test_cli_is_isolated_and_question_passed_on_stdin(monkeypatch):
    def run(args, **kwargs):
        assert "--ignore-user-config" in args
        assert "--ephemeral" in args
        assert "read-only" in args
        assert "features.shell_tool=false" in args
        assert "features.apps=false" in args
        assert "features.multi_agent=false" in args
        assert args[-1] == "-"
        assert '"question"' in kwargs["input"]
        assert "shell" not in kwargs
        events = [
            {"type": "item.completed", "item": {"type": "agent_message", "text": "Answer"}},
            {"type": "turn.completed"},
        ]
        return SimpleNamespace(returncode=0, stdout="\n".join(json.dumps(e) for e in events))

    monkeypatch.setattr(fallback.subprocess, "run", run)
    assert fallback._run_codex("codex", "question", 1) == "Answer"


@pytest.mark.asyncio
async def test_retrieval_failure_returns_fallback_without_wikipedia_sources(monkeypatch):
    monkeypatch.setattr(
        agent, "generate_codex_fallback", AsyncMock(return_value=("AI fallback answer", "used"))
    )
    result = await agent.node_generate_from_web(
        {"query": "question", "documents": [], "retrieval_status": "unavailable"}
    )
    assert result["attribution"] == "external_model_fallback"
    assert result["documents"] == []
    assert result["citation_map"] == {}
    assert result["provenance_score"] == 0
    assert result["guardrails_applied"] is False


@pytest.mark.asyncio
async def test_grounding_failure_uses_codex_instead_of_abstaining(monkeypatch):
    generate = AsyncMock(return_value=("A useful answer.", "used"))
    monkeypatch.setattr(agent, "generate_codex_fallback", generate)
    result = await agent.node_generate_from_web(
        {"query": "question", "documents": [{"content": "evidence"}]}
    )
    generate.assert_awaited_once_with("question")
    assert result["generation"] == "A useful answer."
    assert result["attribution"] == "external_model_fallback"
    assert result["documents"] == []
    assert result["citation_map"] == {}


@pytest.mark.parametrize("steps", [1, 99])
def test_exhausted_answer_quality_routes_to_codex(steps):
    assert (
        agent.route_after_answer_quality(
            {"answer_grade": "not_useful", "answer_retries": 99, "steps": steps}
        )
        == "generate_from_web"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("database error"), TimeoutError()])
async def test_api_database_errors_also_use_codex(monkeypatch, failure):
    class BrokenGraph:
        async def astream(self, *args, **kwargs):
            raise failure
            yield

    monkeypatch.setattr(agent, "agent_app", BrokenGraph())
    monkeypatch.setattr(
        agent, "generate_codex_fallback", AsyncMock(return_value=("Answer from Codex.", "used"))
    )
    monkeypatch.setattr(main, "_check_request_access", lambda _: None)
    monkeypatch.setattr(main, "cache_lookup", AsyncMock(return_value=(None, None)))
    from backend import llmops

    monkeypatch.setattr(llmops, "get_langfuse_handler", lambda **kwargs: None)
    request = Request({"type": "http", "method": "POST", "path": "/chat", "headers": []})
    response = await main.chat_endpoint(request, ChatRequest(query="question"))
    events = [event async for event in response.body_iterator]
    final = next(json.loads(e["data"]) for e in events if e["event"] == "final")
    assert final["answer"] == "Answer from Codex."
    assert final["metadata"]["answer_provider"] == "codex_subscription"


@pytest.mark.asyncio
async def test_api_returns_fallback_metadata_and_does_not_cache(monkeypatch):
    class FakeGraph:
        async def astream(self, *args, **kwargs):
            yield {
                "generate_from_web": {
                    "generation": "AI fallback answer",
                    "documents": [],
                    "attribution": "external_model_fallback",
                    "fallback_status": "used",
                    "answer_provider": "codex_subscription",
                    "provenance_score": 0.0,
                }
            }

    monkeypatch.setattr(agent, "agent_app", FakeGraph())
    monkeypatch.setattr(main, "_check_request_access", lambda _: None)
    monkeypatch.setattr(main, "cache_lookup", AsyncMock(return_value=(None, None)))
    cache = AsyncMock()
    monkeypatch.setattr(main, "cache_store", cache)
    from backend import llmops

    monkeypatch.setattr(llmops, "get_langfuse_handler", lambda **kwargs: None)
    request = Request({"type": "http", "method": "POST", "path": "/chat", "headers": []})
    response = await main.chat_endpoint(request, ChatRequest(query="question"))
    events = [event async for event in response.body_iterator]
    final = next(json.loads(e["data"]) for e in events if e["event"] == "final")
    assert final["metadata"]["fallback_status"] == "used"
    assert final["metadata"]["answer_provider"] == "codex_subscription"
    assert final["sources"] == []
    cache.assert_not_called()
