"""
Tests for Phase 9: Streaming LLM responses and SSE API endpoint.

Covers:
- `stream_llm()` unit tests across OpenAI, Anthropic, Gemini, and unsupported providers
- `POST /repos/ask/stream` FastAPI SSE endpoint tests (token events, done payload, error handling)
- CLI `cmd_ask` streaming vs non-streaming execution
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from codelens.app.api.main import app
from codelens.app.llm_client import stream_llm
from codelens.app.retrieval import RetrievedChunk


# ── Fixtures & Helpers ────────────────────────────────────────────────────────

@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def make_dummy_chunk(i: int = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk_{i}",
        file_path="src/main.py",
        start_line=10,
        end_line=25,
        language="python",
        content="def hello():\n    return 'world'",
        distance=0.15,
        symbol_name="hello",
        symbol_type="function",
        parent_class="",
    )


# ── stream_llm unit tests ─────────────────────────────────────────────────────

def test_stream_llm_unsupported_provider():
    with pytest.raises(ValueError, match="Unsupported LLM provider: 'unknown'"):
        list(stream_llm(prompt="hi", provider="unknown"))


def test_stream_openai_mock():
    mock_chunk1 = MagicMock()
    mock_chunk1.choices = [MagicMock(delta=MagicMock(content="Hello"))]
    mock_chunk2 = MagicMock()
    mock_chunk2.choices = [MagicMock(delta=MagicMock(content=" world"))]
    mock_chunk3 = MagicMock()
    mock_chunk3.choices = [MagicMock(delta=MagicMock(content=None))]  # finish chunk

    mock_client = MagicMock()
    mock_context = MagicMock()
    mock_context.__enter__.return_value = [mock_chunk1, mock_chunk2, mock_chunk3]
    mock_client.chat.completions.create.return_value = mock_context

    with patch("openai.OpenAI", return_value=mock_client):
        tokens = list(
            stream_llm(
                prompt="Say hello",
                provider="openai",
                api_key="sk-test",
            )
        )

    assert tokens == ["Hello", " world"]


def test_stream_anthropic_mock():
    mock_stream = MagicMock()
    mock_stream.text_stream = iter(["Claude", " says", " hi"])

    mock_context = MagicMock()
    mock_context.__enter__.return_value = mock_stream

    mock_client = MagicMock()
    mock_client.messages.stream.return_value = mock_context

    mock_anthropic = MagicMock()
    mock_anthropic.Anthropic.return_value = mock_client

    with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
        tokens = list(
            stream_llm(
                prompt="Say hi",
                provider="anthropic",
                api_key="ant-test",
            )
        )

    assert tokens == ["Claude", " says", " hi"]


def test_stream_anthropic_missing_package():
    with patch.dict("sys.modules", {"anthropic": None}):
        with pytest.raises(ImportError, match="The 'anthropic' package is required"):
            list(stream_llm(prompt="hi", provider="anthropic", api_key="test"))


def test_stream_gemini_mock():
    chunk1 = MagicMock(text="Gemini ")
    chunk2 = MagicMock(text="response")
    chunk3 = MagicMock(text="")

    mock_model = MagicMock()
    mock_model.generate_content.return_value = [chunk1, chunk2, chunk3]

    mock_genai = MagicMock()
    mock_genai.GenerativeModel.return_value = mock_model

    with patch.dict("sys.modules", {"google.generativeai": mock_genai}):
        tokens = list(
            stream_llm(
                prompt="Explain physics",
                provider="gemini",
                api_key="gem-test",
            )
        )

    assert tokens == ["Gemini ", "response"]


def test_stream_gemini_missing_package():
    with patch.dict("sys.modules", {"google.generativeai": None}):
        with pytest.raises(ImportError, match="The 'google-generativeai' package is required"):
            list(stream_llm(prompt="hi", provider="gemini", api_key="test"))


# ── POST /repos/ask/stream API endpoint tests ─────────────────────────────────

def test_ask_stream_invalid_repo_url(client: TestClient):
    response = client.post(
        "/repos/ask/stream",
        json={"repo_url": "not-a-valid-github-url", "question": "What is this?"},
    )
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_repo_url"


def test_ask_stream_invalid_retrieval_mode(client: TestClient):
    response = client.post(
        "/repos/ask/stream",
        json={
            "repo_url": "https://github.com/pallets/click",
            "question": "What is this?",
            "retrieval_mode": "magic",
        },
    )
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_retrieval_mode"


def test_ask_stream_repo_not_indexed(client: TestClient):
    with patch("codelens.app.api.routes._make_retriever") as mock_make:
        mock_retriever = MagicMock()
        mock_retriever.query.return_value = []
        mock_make.return_value = (MagicMock(), MagicMock(), mock_retriever)

        response = client.post(
            "/repos/ask/stream",
            json={
                "repo_url": "https://github.com/pallets/click",
                "question": "How does it parse?",
            },
        )

    assert response.status_code == 404
    assert response.json()["error"] == "repo_not_indexed"


def test_ask_stream_success_sse_events(client: TestClient):
    chunk = make_dummy_chunk(1)

    with patch("codelens.app.api.routes._make_retriever") as mock_make:
        mock_retriever = MagicMock()
        mock_retriever.query.return_value = [chunk]
        mock_make.return_value = (MagicMock(), MagicMock(), mock_retriever)

        with patch("codelens.app.api.routes.stream_llm", return_value=iter(["Click ", "uses ", "decorators."])):
            response = client.post(
                "/repos/ask/stream",
                json={
                    "repo_url": "https://github.com/pallets/click",
                    "question": "How does Click work?",
                },
            )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]

    lines = response.text.strip().split("\n\n")
    events = []
    for line in lines:
        if not line.strip():
            continue
        parts = line.split("\n")
        event_type = parts[0].replace("event: ", "").strip()
        data_json = json.loads(parts[1].replace("data: ", "").strip())
        events.append((event_type, data_json))

    # Should have 3 token events and 1 done event
    assert len(events) == 4

    assert events[0][0] == "token"
    assert events[0][1]["token"] == "Click "

    assert events[1][0] == "token"
    assert events[1][1]["token"] == "uses "

    assert events[2][0] == "token"
    assert events[2][1]["token"] == "decorators."

    done_event = events[3]
    assert done_event[0] == "done"
    assert done_event[1]["answer"] == "Click uses decorators."
    assert len(done_event[1]["sources"]) == 1
    assert done_event[1]["sources"][0]["symbol_name"] == "hello"
    assert done_event[1]["question"] == "How does Click work?"


def test_ask_stream_with_reranker(client: TestClient):
    chunk1 = make_dummy_chunk(1)
    chunk2 = make_dummy_chunk(2)

    with patch("codelens.app.api.routes._make_retriever") as mock_make:
        mock_retriever = MagicMock()
        mock_retriever.query.return_value = [chunk1, chunk2]
        mock_make.return_value = (MagicMock(), MagicMock(), mock_retriever)

        with patch("codelens.app.api.routes.CrossEncoderReranker") as mock_reranker_cls:
            mock_reranker = MagicMock()
            mock_reranker.rerank.return_value = [chunk2]
            mock_reranker_cls.return_value = mock_reranker

            with patch("codelens.app.api.routes.stream_llm", return_value=iter(["Reranked ", "answer."])):
                response = client.post(
                    "/repos/ask/stream",
                    json={
                        "repo_url": "https://github.com/pallets/click",
                        "question": "Test rerank?",
                        "use_reranker": True,
                    },
                )

    assert response.status_code == 200
    lines = [item for item in response.text.strip().split("\n\n") if item.strip()]
    done_part = lines[-1].split("\n")
    done_data = json.loads(done_part[1].replace("data: ", "").strip())

    assert done_data["reranked"] is True
    assert done_data["answer"] == "Reranked answer."
    assert len(done_data["sources"]) == 1
    assert done_data["sources"][0]["chunk_id"] == "chunk_2"


def test_ask_stream_llm_error_event(client: TestClient):
    chunk = make_dummy_chunk(1)

    def failing_stream(*args, **kwargs):
        yield "Initial"
        raise RuntimeError("API connection dropped")

    with patch("codelens.app.api.routes._make_retriever") as mock_make:
        mock_retriever = MagicMock()
        mock_retriever.query.return_value = [chunk]
        mock_make.return_value = (MagicMock(), MagicMock(), mock_retriever)

        with patch("codelens.app.api.routes.stream_llm", side_effect=failing_stream):
            response = client.post(
                "/repos/ask/stream",
                json={
                    "repo_url": "https://github.com/pallets/click",
                    "question": "Stream test with error",
                },
            )

    assert response.status_code == 200
    lines = [item for item in response.text.strip().split("\n\n") if item.strip()]
    assert len(lines) == 2

    # First event was token
    token_data = json.loads(lines[0].split("\n")[1].replace("data: ", ""))
    assert token_data["token"] == "Initial"

    # Second event was error
    error_event = lines[1].split("\n")
    assert error_event[0] == "event: error"
    error_data = json.loads(error_event[1].replace("data: ", ""))
    assert error_data["error"] == "stream_failed"
    assert "API connection dropped" in error_data["message"]


# ── CLI cmd_ask streaming tests ───────────────────────────────────────────────

def test_cli_cmd_ask_streaming_invoked():
    from argparse import Namespace
    from codelens.cli import cmd_ask

    args = Namespace(
        repo_url="https://github.com/pallets/click",
        question="How to use Click?",
        mode=None,
        no_rerank=True,
        no_stream=False,
    )

    chunk = make_dummy_chunk(1)

    with patch("codelens.cli.HybridRetriever") as mock_retriever_cls:
        mock_retriever = MagicMock()
        mock_retriever.query.return_value = [chunk]
        mock_retriever_cls.return_value = mock_retriever

        with patch("codelens.cli.stream_llm", return_value=iter(["Streamed ", "CLI"])) as mock_stream:
            with patch("codelens.cli.ask_llm") as mock_ask:
                cmd_ask(args)

    assert mock_stream.called
    assert not mock_ask.called


def test_cli_cmd_ask_no_stream_flag():
    from argparse import Namespace
    from codelens.cli import cmd_ask

    args = Namespace(
        repo_url="https://github.com/pallets/click",
        question="How to use Click?",
        mode=None,
        no_rerank=True,
        no_stream=True,
    )

    chunk = make_dummy_chunk(1)

    with patch("codelens.cli.HybridRetriever") as mock_retriever_cls:
        mock_retriever = MagicMock()
        mock_retriever.query.return_value = [chunk]
        mock_retriever_cls.return_value = mock_retriever

        with patch("codelens.cli.stream_llm") as mock_stream:
            with patch("codelens.cli.ask_llm", return_value="Non-streamed CLI") as mock_ask:
                cmd_ask(args)

    assert not mock_stream.called
    assert mock_ask.called
