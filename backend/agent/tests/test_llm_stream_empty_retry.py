"""Tests for streaming response extraction, empty-content retry, and Stage 5 screening resilience."""
from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from researchclaw.llm.client import LLMClient, LLMConfig, LLMResponse


class _FakeHTTPResponse:
    def __init__(self, lines: list[bytes]):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(self._lines)


def _make_client(max_retries: int = 3) -> LLMClient:
    return LLMClient(
        LLMConfig(
            base_url="https://example.invalid/v1",
            api_key="test-key",
            primary_model="gpt-4o",
            fallback_models=[],
            max_retries=max_retries,
            retry_base_delay=0.0,
        )
    )


def test_stream_read_accepts_data_without_space():
    lines = [
        b'data:{"model":"gpt-4o","choices":[{"delta":{"content":"{\\"shortlist\\":[]}"}}]}\n',
        b'data:{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n',
        b"data:[DONE]\n",
    ]
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(lines)):
        data = LLMClient._stream_read(None, timeout=10)  # type: ignore[arg-type]
    assert data["choices"][0]["message"]["content"] == '{"shortlist":[]}'
    assert data["choices"][0]["finish_reason"] == "stop"
    assert data["usage"]["total_tokens"] == 15
    assert data["_stream_diag"]["sse_events"] == 2


def test_stream_read_falls_back_to_plain_json_body():
    body = json.dumps(
        {
            "model": "gpt-4o",
            "choices": [{"message": {"content": '{"shortlist":[]}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
        }
    ).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse([body])):
        data = LLMClient._stream_read(None, timeout=10)  # type: ignore[arg-type]
    assert data["choices"][0]["message"]["content"] == '{"shortlist":[]}'
    assert data["usage"]["total_tokens"] == 16


def test_empty_stream_content_triggers_retry_and_succeeds():
    empty_lines = [
        b'data: {"model":"deepseek-r1","choices":[{"delta":{"reasoning_content":"thinking..."}}]}\n',
        b'data: {"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":50,"completion_tokens":200,"total_tokens":250}}\n',
        b"data: [DONE]\n",
    ]
    good_lines = [
        b'data: {"model":"deepseek-r1","choices":[{"delta":{"content":"{\\"shortlist\\":[]}"}}]}\n',
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":50,"completion_tokens":8,"total_tokens":58}}\n',
        b"data: [DONE]\n",
    ]
    calls = {"n": 0}

    def fake_urlopen(req, timeout=10):
        calls["n"] += 1
        return _FakeHTTPResponse(empty_lines if calls["n"] == 1 else good_lines)

    client = _make_client(max_retries=3)
    with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("time.sleep"):
        resp = client.chat([{"role": "user", "content": "hi"}], json_mode=True)

    assert calls["n"] == 2
    assert resp.content == '{"shortlist":[]}'
    assert resp.finish_reason == "stop"


def test_sse_error_event_triggers_retry():
    err_lines = [b'data: {"error":{"message":"upstream overloaded","type":"server_error"}}\n']
    good_lines = [
        b'data: {"model":"gpt-4o","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n',
        b"data: [DONE]\n",
    ]
    calls = {"n": 0}

    def fake_urlopen(req, timeout=10):
        calls["n"] += 1
        return _FakeHTTPResponse(err_lines if calls["n"] == 1 else good_lines)

    client = _make_client(max_retries=3)
    with patch("urllib.request.urlopen", side_effect=fake_urlopen), patch("time.sleep"):
        resp = client.chat([{"role": "user", "content": "hi"}])

    assert calls["n"] == 2
    assert resp.content == "ok"


def test_empty_stream_exhausts_retries_and_raises():
    empty_lines = [
        b'data: {"model":"gpt-4o","choices":[{"delta":{},"finish_reason":"stop"}]}\n',
        b"data: [DONE]\n",
    ]
    client = _make_client(max_retries=2)
    with patch("urllib.request.urlopen", return_value=_FakeHTTPResponse(empty_lines)), patch("time.sleep"):
        with pytest.raises(RuntimeError, match="All models failed"):
            client.chat([{"role": "user", "content": "hi"}])
