"""Unit tests (no network): HTTP is mocked with httpx.MockTransport."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from llama_index.core.base.llms.base import BaseLLM
from llama_index.core.llms import ChatMessage
from llama_index.llms.openai_like import OpenAILike

from llama_index.llms.atmorouter import DEFAULT_API_BASE, DEFAULT_MODEL, AtmoRouter, __version__

KEY = "sk-test-not-a-real-key"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATMOROUTER_API_KEY", KEY)
    monkeypatch.delenv("ATMOROUTER_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)


def _completion(content: str = "pong", model: str = "zai/glm-5.4", **msg: Any) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, **msg},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }


def _sse(parts: list[str]) -> bytes:
    lines = []
    for i, p in enumerate(parts):
        chunk = {
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "zai/glm-5.4",
            "choices": [
                {
                    "index": 0,
                    "delta": ({"role": "assistant"} if i == 0 else {}) | {"content": p},
                    "finish_reason": None,
                }
            ],
        }
        lines.append(f"data: {json.dumps(chunk)}\n\n")
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


class Recorder:
    def __init__(self, responder: Any) -> None:
        self.requests: list[httpx.Request] = []
        self.responder = responder

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responder(request)

    @property
    def last_json(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)


def _json(body: dict[str, Any]) -> Any:
    return lambda req: httpx.Response(200, json=body)


def _stream(parts: list[str]) -> Any:
    return lambda req: httpx.Response(
        200, content=_sse(parts), headers={"content-type": "text/event-stream"}
    )


def _llm(rec: Recorder, **kw: Any) -> AtmoRouter:
    return AtmoRouter(
        model=kw.pop("model", "zai/glm-5.4"),
        http_client=httpx.Client(transport=httpx.MockTransport(rec)),
        async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(rec)),
        max_retries=0,
        **kw,
    )


# --- construction / config -------------------------------------------------


def test_version() -> None:
    assert __version__ == "0.1.0"


def test_is_openai_like_and_basellm() -> None:
    llm = AtmoRouter()
    assert isinstance(llm, OpenAILike)
    assert isinstance(llm, BaseLLM)
    assert AtmoRouter.class_name() == "AtmoRouter_LLM"


def test_defaults() -> None:
    llm = AtmoRouter()
    assert llm.model == DEFAULT_MODEL == "zai/glm-5.4"
    assert llm.api_base == DEFAULT_API_BASE == "https://atmorouter.dev/v1"
    assert llm.api_key == KEY
    assert llm.is_chat_model is True
    assert llm.is_function_calling_model is True
    assert llm.context_window == 128_000
    assert llm.max_tokens == 1024


def test_metadata() -> None:
    md = AtmoRouter(model="mm/MiniMax-M4", context_window=200_000, max_tokens=300).metadata
    assert md.model_name == "mm/MiniMax-M4"
    assert md.context_window == 200_000
    assert md.num_output == 300
    assert md.is_chat_model is True


def test_explicit_key_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    assert AtmoRouter(api_key="sk-explicit").api_key == "sk-explicit"


def test_missing_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ATMOROUTER_API_KEY")
    with pytest.raises(ValueError, match="ATMOROUTER_API_KEY"):
        AtmoRouter()


def test_never_falls_back_to_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ATMOROUTER_API_KEY")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-should-not-be-used")
    with pytest.raises(ValueError):
        AtmoRouter()


def test_openai_base_env_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    assert AtmoRouter().api_base == DEFAULT_API_BASE


def test_api_base_env_and_param(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATMOROUTER_API_BASE", "https://example.test/v1/")
    assert AtmoRouter().api_base == "https://example.test/v1"
    assert AtmoRouter(api_base="https://other.test/v1").api_base == "https://other.test/v1"


def test_key_not_in_repr_or_serialization() -> None:
    llm = AtmoRouter()
    assert KEY not in repr(llm)
    assert KEY not in str(llm.to_dict())
    assert KEY not in llm.to_json()


# --- requests ---------------------------------------------------------------


def test_complete_uses_chat_endpoint() -> None:
    rec = Recorder(_json(_completion("hello")))
    resp = _llm(rec, max_tokens=256).complete("Say hello")
    assert resp.text == "hello"
    req = rec.requests[-1]
    assert str(req.url) == "https://atmorouter.dev/v1/chat/completions"
    assert req.headers["authorization"] == f"Bearer {KEY}"
    body = rec.last_json
    assert body["model"] == "zai/glm-5.4"
    assert body["max_tokens"] == 256
    assert body["messages"][-1] == {"role": "user", "content": "Say hello"}
    assert not body.get("stream")


def test_chat() -> None:
    rec = Recorder(_json(_completion("Kopi Senja", model="mm/MiniMax-M4")))
    resp = _llm(rec, model="mm/MiniMax-M4").chat(
        [
            ChatMessage(role="system", content="be brief"),
            ChatMessage(role="user", content="name a cafe"),
        ]
    )
    assert resp.message.content == "Kopi Senja"
    body = rec.last_json
    assert body["model"] == "mm/MiniMax-M4"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_stream_complete() -> None:
    rec = Recorder(_stream(["1 ", "2 ", "3"]))
    chunks = list(_llm(rec).stream_complete("count"))
    assert "".join(c.delta or "" for c in chunks) == "1 2 3"
    assert chunks[-1].text == "1 2 3"
    assert rec.last_json["stream"] is True


def test_stream_chat() -> None:
    rec = Recorder(_stream(["Ja", "va"]))
    chunks = list(_llm(rec).stream_chat([ChatMessage(role="user", content="island?")]))
    assert chunks[-1].message.content == "Java"


async def test_acomplete() -> None:
    rec = Recorder(_json(_completion("async pong")))
    resp = await _llm(rec).acomplete("ping")
    assert resp.text == "async pong"


async def test_achat_and_astream() -> None:
    rec = Recorder(_json(_completion("hi")))
    resp = await _llm(rec).achat([ChatMessage(role="user", content="hi")])
    assert resp.message.content == "hi"

    rec2 = Recorder(_stream(["a", "b"]))
    gen = await _llm(rec2).astream_chat([ChatMessage(role="user", content="x")])
    out = [c async for c in gen]
    assert out[-1].message.content == "ab"


def test_default_headers_sent() -> None:
    rec = Recorder(_json(_completion()))
    _llm(rec, default_headers={"X-App": "demo"}).complete("x")
    assert rec.requests[-1].headers["x-app"] == "demo"


def test_additional_kwargs_in_body() -> None:
    rec = Recorder(_json(_completion()))
    _llm(rec, additional_kwargs={"top_p": 0.5}).complete("x")
    assert rec.last_json["top_p"] == 0.5


def test_temperature_in_body() -> None:
    rec = Recorder(_json(_completion()))
    _llm(rec, temperature=0.3).complete("x")
    assert rec.last_json["temperature"] == 0.3


def test_tool_call_parsed() -> None:
    from llama_index.core.tools import FunctionTool

    def get_weather(city: str) -> str:
        """Get the weather for a city."""
        return f"sunny in {city}"

    tool = FunctionTool.from_defaults(fn=get_weather)
    tc = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Surabaya"}'},
        }
    ]
    rec = Recorder(_json(_completion("", tool_calls=tc)))
    llm = _llm(rec)
    resp = llm.chat_with_tools([tool], user_msg="Weather in Surabaya?")
    calls = llm.get_tool_calls_from_response(resp, error_on_no_tool_call=True)
    assert calls[0].tool_name == "get_weather"
    assert calls[0].tool_kwargs == {"city": "Surabaya"}
    assert rec.last_json["tools"][0]["function"]["name"] == "get_weather"


def test_http_error_raises() -> None:
    import openai

    rec = Recorder(
        lambda req: httpx.Response(
            404, json={"error": {"message": "model not available", "type": "model_not_found"}}
        )
    )
    with pytest.raises(openai.NotFoundError):
        _llm(rec, model="nope/model").complete("x")
