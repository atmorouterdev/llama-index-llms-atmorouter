"""Live tests against the real API. Run with: ATMOROUTER_API_KEY=... pytest -m live"""

from __future__ import annotations

import os

import pytest
from llama_index.core.llms import ChatMessage

from llama_index.llms.atmorouter import AtmoRouter

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("ATMOROUTER_API_KEY"), reason="no key"),
]
MODEL = os.environ.get("ATMOROUTER_TEST_MODEL", "zai/glm-5.4")


def _llm(model: str = MODEL) -> AtmoRouter:
    return AtmoRouter(model=model, max_tokens=400)


def test_complete() -> None:
    assert _llm().complete("Reply with the single word: pong").text.strip()


def test_chat() -> None:
    resp = _llm().chat([ChatMessage(role="user", content="Reply with the single word: pong")])
    assert (resp.message.content or "").strip()


def test_stream_complete() -> None:
    text = "".join(c.delta or "" for c in _llm().stream_complete("Count from 1 to 5, separated by spaces."))
    assert text.strip()


async def test_acomplete() -> None:
    resp = await _llm().acomplete("Reply with the single word: pong")
    assert resp.text.strip()


def test_tool_call() -> None:
    from llama_index.core.tools import FunctionTool

    def get_weather(city: str) -> str:
        """Get the current weather for a city."""
        return f"sunny in {city}"

    llm = _llm()
    resp = llm.chat_with_tools(
        [FunctionTool.from_defaults(fn=get_weather)],
        user_msg="What's the weather in Surabaya? Use the tool.",
        tool_required=True,
    )
    calls = llm.get_tool_calls_from_response(resp, error_on_no_tool_call=True)
    assert calls[0].tool_name == "get_weather"
