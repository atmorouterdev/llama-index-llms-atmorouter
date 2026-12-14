# llama-index-llms-atmorouter

LlamaIndex LLM integration for [AtmoRouter](https://atmorouter.dev). It provides the
`AtmoRouter` class in `llama_index.llms.atmorouter`, built on
`llama-index-llms-openai-like`'s `OpenAILike` and talking to the AtmoRouter
OpenAI-compatible Chat Completions API at `https://atmorouter.dev/v1`.

This package contains an LLM class only. It does not provide an embedding model.

## Installation

```bash
pip install llama-index-llms-atmorouter
```

Requires Python >= 3.11. Dependencies: `llama-index-core>=0.14.3,<0.15` and
`llama-index-llms-openai-like>=0.8.0,<0.10`.

## API key

Get a key at https://atmorouter.dev (docs: https://atmorouter.dev/docs). Set it in the
environment:

```bash
export ATMOROUTER_API_KEY="your-key"
```

or pass it directly: `AtmoRouter(api_key="your-key")`. The key is read from the
`api_key` argument or `ATMOROUTER_API_KEY`; the package never falls back to
`OPENAI_API_KEY`, and constructing `AtmoRouter` without a key raises `ValueError`.

The API base defaults to `https://atmorouter.dev/v1`. Override it with the
`ATMOROUTER_API_BASE` environment variable or the `api_base=` argument.

## Quickstart

```python
from llama_index.llms.atmorouter import AtmoRouter

llm = AtmoRouter(model="zai/glm-5.4", max_tokens=400)
response = llm.complete("Explain in two sentences what an OpenAI-compatible API is.")
print(response.text)
```

## Chat

Pass a list of `ChatMessage` objects to `chat`:

```python
from llama_index.core.llms import ChatMessage
from llama_index.llms.atmorouter import AtmoRouter

llm = AtmoRouter(model="mm/MiniMax-M4", max_tokens=400)
messages = [
    ChatMessage(role="system", content="You are a concise assistant."),
    ChatMessage(role="user", content="Give me three name ideas for a coffee shop in Bandung."),
]
response = llm.chat(messages)
print(response.message.content)
```

## Streaming

`stream_complete` and `stream_chat` yield chunks with a `delta` attribute:

```python
from llama_index.core.llms import ChatMessage
from llama_index.llms.atmorouter import AtmoRouter

llm = AtmoRouter(model="zai/glm-5.4", max_tokens=400)

for chunk in llm.stream_complete("Count from 1 to 10, separated by spaces."):
    print(chunk.delta or "", end="", flush=True)
print()

for chunk in llm.stream_chat([ChatMessage(role="user", content="Name three Indonesian islands.")]):
    print(chunk.delta or "", end="", flush=True)
print()
```

## Async

The async methods are inherited from `OpenAILike`: `acomplete`, `achat` and
`astream_chat`.

```python
import asyncio

from llama_index.core.llms import ChatMessage
from llama_index.llms.atmorouter import AtmoRouter

async def main():
    llm = AtmoRouter(model="zai/glm-5.4", max_tokens=200)
    response = await llm.acomplete("Reply with one word: ready?")
    print(response.text)

    async for chunk in await llm.astream_chat([
        ChatMessage(role="user", content="Name three Indonesian islands.")
    ]):
        print(chunk.delta or "", end="", flush=True)
    print()

asyncio.run(main())
```

## Tool calling

`is_function_calling_model` defaults to `True`, so the LlamaIndex tool APIs
(`chat_with_tools`, `predict_and_call`, function-calling agents) work with models that
support tools:

```python
from llama_index.core.tools import FunctionTool
from llama_index.llms.atmorouter import AtmoRouter

def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"sunny in {city}"

llm = AtmoRouter(model="zai/glm-5.4", max_tokens=400)
response = llm.chat_with_tools(
    [FunctionTool.from_defaults(fn=get_weather)],
    user_msg="What's the weather in Surabaya?",
)
for call in llm.get_tool_calls_from_response(response, error_on_no_tool_call=False):
    print(call.tool_name, call.tool_kwargs)
```

## Use as the default LLM

Set `Settings.llm` so every LlamaIndex component that needs an LLM uses AtmoRouter:

```python
from llama_index.core import Settings
from llama_index.llms.atmorouter import AtmoRouter

Settings.llm = AtmoRouter(model="zai/glm-5.3-flash", max_tokens=400)
print(Settings.llm.complete("Reply with one word: ready?").text)
```

## Choosing a model

`model` is an AtmoRouter model ID. The full catalog is at
https://atmorouter.dev/models. Example IDs: `zai/glm-5.4`, `zai/glm-5.3-flash`,
`mm/MiniMax-M4`.

Context length differs per model. The `context_window` default (128000) is a
placeholder, not a lookup of the model's real limit. For best results, set
`context_window` to the context length of the model you chose:

```python
llm = AtmoRouter(model="zai/glm-5.3-flash", context_window=1_000_000)
```

## Configuration

All options are passed to the `AtmoRouter` constructor.

| Option | Default | Description |
| --- | --- | --- |
| `model` | `"zai/glm-5.4"` | AtmoRouter model ID. |
| `api_key` | `None` | AtmoRouter API key. Falls back to the `ATMOROUTER_API_KEY` environment variable. Never reads `OPENAI_API_KEY`. |
| `api_base` | `None` | API base URL. Falls back to the `ATMOROUTER_API_BASE` environment variable, then `https://atmorouter.dev/v1`. |
| `temperature` | `0.1` (`DEFAULT_TEMPERATURE` from `llama-index-core`) | Sampling temperature. |
| `max_tokens` | `1024` | Maximum tokens to generate. |
| `context_window` | `128000` | Context window in tokens. Set it to the chosen model's context length. Must be > 0. |
| `is_chat_model` | `True` | Whether the model is used through the chat endpoint. |
| `is_function_calling_model` | `True` | Whether the model supports tool/function calling. |
| `timeout` | `60.0` | Request timeout in seconds. |
| `max_retries` | `3` | Maximum number of retries. |
| `additional_kwargs` | `{}` | Extra parameters merged into every API request. |
| `default_headers` | `None` | Extra HTTP headers sent with every request. |

Additional keyword arguments are forwarded to `OpenAILike`. `class_name()` returns
`"AtmoRouter_LLM"`. `DEFAULT_MODEL` and `DEFAULT_API_BASE` are also exported from the
package.

## Development

```bash
git clone https://github.com/atmorouterdev/llama-index-llms-atmorouter
cd llama-index-llms-atmorouter
pip install -e '.[dev]'

# unit tests: mocked HTTP, no network, no API key
pytest -q

# live tests against the real API; needs ATMOROUTER_API_KEY
pytest -m live
```

Runnable examples are in `examples/` (`complete.py`, `chat.py`, `stream.py`,
`settings.py`). Each needs `ATMOROUTER_API_KEY` in the environment.

## License

MIT
