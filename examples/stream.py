"""Streaming completion and chat. Needs ATMOROUTER_API_KEY in the environment."""

from llama_index.core.llms import ChatMessage
from llama_index.llms.atmorouter import AtmoRouter

llm = AtmoRouter(model="zai/glm-5.4", max_tokens=400)

for chunk in llm.stream_complete("Count from 1 to 10, separated by spaces."):
    print(chunk.delta or "", end="", flush=True)
print()

for chunk in llm.stream_chat([ChatMessage(role="user", content="Name three Indonesian islands.")]):
    print(chunk.delta or "", end="", flush=True)
print()
