"""Multi-message chat. Needs ATMOROUTER_API_KEY in the environment."""

from llama_index.core.llms import ChatMessage
from llama_index.llms.atmorouter import AtmoRouter

llm = AtmoRouter(model="mm/MiniMax-M4", max_tokens=400)
messages = [
    ChatMessage(role="system", content="You are a concise assistant."),
    ChatMessage(role="user", content="Give me three name ideas for a coffee shop in Bandung."),
]
response = llm.chat(messages)
print(response.message.content)
