"""Use AtmoRouter as the default LLM for LlamaIndex (Settings.llm)."""

from llama_index.core import Settings
from llama_index.llms.atmorouter import AtmoRouter

Settings.llm = AtmoRouter(model="zai/glm-5.3-flash", max_tokens=400)
print(Settings.llm.complete("Reply with one word: ready?").text)
