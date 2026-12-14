"""Single-prompt completion. Needs ATMOROUTER_API_KEY in the environment."""

from llama_index.llms.atmorouter import AtmoRouter

llm = AtmoRouter(model="zai/glm-5.4", max_tokens=400)
response = llm.complete("Explain in two sentences what an OpenAI-compatible API is.")
print(response.text)
