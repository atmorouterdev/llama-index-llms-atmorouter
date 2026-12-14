"""LlamaIndex LLM integration for AtmoRouter (https://atmorouter.dev)."""

from llama_index.llms.atmorouter.base import DEFAULT_API_BASE, DEFAULT_MODEL, AtmoRouter

__version__ = "0.1.0"

__all__ = ["AtmoRouter", "DEFAULT_API_BASE", "DEFAULT_MODEL", "__version__"]
