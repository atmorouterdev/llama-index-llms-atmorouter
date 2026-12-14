"""AtmoRouter LLM for LlamaIndex, built on ``OpenAILike``."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from llama_index.core.base.llms.types import LLMMetadata
from llama_index.core.bridge.pydantic import Field
from llama_index.core.constants import DEFAULT_TEMPERATURE
from llama_index.llms.openai_like import OpenAILike

DEFAULT_API_BASE = "https://atmorouter.dev/v1"
DEFAULT_MODEL = "zai/glm-5.4"
DEFAULT_CONTEXT_WINDOW = 128_000
DEFAULT_MAX_TOKENS = 1024
API_KEY_ENV = "ATMOROUTER_API_KEY"
API_BASE_ENV = "ATMOROUTER_API_BASE"


def _resolve_api_key(api_key: Optional[str]) -> str:
    """Return the AtmoRouter key from the argument or ``ATMOROUTER_API_KEY``.

    Deliberately never falls back to ``OPENAI_API_KEY``.
    """
    key = api_key or os.environ.get(API_KEY_ENV, "")
    if not key:
        raise ValueError(
            "No AtmoRouter API key found. Pass api_key=... or set the "
            f"{API_KEY_ENV} environment variable (get a key at https://atmorouter.dev)."
        )
    return key


def _resolve_api_base(api_base: Optional[str]) -> str:
    return (api_base or os.environ.get(API_BASE_ENV) or DEFAULT_API_BASE).rstrip("/")


class AtmoRouter(OpenAILike):
    """AtmoRouter LLM.

    Talks to the AtmoRouter OpenAI-compatible Chat Completions API
    (https://atmorouter.dev/v1). Get an API key at https://atmorouter.dev and set
    it as ``ATMOROUTER_API_KEY`` or pass ``api_key=``.

    Examples:
        `pip install llama-index-llms-atmorouter`

        ```python
        from llama_index.llms.atmorouter import AtmoRouter

        llm = AtmoRouter(model="zai/glm-5.4", max_tokens=512)
        print(llm.complete("Write a haiku about Jakarta rain."))
        ```
    """

    model: str = Field(
        default=DEFAULT_MODEL,
        description="AtmoRouter model ID, e.g. 'zai/glm-5.4'. See https://atmorouter.dev/models.",
    )
    context_window: int = Field(
        default=DEFAULT_CONTEXT_WINDOW,
        description=LLMMetadata.model_fields["context_window"].description,
        gt=0,
    )
    is_chat_model: bool = Field(
        default=True,
        description=LLMMetadata.model_fields["is_chat_model"].description,
    )
    api_key: str = Field(
        default=None,
        description="AtmoRouter API key (defaults to the ATMOROUTER_API_KEY env var).",
        exclude=True,
        repr=False,
    )
    is_function_calling_model: bool = Field(
        default=True,
        description=LLMMetadata.model_fields["is_function_calling_model"].description,
    )

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: Optional[int] = DEFAULT_MAX_TOKENS,
        additional_kwargs: Optional[Dict[str, Any]] = None,
        max_retries: int = 3,
        timeout: float = 60.0,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        default_headers: Optional[Dict[str, str]] = None,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        is_chat_model: bool = True,
        is_function_calling_model: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            additional_kwargs=additional_kwargs or {},
            max_retries=max_retries,
            timeout=timeout,
            api_key=_resolve_api_key(api_key),
            api_base=_resolve_api_base(api_base),
            default_headers=default_headers,
            context_window=context_window,
            is_chat_model=is_chat_model,
            is_function_calling_model=is_function_calling_model,
            **kwargs,
        )

    @classmethod
    def class_name(cls) -> str:
        return "AtmoRouter_LLM"
