from __future__ import annotations

import os

from loanpilot.llm.base import LLMClient, LLMError, LLMResponse, Message, ToolCall, Usage

__all__ = ["LLMClient", "LLMError", "LLMResponse", "Message", "ToolCall", "Usage", "get_client"]


def get_client(provider: str | None = None, model: str | None = None) -> LLMClient:
    """Factory: 'mock' (offline), 'openai' (any OpenAI-compatible endpoint) or 'anthropic'."""
    provider = (provider or os.getenv("LLM_PROVIDER", "mock")).lower()
    if provider == "mock":
        from loanpilot.llm.mock import MockClient
        return MockClient()
    if provider in ("openai", "groq", "ollama", "vllm", "together"):
        from loanpilot.llm.openai_compat import OpenAICompatClient
        return OpenAICompatClient(model=model)
    if provider == "anthropic":
        from loanpilot.llm.anthropic import AnthropicClient
        return AnthropicClient(model=model)
    raise ValueError(f"unknown provider '{provider}'")
