"""Provider-neutral chat + tool-calling interface."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

import httpx

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON string as produced by the model


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall]
    usage: Usage
    model: str
    stop_reason: str = ""


class LLMClient(Protocol):
    name: str
    model: str

    def chat(self, messages: list[Message], tools: list[dict] | None = None,
             json_mode: bool = False, temperature: float = 0.0) -> LLMResponse: ...


class LLMError(RuntimeError):
    pass


def price_per_mtok() -> tuple[float, float]:
    """USD per 1M input / output tokens, set via env to match your provider's current price list."""
    return float(os.getenv("LLM_PRICE_IN_PER_MTOK", "0")), float(os.getenv("LLM_PRICE_OUT_PER_MTOK", "0"))


def post_with_retry(client: httpx.Client, url: str, *, json: dict, headers: dict,
                    retries: int = 4, backoff: float = 1.5) -> dict:
    """POST with exponential backoff on 429 / 5xx / network errors."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            r = client.post(url, json=json, headers=headers)
            if r.status_code == 429 or r.status_code >= 500:
                retry_after = float(r.headers.get("retry-after", backoff ** attempt))
                last = LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
                time.sleep(min(retry_after, 20))
                continue
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:500]}")
            return r.json()
        except (httpx.TransportError, httpx.TimeoutException) as e:
            last = e
            time.sleep(backoff ** attempt)
    raise LLMError(f"request failed after {retries + 1} attempts: {last}")
