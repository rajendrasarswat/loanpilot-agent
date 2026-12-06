"""Client for any OpenAI-compatible Chat Completions endpoint (OpenAI, Groq, Together, vLLM, Ollama)."""

from __future__ import annotations

import os

import httpx

from loanpilot.llm.base import LLMResponse, Message, ToolCall, Usage, post_with_retry


class OpenAICompatClient:
    name = "openai"

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 timeout: float = 60.0):
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        self._http = httpx.Client(timeout=timeout)

    @staticmethod
    def _convert(messages: list[Message]) -> list[dict]:
        out = []
        for m in messages:
            if m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            elif m.role == "assistant" and m.tool_calls:
                out.append({
                    "role": "assistant",
                    "content": m.content or None,
                    "tool_calls": [{"id": c.id, "type": "function",
                                    "function": {"name": c.name, "arguments": c.arguments}} for c in m.tool_calls],
                })
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0) -> LLMResponse:
        body: dict = {"model": self.model, "messages": self._convert(messages), "temperature": temperature}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
            body["tool_choice"] = "auto"
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        data = post_with_retry(self._http, f"{self.base_url}/chat/completions", json=body,
                               headers={"Authorization": f"Bearer {self.api_key}"})
        choice = data["choices"][0]
        msg = choice["message"]
        calls = [ToolCall(id=c["id"], name=c["function"]["name"], arguments=c["function"].get("arguments") or "{}")
                 for c in (msg.get("tool_calls") or [])]
        u = data.get("usage") or {}
        return LLMResponse(content=msg.get("content") or "", tool_calls=calls,
                           usage=Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0)),
                           model=data.get("model", self.model), stop_reason=choice.get("finish_reason", ""))
