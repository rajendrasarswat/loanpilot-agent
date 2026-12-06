"""Client for the Anthropic Messages API with native tool use."""

from __future__ import annotations

import json
import os

import httpx

from loanpilot.llm.base import LLMResponse, Message, ToolCall, Usage, post_with_retry


class AnthropicClient:
    name = "anthropic"

    def __init__(self, model: str | None = None, api_key: str | None = None, timeout: float = 60.0,
                 max_tokens: int = 1500):
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.max_tokens = max_tokens
        self._http = httpx.Client(timeout=timeout)

    @staticmethod
    def _convert(messages: list[Message]) -> tuple[str, list[dict]]:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        out: list[dict] = []
        for m in messages:
            if m.role == "system":
                continue
            if m.role == "tool":
                block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content}
                # consecutive tool results must share one user turn
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                        and out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                    out[-1]["content"].append(block)
                else:
                    out.append({"role": "user", "content": [block]})
            elif m.role == "assistant" and m.tool_calls:
                blocks: list[dict] = [{"type": "text", "text": m.content}] if m.content else []
                for c in m.tool_calls:
                    blocks.append({"type": "tool_use", "id": c.id, "name": c.name,
                                   "input": json.loads(c.arguments or "{}")})
                out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": m.role, "content": m.content})
        return system, out

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0) -> LLMResponse:
        system, msgs = self._convert(messages)
        if json_mode:
            system += "\n\nRespond with a single JSON object and nothing else."
        body: dict = {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                      "messages": msgs, "temperature": temperature}
        if tools:
            body["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                             for t in tools]
        data = post_with_retry(self._http, "https://api.anthropic.com/v1/messages", json=body,
                               headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"})
        text = "".join(b.get("text", "") for b in data["content"] if b["type"] == "text")
        calls = [ToolCall(id=b["id"], name=b["name"], arguments=json.dumps(b.get("input", {})))
                 for b in data["content"] if b["type"] == "tool_use"]
        u = data.get("usage") or {}
        return LLMResponse(content=text, tool_calls=calls,
                           usage=Usage(u.get("input_tokens", 0), u.get("output_tokens", 0)),
                           model=data.get("model", self.model), stop_reason=data.get("stop_reason", ""))
