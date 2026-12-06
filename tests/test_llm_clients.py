"""Protocol tests for the real provider clients using httpx.MockTransport (no network)."""

import json

import httpx

from loanpilot.llm.anthropic import AnthropicClient
from loanpilot.llm.base import Message, ToolCall
from loanpilot.llm.openai_compat import OpenAICompatClient

TOOLS = [{"name": "score_risk", "description": "score", "parameters": {"type": "object", "properties": {}}}]


def test_openai_compat_tool_call_roundtrip():
    captured = {}

    def handler(req: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(req.content)
        captured["auth"] = req.headers["authorization"]
        return httpx.Response(200, json={
            "model": "m", "usage": {"prompt_tokens": 50, "completion_tokens": 7},
            "choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "score_risk", "arguments": "{}"}}]}}]})

    c = OpenAICompatClient(model="m", base_url="https://x/v1", api_key="k")
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    msgs = [Message("system", "s"), Message("user", "u"),
            Message("assistant", "", tool_calls=[ToolCall("t0", "score_risk", "{}")]),
            Message("tool", '{"pd": 0.02}', tool_call_id="t0", name="score_risk")]
    r = c.chat(msgs, tools=TOOLS)
    assert r.tool_calls[0].name == "score_risk" and r.usage.input_tokens == 50
    body = captured["body"]
    assert body["tools"][0]["type"] == "function" and captured["auth"] == "Bearer k"
    assert body["messages"][2]["tool_calls"][0]["function"]["name"] == "score_risk"
    assert body["messages"][3] == {"role": "tool", "tool_call_id": "t0", "content": '{"pd": 0.02}'}


def test_openai_compat_retries_on_429(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, json={})
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}], "usage": {}})

    c = OpenAICompatClient(model="m", base_url="https://x/v1", api_key="k")
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    assert c.chat([Message("user", "u")]).content == "hi" and calls["n"] == 2


def test_anthropic_groups_tool_results_and_parses_tool_use():
    captured = {}

    def handler(req):
        captured["body"] = json.loads(req.content)
        return httpx.Response(200, json={
            "model": "c", "stop_reason": "tool_use", "usage": {"input_tokens": 40, "output_tokens": 9},
            "content": [{"type": "text", "text": "checking"},
                        {"type": "tool_use", "id": "tu1", "name": "score_risk", "input": {}}]})

    c = AnthropicClient(model="c", api_key="k")
    c._http = httpx.Client(transport=httpx.MockTransport(handler))
    msgs = [Message("system", "sys"), Message("user", "u"),
            Message("assistant", "", tool_calls=[ToolCall("a", "score_risk", "{}"), ToolCall("b", "score_risk", "{}")]),
            Message("tool", "1", tool_call_id="a"), Message("tool", "2", tool_call_id="b")]
    r = c.chat(msgs, tools=TOOLS)
    body = captured["body"]
    assert body["system"] == "sys" and body["tools"][0]["input_schema"]["type"] == "object"
    assert len(body["messages"]) == 3 and len(body["messages"][2]["content"]) == 2  # grouped results
    assert r.content == "checking" and r.tool_calls[0].id == "tu1" and r.usage.output_tokens == 9
