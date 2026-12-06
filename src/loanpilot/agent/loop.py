"""Tool-calling agent loop with step/tool budgets, error recovery and schema-validated output."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from loanpilot.agent.prompts import REPAIR_PROMPT, SYSTEM_PROMPT
from loanpilot.extract import _first_json
from loanpilot.llm.base import LLMClient, Message, Usage
from loanpilot.schemas import AgentDecision, Decision
from loanpilot.tools.registry import ToolContext, ToolRegistry
from loanpilot.tools.registry import registry as default_registry
from loanpilot.tracing import Tracer


@dataclass
class AgentResult:
    decision: AgentDecision
    usage: Usage = field(default_factory=Usage)
    llm_calls: int = 0
    steps: int = 0
    stopped_reason: str = "final_answer"


class UnderwritingAgent:
    def __init__(self, client: LLMClient, tools: ToolRegistry | None = None,
                 max_steps: int = 8, max_tool_calls: int = 16, max_repairs: int = 1):
        self.client = client
        self.tools = tools or default_registry
        self.max_steps, self.max_tool_calls, self.max_repairs = max_steps, max_tool_calls, max_repairs

    def run(self, ctx: ToolContext, user_prompt: str, tracer: Tracer) -> AgentResult:
        schema = json.dumps(AgentDecision.model_json_schema())
        msgs = [Message("system", SYSTEM_PROMPT.format(schema=schema)), Message("user", user_prompt)]
        res = AgentResult(decision=_fallback("not started"))
        repairs = 0
        for step in range(1, self.max_steps + 1):
            res.steps = step
            with tracer.span("llm.chat", step=step, model=self.client.model) as sp:
                resp = self.client.chat(msgs, tools=self.tools.specs())
                sp.update(input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens,
                          tool_calls=[c.name for c in resp.tool_calls], stop_reason=resp.stop_reason)
            res.llm_calls += 1
            res.usage.input_tokens += resp.usage.input_tokens
            res.usage.output_tokens += resp.usage.output_tokens

            if resp.tool_calls:
                msgs.append(Message("assistant", resp.content, tool_calls=resp.tool_calls))
                for call in resp.tool_calls:
                    if len(ctx.calls) >= self.max_tool_calls:
                        out = {"error": "tool budget exhausted; give your final answer now"}
                    else:
                        with tracer.span("tool." + call.name, args=call.arguments) as sp:
                            out = self.tools.execute(ctx, call.name, call.arguments)
                            sp["ok"] = "error" not in out
                    msgs.append(Message("tool", json.dumps(out, default=str), tool_call_id=call.id, name=call.name))
                continue

            try:
                res.decision = AgentDecision.model_validate(_first_json(resp.content))
                return res
            except (ValidationError, ValueError) as e:
                if repairs >= self.max_repairs:
                    res.decision, res.stopped_reason = _fallback(f"invalid final answer: {str(e)[:200]}"), "invalid_output"
                    return res
                repairs += 1
                with tracer.span("agent.repair", error=str(e)[:300]):
                    msgs += [Message("assistant", resp.content), Message("user", REPAIR_PROMPT.format(error=str(e)[:600]))]

        res.decision, res.stopped_reason = _fallback("step budget exhausted"), "max_steps"
        return res


def _fallback(why: str) -> AgentDecision:
    """Fail safe: anything that goes wrong becomes a REFER to a human, never an approval."""
    return AgentDecision(decision=Decision.REFER, citations=["HL-8.3"], reasons=[f"Agent fallback: {why}"],
                         summary="The automated assessment could not be completed; route to a credit manager.")
