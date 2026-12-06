"""Deterministic offline 'LLM' used for tests, CI and as a rules-only baseline.

It speaks the same tool-calling protocol as the real clients: first turn it calls the core
tools, last turn it writes a decision JSON derived only from the hard-rule results. Because it
never reads the policy text it cannot apply the HL-7 judgement conditions, which is exactly
what makes it a useful baseline for the real agent.
"""

from __future__ import annotations

import json

from loanpilot.llm.base import LLMResponse, Message, ToolCall, Usage


def _tok(s: str) -> int:
    return max(1, len(s) // 4)  # rough token estimate


def _application_from(messages: list[Message]) -> dict:
    for m in messages:
        if m.role == "user" and "APPLICATION:" in m.content:
            return json.loads(m.content.split("APPLICATION:", 1)[1].split("\n\n", 1)[0])
    raise ValueError("application JSON not found in prompt")


class MockClient:
    name = "mock"
    model = "mock-rules-baseline"

    def chat(self, messages: list[Message], tools=None, json_mode=False, temperature=0.0) -> LLMResponse:
        prompt_chars = sum(len(m.content) for m in messages)
        if json_mode and any("EXTRACTION" in m.content for m in messages if m.role == "system"):
            from loanpilot.extract import regex_extract
            doc = next(m.content for m in reversed(messages) if m.role == "user")
            out = json.dumps(regex_extract(doc))
            return LLMResponse(out, [], Usage(_tok(" " * prompt_chars), _tok(out)), self.model, "end_turn")

        results = {m.name: json.loads(m.content) for m in messages if m.role == "tool"}
        if not results:
            calls = [ToolCall(f"call_{i}", n, "{}") for i, n in
                     enumerate(["check_policy_rules", "compute_affordability", "score_risk"])]
            return LLMResponse("", calls, Usage(_tok(" " * prompt_chars), 30), self.model, "tool_use")

        rules = results["check_policy_rules"]["results"]
        aff = results["compute_affordability"]
        decision = results["check_policy_rules"]["aggregate"]
        flagged = [r for r in rules if r["outcome"] != "APPROVE"]
        cited = [r["clause_id"] for r in (flagged or rules)] + ["HL-8.1"]
        counter = None
        foir_breach = any(r["clause_id"] in ("HL-3.2", "HL-3.3") and r["outcome"] == "REFER" for r in rules)
        if foir_breach and decision == "REFER" and aff["max_eligible_loan"] > 0:
            from loanpilot.tools.finance import emi  # deterministic counter-offer at requested tenure
            app = _application_from(messages)
            amt = aff["max_eligible_loan"]
            counter = {"loan_amount": amt, "tenure_years": app["tenure_years"],
                       "emi": round(emi(amt, app["annual_rate_pct"], app["tenure_years"]), 0),
                       "rationale": "Reduced amount within FOIR limit (HL-3.4)"}
            cited.append("HL-3.4")
        body = {
            "decision": decision,
            "citations": sorted(set(cited)),
            "reasons": [f"{r['name']}: {r['detail']}" for r in (flagged or rules[:4])],
            "conditions": [],
            "counter_offer": counter,
            "summary": f"Rules-only baseline: {decision}. "
                       + ("Flagged: " + "; ".join(r["clause_id"] for r in flagged) if flagged else "All hard checks passed."),
        }
        out = json.dumps(body)
        return LLMResponse(out, [], Usage(_tok(" " * prompt_chars), _tok(out)), self.model, "end_turn")
