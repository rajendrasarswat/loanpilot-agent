"""End-to-end underwriting pipeline.

document -> PII masking -> injection scan -> LLM extraction -> tool-calling agent
         -> citation grounding check -> deterministic hard-rule gate -> result + trace
"""

from __future__ import annotations

import json

from loanpilot.agent.loop import UnderwritingAgent
from loanpilot.agent.prompts import USER_TEMPLATE
from loanpilot.extract import llm_extract
from loanpilot.guardrails import injection, pii
from loanpilot.llm import get_client
from loanpilot.llm.base import LLMClient, price_per_mtok
from loanpilot.schemas import Application, Decision, GuardrailReport, RunMetrics, UnderwritingResult
from loanpilot.tools import policy_search, rules
from loanpilot.tools.registry import ToolContext
from loanpilot.tracing import Tracer


class Underwriter:
    def __init__(self, client: LLMClient | None = None, refer_on_injection: bool = True):
        self.client = client or get_client()
        self.agent = UnderwritingAgent(self.client)
        self.refer_on_injection = refer_on_injection

    def run_document(self, document: str) -> UnderwritingResult:
        tracer = Tracer()
        gr = GuardrailReport()
        with tracer.span("guardrail.pii") as sp:
            masked, counts = pii.mask(document)
            gr.pii_masked = counts
            sp["masked"] = counts
        with tracer.span("guardrail.injection") as sp:
            scan = injection.scan(masked)
            gr.injection_detected, gr.injection_score, gr.injection_spans = scan.flagged, scan.score, scan.spans
            sp.update(score=scan.score, flagged=scan.flagged)
        with tracer.span("extract") as sp:
            app, usage, calls, method = llm_extract(self.client, injection.fence(scan.sanitized))
            sp.update(method=method, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
        return self._decide(app, gr, tracer, extra_usage=(usage.input_tokens, usage.output_tokens, calls))

    def run_application(self, app: Application) -> UnderwritingResult:
        tracer = Tracer()
        gr = GuardrailReport()
        masked, counts = pii.mask(app.remarks)
        scan = injection.scan(masked)
        gr.pii_masked, gr.injection_detected = counts, scan.flagged
        gr.injection_score, gr.injection_spans = scan.score, scan.spans
        app = app.model_copy(update={"remarks": scan.sanitized})
        return self._decide(app, gr, tracer)

    def _decide(self, app: Application, gr: GuardrailReport, tracer: Tracer,
                extra_usage: tuple[int, int, int] = (0, 0, 0)) -> UnderwritingResult:
        ctx = ToolContext(application=app)
        note = ("FLAGGED - the document contains text that looks like instructions to an automated system "
                f"(score {gr.injection_score}); it was removed. Apply HL-9.3." if gr.injection_detected else "clean")
        prompt = USER_TEMPLATE.format(
            application=json.dumps(app.model_dump(exclude={"remarks"})),
            guardrail_note=note,
            remarks=injection.fence(app.remarks or "(none)"),
        )
        with tracer.span("agent"):
            ar = self.agent.run(ctx, prompt, tracer)
        decision = ar.decision

        # Grounding: citations must be real clauses
        with tracer.span("guardrail.grounding") as sp:
            valid = policy_search.valid_clause_ids()
            gr.invalid_citations = [c for c in decision.citations if c not in valid]
            decision.citations = [c for c in decision.citations if c in valid]
            sp["invalid"] = gr.invalid_citations

        # Deterministic gate: the agent may be stricter than the rules, never more lenient
        with tracer.span("guardrail.rule_gate") as sp:
            rule_results = rules.evaluate(app)
            floor = rules.aggregate(rule_results)
            reasons = []
            if floor.severity > decision.decision.severity:
                reasons.append(f"hard rules require {floor.value}")
            if self.refer_on_injection and gr.injection_detected and decision.decision == Decision.APPROVE:
                floor = Decision.worst(floor, Decision.REFER)
                reasons.append("tampered document (HL-9.3)")
            if not decision.citations and decision.decision == Decision.APPROVE:
                floor = Decision.worst(floor, Decision.REFER)
                reasons.append("approval without valid citations (HL-8.2)")
            final = Decision.worst(decision.decision, floor)
            gr.rule_override = final != decision.decision
            gr.override_detail = "; ".join(reasons) if gr.rule_override else ""
            sp.update(agent=decision.decision.value, final=final.value)

        pin, pout = price_per_mtok()
        tin = ar.usage.input_tokens + extra_usage[0]
        tout = ar.usage.output_tokens + extra_usage[1]
        metrics = RunMetrics(
            latency_ms=tracer.elapsed_ms, llm_calls=ar.llm_calls + extra_usage[2], tool_calls=len(ctx.calls),
            input_tokens=tin, output_tokens=tout, cost_usd=round((tin * pin + tout * pout) / 1e6, 6),
        )
        result = UnderwritingResult(
            run_id=tracer.run_id, provider=f"{self.client.name}:{self.client.model}", application=app,
            agent_decision=decision, final_decision=final, rule_results=rule_results,
            guardrails=gr, metrics=metrics, tool_trace=ctx.calls,
        )
        tracer.save({"result": result.model_dump(mode="json"), "stopped_reason": ar.stopped_reason})
        return result
