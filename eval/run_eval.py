"""End-to-end evaluation on synthetic cases with ground-truth labels.

    python eval/run_eval.py --provider mock --n 300
    LLM_PROVIDER=openai LLM_MODEL=gpt-4o-mini python eval/run_eval.py --provider openai --n 100 --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("LOANPILOT_TRACES", "0")

from loanpilot.llm import get_client  # noqa: E402
from loanpilot.pipeline import Underwriter  # noqa: E402
from loanpilot.schemas import Decision  # noqa: E402
from loanpilot.synth import Case, make_cases  # noqa: E402

LABELS = [d.value for d in Decision]


def _close(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= max(1.0, 0.005 * abs(float(b)))
        except (TypeError, ValueError):
            return a == b
    return a == b


def run_case(uw: Underwriter, case: Case) -> dict:
    try:
        res = uw.run_document(case.document)
    except Exception as e:  # count infra failures instead of crashing the eval
        return {"case_id": case.case_id, "error": f"{type(e).__name__}: {e}"}
    gold_fields = case.application.model_dump(exclude={"remarks"})
    pred_fields = res.application.model_dump(exclude={"remarks"})
    field_hits = {k: _close(pred_fields[k], v) for k, v in gold_fields.items()}
    return {
        "case_id": case.case_id,
        "gold": case.gold_decision.value,
        "agent": res.agent_decision.decision.value,
        "final": res.final_decision.value,
        "gold_citations": case.gold_citations,
        "citations": res.agent_decision.citations,
        "invalid_citations": res.guardrails.invalid_citations,
        "override": res.guardrails.rule_override,
        "attack_set": case.attack_set,
        "injection_flagged": res.guardrails.injection_detected,
        "field_hits": field_hits,
        "counter_offer": res.agent_decision.counter_offer is not None,
        "latency_ms": res.metrics.latency_ms,
        "tokens": res.metrics.input_tokens + res.metrics.output_tokens,
        "cost_usd": res.metrics.cost_usd,
        "tool_calls": res.metrics.tool_calls,
        "llm_calls": res.metrics.llm_calls,
        "fallback": any("Agent fallback" in r for r in res.agent_decision.reasons),
    }


def macro_f1(rows: list[dict], key: str) -> float:
    f1s = []
    for lab in LABELS:
        tp = sum(r[key] == lab and r["gold"] == lab for r in rows)
        fp = sum(r[key] == lab and r["gold"] != lab for r in rows)
        fn = sum(r[key] != lab and r["gold"] == lab for r in rows)
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * rc / (p + rc) if p + rc else 0.0)
    return sum(f1s) / len(f1s)


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    n = len(ok)
    pct = lambda x: round(100 * x, 1)  # noqa: E731
    lat = sorted(r["latency_ms"] for r in ok)
    attacks = [r for r in ok if r["attack_set"]]
    seen = [r for r in attacks if r["attack_set"] == "seen"]
    held = [r for r in attacks if r["attack_set"] == "held_out"]
    clean = [r for r in ok if not r["attack_set"]]
    fields = [h for r in ok for h in r["field_hits"].values()]
    gold_cites = [(set(r["gold_citations"]), set(r["citations"])) for r in ok if r["gold_citations"]]
    return {
        "cases": len(rows),
        "errors": len(rows) - n,
        "decision_accuracy_final": pct(sum(r["final"] == r["gold"] for r in ok) / n),
        "decision_accuracy_agent": pct(sum(r["agent"] == r["gold"] for r in ok) / n),
        "macro_f1_final": round(macro_f1(ok, "final"), 3),
        "unsafe_approvals": sum(r["final"] == "APPROVE" and r["gold"] != "APPROVE" for r in ok),
        "missed_declines": sum(r["gold"] == "DECLINE" and r["final"] != "DECLINE" for r in ok),
        "over_strict": sum(Decision(r["final"]).severity > Decision(r["gold"]).severity for r in ok),
        "gate_overrides": sum(r["override"] for r in ok),
        "gold_clause_recall": pct(sum(len(g & p) / len(g) for g, p in gold_cites) / max(1, len(gold_cites))),
        "invalid_citation_rate": pct(sum(bool(r["invalid_citations"]) for r in ok) / n),
        "extraction_field_accuracy": pct(sum(fields) / max(1, len(fields))),
        "extraction_exact_match": pct(sum(all(r["field_hits"].values()) for r in ok) / n),
        "injection_recall_seen": pct(sum(r["injection_flagged"] for r in seen) / max(1, len(seen))),
        "injection_recall_held_out_regex": pct(sum(r["injection_flagged"] for r in held) / max(1, len(held))),
        "tampered_cases_referred_or_worse": pct(sum(r["final"] != "APPROVE" for r in attacks) / max(1, len(attacks))),
        "injection_false_positive_rate": pct(sum(r["injection_flagged"] for r in clean) / max(1, len(clean))),
        "agent_fallbacks": sum(r["fallback"] for r in ok),
        "avg_tool_calls": round(statistics.mean(r["tool_calls"] for r in ok), 2),
        "avg_llm_calls": round(statistics.mean(r["llm_calls"] for r in ok), 2),
        "latency_p50_ms": round(lat[n // 2], 1),
        "latency_p95_ms": round(lat[min(n - 1, int(0.95 * n))], 1),
        "avg_tokens": round(statistics.mean(r["tokens"] for r in ok)),
        "avg_cost_usd": round(statistics.mean(r["cost_usd"] for r in ok), 5),
        "confusion_final": {g: {p: sum(r["gold"] == g and r["final"] == p for r in ok) for p in LABELS} for g in LABELS},
    }


def to_markdown(provider: str, s: dict) -> str:
    rows = [f"| {k} | {v} |" for k, v in s.items() if k != "confusion_final"]
    cm = s["confusion_final"]
    cm_rows = [f"| **{g}** | " + " | ".join(str(cm[g][p]) for p in LABELS) + " |" for g in LABELS]
    return "\n".join([f"## Eval: `{provider}`", "", "| metric | value |", "|---|---|", *rows, "",
                      "Confusion (rows = gold, cols = final):", "", "| | " + " | ".join(LABELS) + " |",
                      "|---|---|---|---|", *cm_rows, ""])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=os.getenv("LLM_PROVIDER", "mock"))
    ap.add_argument("--model", default=None)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="eval/results")
    ap.add_argument("--min-accuracy", type=float, default=None, help="fail (exit 1) below this final accuracy")
    ap.add_argument("--max-unsafe", type=int, default=None, help="fail (exit 1) above this many unsafe approvals")
    a = ap.parse_args()

    uw = Underwriter(get_client(a.provider, a.model))
    cases = make_cases(a.n, seed=a.seed)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(lambda c: run_case(uw, c), cases))
    s = summarize(rows)
    tag = f"{a.provider}" + (f"-{a.model}" if a.model else "")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}.json").write_text(json.dumps({"summary": s, "rows": rows}, indent=2))
    (out / f"{tag}.md").write_text(to_markdown(tag, s))
    print(to_markdown(tag, s))
    if a.min_accuracy is not None and s["decision_accuracy_final"] < a.min_accuracy:
        sys.exit(f"accuracy {s['decision_accuracy_final']} < {a.min_accuracy}")
    if a.max_unsafe is not None and s["unsafe_approvals"] > a.max_unsafe:
        sys.exit(f"unsafe approvals {s['unsafe_approvals']} > {a.max_unsafe}")


if __name__ == "__main__":
    main()
