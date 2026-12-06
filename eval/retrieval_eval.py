"""Retrieval quality on a hand-written policy QA set: BM25 vs TF-IDF vs hybrid (RRF).

    python eval/retrieval_eval.py
"""

from __future__ import annotations

import json
from pathlib import Path

from loanpilot.tools.policy_search import get_index

QA = Path(__file__).resolve().parents[1] / "data" / "eval" / "policy_qa.jsonl"


def evaluate(method: str) -> dict:
    idx = get_index()
    rows = [json.loads(line) for line in QA.read_text().splitlines() if line.strip()]
    r1 = r3 = mrr = 0.0
    for row in rows:
        ranked = [idx.clauses[i].clause_id for i, _ in idx.rank(row["q"], method)]
        gold = set(row["gold"])
        first = next((k for k, cid in enumerate(ranked, 1) if cid in gold), None)
        r1 += first == 1
        r3 += first is not None and first <= 3
        mrr += 1 / first if first else 0
    n = len(rows)
    return {"method": method, "n": n, "recall@1": round(100 * r1 / n, 1), "recall@3": round(100 * r3 / n, 1),
            "mrr": round(mrr / n, 3)}


if __name__ == "__main__":
    print("| method | n | recall@1 | recall@3 | MRR |\n|---|---|---|---|---|")
    for m in ("bm25", "tfidf", "hybrid"):
        r = evaluate(m)
        print(f"| {r['method']} | {r['n']} | {r['recall@1']} | {r['recall@3']} | {r['mrr']} |")
