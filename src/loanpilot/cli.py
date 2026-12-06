"""Command line: `loanpilot underwrite file.txt`, `loanpilot sample`, `loanpilot serve`, `loanpilot train`."""

from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="loanpilot")
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("underwrite", help="underwrite an application document (path or '-' for stdin)")
    u.add_argument("path")
    u.add_argument("--provider", default=None)
    s = sub.add_parser("sample", help="print a synthetic application document")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--index", type=int, default=0)
    sv = sub.add_parser("serve", help="run the API")
    sv.add_argument("--port", type=int, default=8000)
    sub.add_parser("train", help="retrain the PD scorecard on synthetic data")
    a = p.parse_args(argv)

    if a.cmd == "underwrite":
        from loanpilot.llm import get_client
        from loanpilot.pipeline import Underwriter
        doc = sys.stdin.read() if a.path == "-" else open(a.path, encoding="utf-8").read()
        res = Underwriter(get_client(a.provider)).run_document(doc)
        print(json.dumps({
            "run_id": res.run_id,
            "final_decision": res.final_decision.value,
            "agent_decision": res.agent_decision.model_dump(mode="json"),
            "guardrails": res.guardrails.model_dump(),
            "metrics": res.metrics.model_dump(),
        }, indent=2))
    elif a.cmd == "sample":
        from loanpilot.synth import make_cases
        print(make_cases(a.index + 1, seed=a.seed)[a.index].document)
    elif a.cmd == "serve":
        import uvicorn
        uvicorn.run("loanpilot.api:app", host="0.0.0.0", port=a.port)
    elif a.cmd == "train":
        from loanpilot.tools.risk import train_and_export
        print(json.dumps(train_and_export()["metrics"], indent=2))


if __name__ == "__main__":
    main()
