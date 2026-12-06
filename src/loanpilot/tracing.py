"""Minimal span tracer: every LLM call, tool call and guardrail step is timed and persisted."""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

TRACE_DIR = Path(os.getenv("LOANPILOT_TRACE_DIR", "traces"))


class Tracer:
    def __init__(self, run_id: str | None = None):
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.spans: list[dict] = []
        self.t0 = time.perf_counter()

    @contextmanager
    def span(self, name: str, **attrs):
        start = time.perf_counter()
        rec = {"name": name, "start_ms": round((start - self.t0) * 1000, 2), **attrs}
        try:
            yield rec
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            rec["duration_ms"] = round((time.perf_counter() - start) * 1000, 2)
            self.spans.append(rec)

    @property
    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.t0) * 1000, 2)

    def save(self, extra: dict | None = None) -> Path | None:
        if os.getenv("LOANPILOT_TRACES", "1") == "0":
            return None
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        path = TRACE_DIR / f"{self.run_id}.json"
        path.write_text(json.dumps({"run_id": self.run_id, "spans": self.spans, **(extra or {})}, indent=2, default=str))
        return path


def load_trace(run_id: str) -> dict | None:
    if not run_id.isalnum():
        return None
    p = TRACE_DIR / f"{run_id}.json"
    return json.loads(p.read_text()) if p.exists() else None
