"""Locate project data (policy, model, web UI) for both editable installs and containers."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def project_root() -> Path:
    if env := os.getenv("LOANPILOT_HOME"):
        return Path(env)
    for parent in Path(__file__).resolve().parents:
        if (parent / "data" / "policy" / "credit_policy.md").exists():
            return parent
    return Path.cwd()
