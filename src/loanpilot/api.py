"""FastAPI service: POST a document or structured application, get a guarded recommendation."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator

from loanpilot import __version__
from loanpilot.llm import LLMError, get_client
from loanpilot.paths import project_root
from loanpilot.pipeline import Underwriter
from loanpilot.schemas import Application, UnderwritingResult
from loanpilot.tools import policy_search
from loanpilot.tracing import load_trace

app = FastAPI(title="LoanPilot", version=__version__,
              description="Agentic, guard-railed home-loan underwriting copilot")
_WEB = project_root() / "web" / "index.html"
_underwriters: dict[str, Underwriter] = {}


def _uw(provider: str | None) -> Underwriter:
    key = provider or os.getenv("LLM_PROVIDER", "mock")
    if key not in _underwriters:
        _underwriters[key] = Underwriter(get_client(key))
    return _underwriters[key]


class UnderwriteRequest(BaseModel):
    document: str | None = Field(default=None, max_length=20_000, description="Raw application text")
    application: Application | None = None
    provider: str | None = Field(default=None, description="mock | openai | anthropic (defaults to LLM_PROVIDER)")

    @model_validator(mode="after")
    def _one_input(self):
        if (self.document is None) == (self.application is None):
            raise ValueError("provide exactly one of 'document' or 'application'")
        return self


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "default_provider": os.getenv("LLM_PROVIDER", "mock"),
            "policy_clauses": len(policy_search.valid_clause_ids())}


@app.post("/v1/underwrite", response_model=UnderwritingResult)
def underwrite(req: UnderwriteRequest) -> UnderwritingResult:
    try:
        uw = _uw(req.provider)
        return uw.run_document(req.document) if req.document is not None else uw.run_application(req.application)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except LLMError as e:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {e}") from e


@app.get("/v1/policy/search")
def search_policy(q: str, k: int = 4) -> list[dict]:
    return [c.model_dump() for c in policy_search.get_index().search(q, min(max(k, 1), 8))]


@app.get("/v1/traces/{run_id}")
def trace(run_id: str) -> dict:
    t = load_trace(run_id)
    if t is None:
        raise HTTPException(status_code=404, detail="trace not found")
    return t


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(_WEB)
