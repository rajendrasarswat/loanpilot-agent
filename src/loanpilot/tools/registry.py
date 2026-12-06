"""Typed tool registry.

Each tool declares a Pydantic argument model; the registry derives the JSON schema sent to the
LLM, validates the model's arguments before execution, and turns exceptions into structured
error messages the model can recover from instead of crashing the run.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from loanpilot.schemas import Application
from loanpilot.tools import finance, policy_search, risk, rules


@dataclass
class ToolContext:
    application: Application
    seen_clauses: set[str] = field(default_factory=set)  # clause ids surfaced by any tool (grounding)
    calls: list[dict] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[ToolContext, Any], Any]

    def json_schema(self) -> dict:
        s = self.args_model.model_json_schema()
        s.pop("title", None)
        return s


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, description: str, args_model: type[BaseModel]):
        def deco(fn):
            self._tools[name] = Tool(name, description, args_model, fn)
            return fn
        return deco

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict]:
        """Provider-neutral tool specs (name, description, JSON schema)."""
        return [{"name": t.name, "description": t.description, "parameters": t.json_schema()} for t in self._tools.values()]

    def execute(self, ctx: ToolContext, name: str, raw_args: str | dict | None) -> dict:
        record: dict = {"tool": name, "args": raw_args, "ok": False}
        try:
            tool = self._tools.get(name)
            if tool is None:
                raise KeyError(f"unknown tool '{name}'. Available: {', '.join(self.names)}")
            args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args or {})
            parsed = tool.args_model.model_validate(args)
            result = tool.fn(ctx, parsed)
            payload = result.model_dump() if isinstance(result, BaseModel) else result
            record.update(ok=True, result=payload)
        except (ValidationError, json.JSONDecodeError) as e:
            record["result"] = {"error": f"invalid arguments: {e}".splitlines()[0][:400]}
        except Exception as e:  # surfaced to the model so it can self-correct
            record["result"] = {"error": f"{type(e).__name__}: {e}"[:400]}
        ctx.calls.append(record)
        return record["result"]


registry = ToolRegistry()


class NoArgs(BaseModel):
    pass


class AffordabilityArgs(BaseModel):
    loan_amount: float | None = Field(default=None, gt=0, description="What-if loan amount in INR; omit to use the requested amount")
    tenure_years: int | None = Field(default=None, ge=1, le=30, description="What-if tenure in years; omit to use the requested tenure")


class SearchArgs(BaseModel):
    query: str = Field(min_length=2, description="Natural-language query or clause id, e.g. 'self-employed business vintage'")
    k: int = Field(default=4, ge=1, le=8)


@registry.register(
    "check_policy_rules",
    "Run the deterministic hard-rule checks (age, income, FOIR, LTV, bureau, delinquency, risk-model band) "
    "on the application. Returns one result per clause with outcome APPROVE/REFER/DECLINE.",
    NoArgs,
)
def _check_rules(ctx: ToolContext, _: NoArgs) -> dict:
    res = rules.evaluate(ctx.application)
    ctx.seen_clauses.update(r.clause_id for r in res)
    return {"results": [r.model_dump() for r in res], "aggregate": rules.aggregate(res).value}


@registry.register(
    "compute_affordability",
    "Compute EMI, FOIR, LTV and maximum eligible loan. Pass loan_amount/tenure_years to test a counter-offer.",
    AffordabilityArgs,
)
def _affordability(ctx: ToolContext, a: AffordabilityArgs) -> dict:
    app = ctx.application
    tenure = a.tenure_years or app.tenure_years
    out = finance.affordability(app, a.loan_amount, tenure).model_dump()
    out["max_tenure_allowed_by_age"] = finance.max_tenure(app)
    out["within_foir"] = out["foir"] <= out["foir_limit"]
    out["within_ltv"] = out["ltv"] <= out["ltv_limit"] + 1e-9
    return out


@registry.register(
    "score_risk",
    "Score the application with the PD scorecard. Returns 12-month probability of default, the HL-6.1 band and top risk drivers.",
    NoArgs,
)
def _score(ctx: ToolContext, _: NoArgs) -> dict:
    ctx.seen_clauses.add("HL-6.1")
    return risk.score(ctx.application).model_dump()


@registry.register(
    "search_policy",
    "Search the credit policy. Use it to find clauses relevant to this applicant's specific situation "
    "(employment type, job or business tenure, property status, builder, enquiries) and to fetch clause text for citations.",
    SearchArgs,
)
def _search(ctx: ToolContext, a: SearchArgs) -> dict:
    hits = policy_search.get_index().search(a.query, a.k)
    ctx.seen_clauses.update(h.clause_id for h in hits)
    return {"clauses": [h.model_dump() for h in hits]}
