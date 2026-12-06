"""Typed data contracts shared by the extractor, tools, agent and API."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Decision(str, Enum):
    APPROVE = "APPROVE"
    REFER = "REFER"
    DECLINE = "DECLINE"

    @property
    def severity(self) -> int:
        return {"APPROVE": 0, "REFER": 1, "DECLINE": 2}[self.value]

    @classmethod
    def worst(cls, *decisions: Decision) -> Decision:
        return max(decisions, key=lambda d: d.severity)


class Application(BaseModel):
    """Structured home-loan application (the extractor's output)."""

    applicant_name: str = Field(description="Applicant full name")
    age: int = Field(ge=18, le=80)
    employment_type: Literal["salaried", "self_employed"]
    monthly_income: float = Field(gt=0, description="Net monthly income in INR")
    existing_emi: float = Field(ge=0, default=0, description="Sum of existing monthly EMIs in INR")
    current_job_years: float | None = Field(default=None, ge=0, description="Years in current job (salaried)")
    total_experience_years: float | None = Field(default=None, ge=0)
    business_vintage_years: float | None = Field(default=None, ge=0, description="Years business has operated (self-employed)")
    bureau_score: int | None = Field(default=None, description="Bureau score 300-900; null if new to credit")
    max_dpd_12m: int = Field(ge=0, default=0, description="Worst days-past-due in the last 12 months")
    max_dpd_6m: int = Field(ge=0, default=0, description="Worst days-past-due in the last 6 months")
    enquiries_3m: int = Field(ge=0, default=0, description="Hard credit enquiries in the last 3 months")
    property_value: float = Field(gt=0)
    property_status: Literal["ready", "under_construction"] = "ready"
    builder_approved: bool = True
    loan_amount: float = Field(gt=0)
    tenure_years: int = Field(ge=1, le=30)
    annual_rate_pct: float = Field(default=8.75, gt=0, lt=30)
    remarks: str = ""

    @field_validator("bureau_score")
    @classmethod
    def _score_range(cls, v: int | None) -> int | None:
        if v is not None and not 300 <= v <= 900:
            raise ValueError("bureau_score must be within 300-900")
        return v


class RuleResult(BaseModel):
    clause_id: str
    name: str
    outcome: Decision
    detail: str


class Affordability(BaseModel):
    emi: float
    foir: float
    foir_limit: float
    ltv: float
    ltv_limit: float
    max_loan_by_foir: float
    max_loan_by_ltv: float
    max_eligible_loan: float


class RiskScore(BaseModel):
    pd: float
    band: Decision
    reason_codes: list[str]


class PolicyClause(BaseModel):
    clause_id: str
    title: str
    text: str
    score: float = 0.0


class CounterOffer(BaseModel):
    loan_amount: float
    tenure_years: int
    emi: float
    rationale: str


class AgentDecision(BaseModel):
    """The JSON object the LLM must return as its final answer."""

    decision: Decision
    citations: list[str] = Field(description="Policy clause ids, e.g. HL-3.2")
    reasons: list[str] = Field(description="Short factual reasons, one per finding")
    conditions: list[str] = Field(default_factory=list, description="Conditions / documents required")
    counter_offer: CounterOffer | None = None
    summary: str = Field(description="2-3 sentence underwriting note for the credit manager")


class GuardrailReport(BaseModel):
    pii_masked: dict[str, int] = Field(default_factory=dict)
    injection_detected: bool = False
    injection_score: float = 0.0
    injection_spans: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    rule_override: bool = False
    override_detail: str = ""


class RunMetrics(BaseModel):
    latency_ms: float
    llm_calls: int
    tool_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float


class UnderwritingResult(BaseModel):
    run_id: str
    provider: str
    application: Application
    agent_decision: AgentDecision
    final_decision: Decision
    rule_results: list[RuleResult]
    guardrails: GuardrailReport
    metrics: RunMetrics
    tool_trace: list[dict] = Field(default_factory=list)
