"""Hard policy rules (HL-1 to HL-6) as code.

These run deterministically and act as a safety gate around the LLM: the agent can be
stricter than the rules, never more lenient. Judgement conditions (HL-7) are deliberately
NOT encoded here; the agent has to find and apply them from the policy text.
"""

from __future__ import annotations

from loanpilot.schemas import Application, Decision, RuleResult
from loanpilot.tools import finance, risk

A, R, D = Decision.APPROVE, Decision.REFER, Decision.DECLINE


def evaluate(app: Application) -> list[RuleResult]:
    out: list[RuleResult] = []

    def add(cid: str, name: str, outcome: Decision, detail: str) -> None:
        out.append(RuleResult(clause_id=cid, name=name, outcome=outcome, detail=detail))

    # HL-1 age
    add("HL-1.1", "Minimum age", A if app.age >= 21 else D, f"age {app.age}")
    maturity = app.age + app.tenure_years
    if app.employment_type == "salaried":
        add("HL-1.2", "Age at maturity (salaried)", A if maturity <= 60 else D, f"age at maturity {maturity} (max 60)")
    else:
        add("HL-1.3", "Age at maturity (self-employed)", A if maturity <= 65 else D, f"age at maturity {maturity} (max 65)")

    # HL-2 income
    if app.employment_type == "salaried":
        ok = app.monthly_income >= 25_000
        add("HL-2.1", "Minimum income (salaried)", A if ok else D, f"income {app.monthly_income:,.0f} (min 25,000)")
    else:
        ok = app.monthly_income >= 35_000
        add("HL-2.2", "Minimum income (self-employed)", A if ok else D, f"income {app.monthly_income:,.0f} (min 35,000)")

    # HL-3 FOIR, HL-4 LTV
    aff = finance.affordability(app)
    foir_cid = "HL-3.3" if app.monthly_income >= finance.LAKH else "HL-3.2"
    foir_ok = aff.foir <= aff.foir_limit
    add(foir_cid, "FOIR limit", A if foir_ok else R,
        f"FOIR {aff.foir:.1%} vs limit {aff.foir_limit:.0%}; EMI {aff.emi:,.0f}"
        + ("" if foir_ok else f"; max loan by FOIR {aff.max_loan_by_foir:,.0f} (HL-3.4 counter-offer)"))
    ltv_cid = "HL-4.1" if app.loan_amount <= 30 * finance.LAKH else ("HL-4.2" if app.loan_amount <= 75 * finance.LAKH else "HL-4.3")
    ltv_ok = aff.ltv <= aff.ltv_limit + 1e-9
    add(ltv_cid, "LTV limit", A if ltv_ok else D,
        f"LTV {aff.ltv:.1%} vs cap {aff.ltv_limit:.0%}" + ("" if ltv_ok else f"; max loan by LTV {aff.max_loan_by_ltv:,.0f} (HL-4.4)"))

    # HL-5 bureau
    if app.bureau_score is None:
        add("HL-5.4", "New to credit", R, "no bureau history; manual income and banking assessment")
    else:
        s = app.bureau_score
        add("HL-5.1", "Bureau score", D if s < 650 else (R if s < 700 else A), f"score {s}")
    if app.max_dpd_12m >= 90:
        add("HL-5.2", "90+ DPD in 12m", D, f"max DPD 12m = {app.max_dpd_12m}")
    elif app.max_dpd_6m >= 30:
        add("HL-5.3", "30+ DPD in 6m", R, f"max DPD 6m = {app.max_dpd_6m}")
    else:
        add("HL-5.2", "Delinquency check", A, f"max DPD 12m = {app.max_dpd_12m}")

    # HL-6 risk model
    rs = risk.score(app)
    add("HL-6.1", "Risk model PD band", rs.band, f"PD {rs.pd:.2%}" + (f"; drivers: {', '.join(rs.reason_codes)}" if rs.reason_codes else ""))
    return out


def aggregate(results: list[RuleResult]) -> Decision:
    """HL-8.1: DECLINE beats REFER beats APPROVE."""
    return Decision.worst(Decision.APPROVE, *(r.outcome for r in results))
