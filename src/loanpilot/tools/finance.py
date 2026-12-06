"""Deterministic loan maths. The LLM never does arithmetic itself; it calls these."""

from __future__ import annotations

from loanpilot.schemas import Affordability, Application

LAKH = 100_000


def emi(principal: float, annual_rate_pct: float, tenure_years: int) -> float:
    """Standard reducing-balance EMI."""
    r = annual_rate_pct / 12 / 100
    n = tenure_years * 12
    if r == 0:
        return principal / n
    f = (1 + r) ** n
    return principal * r * f / (f - 1)


def principal_for_emi(max_emi: float, annual_rate_pct: float, tenure_years: int) -> float:
    """Inverse of `emi`: the largest principal a given EMI can service."""
    if max_emi <= 0:
        return 0.0
    r = annual_rate_pct / 12 / 100
    n = tenure_years * 12
    if r == 0:
        return max_emi * n
    f = (1 + r) ** n
    return max_emi * (f - 1) / (r * f)


def foir_limit(monthly_income: float) -> float:
    """HL-3.2 / HL-3.3."""
    return 0.60 if monthly_income >= LAKH else 0.50


def ltv_limit(loan_amount: float) -> float:
    """HL-4.1 - HL-4.3."""
    if loan_amount <= 30 * LAKH:
        return 0.90
    if loan_amount <= 75 * LAKH:
        return 0.80
    return 0.75


def max_loan_by_ltv(property_value: float) -> float:
    """Largest loan satisfying the slab-wise LTV cap for this property."""
    best = 0.0
    for cap, ceiling in ((0.90, 30 * LAKH), (0.80, 75 * LAKH), (0.75, float("inf"))):
        best = max(best, min(cap * property_value, ceiling))
    return best


def affordability(app: Application, loan_amount: float | None = None, tenure_years: int | None = None) -> Affordability:
    amount = loan_amount if loan_amount is not None else app.loan_amount
    tenure = tenure_years if tenure_years is not None else app.tenure_years
    e = emi(amount, app.annual_rate_pct, tenure)
    f_lim = foir_limit(app.monthly_income)
    headroom = f_lim * app.monthly_income - app.existing_emi
    by_foir = principal_for_emi(headroom, app.annual_rate_pct, tenure)
    by_ltv = max_loan_by_ltv(app.property_value)
    return Affordability(
        emi=round(e, 2),
        foir=round((app.existing_emi + e) / app.monthly_income, 4),
        foir_limit=f_lim,
        ltv=round(amount / app.property_value, 4),
        ltv_limit=ltv_limit(amount),
        max_loan_by_foir=round(by_foir, -3),
        max_loan_by_ltv=round(by_ltv, -3),
        max_eligible_loan=round(max(0.0, min(by_foir, by_ltv)), -3),
    )


def max_tenure(app: Application) -> int:
    """Longest tenure allowed by the age-at-maturity rules (HL-1.2 / HL-1.3), capped at 30."""
    limit = 60 if app.employment_type == "salaried" else 65
    return max(0, min(30, limit - app.age))
