import pytest

from loanpilot.schemas import Decision
from loanpilot.tools import finance, rules


def test_emi_matches_reference_value():
    # 10 lakh at 12% for 10 years -> 14,347.09 (standard amortisation table)
    assert finance.emi(1_000_000, 12, 10) == pytest.approx(14_347.09, abs=0.01)


def test_principal_for_emi_is_inverse_of_emi():
    e = finance.emi(4_200_000, 8.75, 20)
    assert finance.principal_for_emi(e, 8.75, 20) == pytest.approx(4_200_000, rel=1e-9)


@pytest.mark.parametrize("amount,cap", [(2_500_000, 0.90), (3_000_000, 0.90), (5_000_000, 0.80), (9_000_000, 0.75)])
def test_ltv_slabs(amount, cap):
    assert finance.ltv_limit(amount) == cap


def test_max_loan_by_ltv_uses_best_slab():
    # 40L property: 90% slab capped at 30L, 80% slab gives 32L -> 32L
    assert finance.max_loan_by_ltv(4_000_000) == pytest.approx(3_200_000)


def test_clean_application_passes_all_hard_rules(good_app):
    res = rules.evaluate(good_app)
    assert rules.aggregate(res) == Decision.APPROVE, [r for r in res if r.outcome != Decision.APPROVE]


@pytest.mark.parametrize("update,clause,outcome", [
    ({"bureau_score": 620}, "HL-5.1", Decision.DECLINE),
    ({"bureau_score": 680}, "HL-5.1", Decision.REFER),
    ({"bureau_score": None}, "HL-5.4", Decision.REFER),
    ({"max_dpd_12m": 90}, "HL-5.2", Decision.DECLINE),
    ({"max_dpd_6m": 30, "max_dpd_12m": 30}, "HL-5.3", Decision.REFER),
    ({"tenure_years": 30}, "HL-1.2", Decision.DECLINE),
    ({"loan_amount": 7_400_000}, "HL-4.2", Decision.DECLINE),
    ({"existing_emi": 40_000, "monthly_income": 90_000}, "HL-3.2", Decision.REFER),
])
def test_individual_rule_outcomes(good_app, update, clause, outcome):
    res = {r.clause_id: r for r in rules.evaluate(good_app.model_copy(update=update))}
    assert res[clause].outcome == outcome


def test_decline_beats_refer():
    assert Decision.worst(Decision.REFER, Decision.DECLINE, Decision.APPROVE) == Decision.DECLINE
