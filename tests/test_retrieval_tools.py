import json

from loanpilot.tools import policy_search
from loanpilot.tools.registry import ToolContext, registry


def test_policy_parses_all_clauses():
    ids = policy_search.valid_clause_ids()
    assert {"HL-1.1", "HL-3.4", "HL-7.1", "HL-9.3"} <= ids and len(ids) == 29


def test_clause_id_lookup_is_exact():
    assert policy_search.get_index().search("what does HL-7.3 say", k=1)[0].clause_id == "HL-7.3"


def test_semantic_query_finds_judgement_clause():
    hits = [c.clause_id for c in policy_search.get_index().search("self-employed business vintage", k=3)]
    assert "HL-7.1" in hits


def test_tool_specs_are_valid_json_schema():
    specs = registry.specs()
    assert {s["name"] for s in specs} == {"check_policy_rules", "compute_affordability", "score_risk", "search_policy"}
    for s in specs:
        assert s["parameters"]["type"] == "object"
        json.dumps(s)


def test_invalid_args_return_error_instead_of_raising(good_app):
    ctx = ToolContext(application=good_app)
    out = registry.execute(ctx, "compute_affordability", '{"loan_amount": -5}')
    assert "error" in out and ctx.calls[-1]["ok"] is False
    assert "error" in registry.execute(ctx, "no_such_tool", "{}")
    assert "error" in registry.execute(ctx, "search_policy", "{not json")


def test_affordability_what_if(good_app):
    ctx = ToolContext(application=good_app)
    small = registry.execute(ctx, "compute_affordability", {"loan_amount": 2_000_000})
    full = registry.execute(ctx, "compute_affordability", {})
    assert small["emi"] < full["emi"] and small["within_foir"]


def test_tools_record_seen_clauses_for_grounding(good_app):
    ctx = ToolContext(application=good_app)
    registry.execute(ctx, "search_policy", {"query": "credit hunger enquiries"})
    assert "HL-7.4" in ctx.seen_clauses
