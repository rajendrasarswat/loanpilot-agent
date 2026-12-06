import json

from conftest import ScriptedClient
from fastapi.testclient import TestClient

from loanpilot.api import app
from loanpilot.extract import llm_extract, parse_amount, regex_extract
from loanpilot.synth import make_cases


def test_parse_indian_amount_formats():
    assert parse_amount("55,00,000", None) == 5_500_000
    assert parse_amount("40.2", "lakh") == 4_020_000
    assert parse_amount("1.2", "Cr") == 12_000_000


def test_regex_extractor_recovers_synthetic_documents():
    for case in make_cases(40, seed=5):
        got = regex_extract(case.document)
        assert got["loan_amount"] == case.application.loan_amount
        assert got["bureau_score"] == case.application.bureau_score
        assert got["employment_type"] == case.application.employment_type


def test_llm_extraction_repairs_invalid_json():
    case = make_cases(1, seed=9)[0]
    good = json.dumps(case.application.model_dump())
    app, usage, calls, method = llm_extract(ScriptedClient(['{"age": "old"}', good]), case.document)
    assert method == "llm" and calls == 2 and app.loan_amount == case.application.loan_amount


def test_llm_extraction_falls_back_to_regex():
    case = make_cases(1, seed=9)[0]
    app, _, calls, method = llm_extract(ScriptedClient(["nope", "still nope"]), case.document)
    assert method == "regex_fallback" and app.age == case.application.age


client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["policy_clauses"] == 29


def test_underwrite_document_endpoint():
    doc = make_cases(1, seed=4)[0].document
    r = client.post("/v1/underwrite", json={"document": doc, "provider": "mock"})
    assert r.status_code == 200
    body = r.json()
    assert body["final_decision"] in {"APPROVE", "REFER", "DECLINE"} and body["tool_trace"]


def test_underwrite_requires_exactly_one_input():
    assert client.post("/v1/underwrite", json={}).status_code == 422


def test_policy_search_endpoint():
    r = client.get("/v1/policy/search", params={"q": "new to credit"})
    assert r.status_code == 200 and "HL-5.4" in [c["clause_id"] for c in r.json()]
