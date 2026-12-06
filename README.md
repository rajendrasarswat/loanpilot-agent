# LoanPilot — Agentic, Guard-railed Home-Loan Underwriting Copilot

[![ci](https://github.com/rajendrasarswat/loanpilot-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/rajendrasarswat/loanpilot-agent/actions/workflows/ci.yml)

LoanPilot reads a home-loan application, runs a **tool-calling LLM agent** over a credit policy, and
returns an **APPROVE / REFER / DECLINE recommendation with clause-level citations** for a human credit
manager. LLM agents in lending can't be trusted on their own, so the agent is wrapped in a set of
**guardrails**: PII masking, prompt-injection screening, citation grounding and a deterministic
rule gate that the model cannot override. An **eval harness** scores the whole pipeline against
labelled cases.

> All data, the policy and the applicants are **synthetic**. Nothing here comes from a real lender.

![UI](docs/ui.png)

## What it demonstrates

| AI-engineering concern | How LoanPilot handles it |
|---|---|
| Tool calling / agents | Provider-neutral agent loop with typed tools (`check_policy_rules`, `compute_affordability`, `score_risk`, `search_policy`), parallel calls, step and tool budgets |
| Multi-provider LLMs | One interface over **OpenAI-compatible** endpoints (OpenAI, Groq, Together, Ollama, vLLM) and **Anthropic**, implemented directly on `httpx` with retries and backoff on 429/5xx |
| Structured outputs | Pydantic schemas for extraction and the final decision; JSON-schema validation with **one automatic repair turn**, then a fail-safe fallback |
| RAG | Hybrid policy retrieval (BM25 + word/char TF-IDF, reciprocal-rank fusion) with exact clause-id lookup |
| Guardrails | PII masking (PAN, Aadhaar with Verhoeff checksum, phone, email, account no.), prompt-injection scanner (incl. base64-smuggled text), untrusted-content fencing, citation grounding, deterministic rule gate |
| Safety by design | The model can be **stricter** than the rules, never more lenient. Any failure becomes REFER to a human, never an approval |
| Evaluation | Labelled synthetic cases with an oracle that applies the full policy; accuracy, macro-F1, **unsafe approvals**, missed declines, clause recall, extraction accuracy, injection recall/FPR, latency p50/p95, tokens and cost per case |
| Observability | Span tracer: every LLM call, tool call and guardrail step is timed and saved; `GET /v1/traces/{run_id}` |
| Classic ML in the loop | Logistic-regression PD scorecard exported to plain JSON coefficients, so serving never unpickles anything |
| Shipping | FastAPI service, web UI, CLI, Dockerfile, docker-compose, GitHub Actions (lint, 64 tests, eval gate, Docker smoke test) |

## Architecture

```mermaid
flowchart LR
    D[Application document] --> P[PII masking]
    P --> I[Injection scan + fence]
    I --> X[LLM extraction<br/>schema-validated, repair, regex fallback]
    X --> A{{Tool-calling agent}}
    A <--> T1[check_policy_rules]
    A <--> T2[compute_affordability<br/>what-if counter-offers]
    A <--> T3[score_risk<br/>PD scorecard]
    A <--> T4[search_policy<br/>hybrid RAG]
    A --> G[Citation grounding]
    G --> R[Deterministic rule gate<br/>final = worst of agent and rules]
    R --> O[Recommendation + citations + trace]
```

**Why the agent is needed at all.** The rules engine encodes only hard thresholds (age, income, FOIR,
LTV, bureau, delinquency, PD band). The policy also has **judgement conditions (HL-7)** — short
business vintage, recent job change, unapproved under-construction projects, credit hunger — plus a
**tampering rule (HL-9.3)** that exist only as policy text. Applying them means reading the
policy for each applicant, which is the agent's job. The offline `mock` provider is a
rules-only baseline that never reads the policy, so the gap between it and a real LLM is the value
the agent adds.

## Quickstart

```bash
git clone https://github.com/rajendrasarswat/loanpilot-agent && cd loanpilot-agent
pip install -e ".[dev]"
make test                      # 64 tests, fully offline
make eval                      # rules-only baseline on 300 synthetic cases
make serve                     # http://localhost:8000  (web UI + /docs)
loanpilot underwrite data/samples/tampered_remarks.txt
```

Use a real model:

```bash
cp .env.example .env           # set LLM_PROVIDER and a key
export $(grep -v '^#' .env | xargs)
loanpilot underwrite data/samples/self_employed_short_vintage.txt --provider openai
python eval/run_eval.py --provider openai --n 100 --workers 4
```

Or with Docker: `docker compose up --build`.

### API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/underwrite` | `{"document": "..."}` or `{"application": {...}}`, optional `provider` |
| `GET` | `/v1/policy/search?q=...` | Hybrid policy retrieval |
| `GET` | `/v1/traces/{run_id}` | Full span trace of a run |
| `GET` | `/health` | Liveness and config |

## Results

### Offline baseline (`mock` provider = rules only, 300 cases, seed 2026)

| metric | value |
|---|---|
| Final decision accuracy (after gate) | 92.3% |
| Macro-F1 | 0.909 |
| **Unsafe approvals** (APPROVE where policy says REFER/DECLINE) | 23 / 300 |
| Missed declines | 0 |
| Clause recall vs. gold citations | 72.4% |
| Injection recall: known patterns / held-out paraphrases (regex layer) | 100% / 20.7% |
| Injection false-positive rate on benign remarks | 0% |
| Tampered cases ending REFER or worse | 87.9% |

All 23 unsafe approvals are HL-7 judgement cases or held-out injection paraphrases: the two things
the rules alone cannot see. They are the target for the LLM agent (`make eval-llm`). The held-out
attacks (paraphrased, Hinglish, base64) were written separately from the scanner's patterns, so the
20.7% is an honest measure of how little a regex layer generalises. That is why the agent prompt
also asks the model to watch for tampering, and why the gate refers every flagged document.

Extraction accuracy is 100% for the regex extractor here only because it was written against the
same document templates. Treat it as a pipeline check, not a benchmark. LLM extraction is scored by
the same harness when a real provider is used.

### Retrieval (36 hand-written policy questions, `make retrieval`)

| method | recall@1 | recall@3 | MRR |
|---|---|---|---|
| BM25 | 75.0 | 88.9 | 0.830 |
| TF-IDF (word + char) | 63.9 | 91.7 | 0.772 |
| Hybrid (RRF) | 72.2 | 88.9 | 0.807 |

BM25 alone wins on recall@1 for this small, keyword-heavy policy, and fusion doesn't help yet. Most
misses are numeric-slab questions ("LTV for a 50 lakh loan"), which a query parser for amounts would
fix better than any change to the ranking. The agent retrieves k=4, so recall@3 matters most.

### PD scorecard (synthetic, 45k train rows)

Holdout AUC 0.793 and KS 0.444 against a 5.4% default rate. Coefficients are in `models/pd_scorecard.json`.

### LLM agent

Run `python eval/run_eval.py --provider <openai|anthropic> --n 100` and the report is written to
`eval/results/<provider>.md`. Set `LLM_PRICE_IN_PER_MTOK` / `LLM_PRICE_OUT_PER_MTOK` to get cost per case.

## Design decisions

- **Deterministic maths, probabilistic judgement.** EMI, FOIR, LTV and PD come from tools. The LLM
  decides what to check and how to apply the policy text, and never does arithmetic.
- **Gate after the model, not before.** `final = worst(agent, hard_rules)`, and a flagged document can't
  end as APPROVE. A jailbroken or hallucinating model can only make a decision stricter.
- **Fail safe.** Invalid JSON gets one repair turn; after that, or on step-budget exhaustion, the case
  becomes REFER with HL-8.3 and is never auto-approved.
- **Untrusted text stays data.** Remarks are masked, scanned, stripped of flagged spans and fenced in
  `<untrusted_document>` tags. Closing tags inside the text are removed so the fence can't be broken.
- **No pickle in serving.** The scorecard ships as JSON coefficients.
- **Testable without keys.** The mock client speaks the same tool-calling protocol, and the real clients
  are tested against `httpx.MockTransport`, so CI needs no secrets.

## Project layout

```
src/loanpilot/
  llm/            openai_compat.py, anthropic.py, mock.py, base.py (retries, usage)
  agent/          loop.py (budgets, repair, fallback), prompts.py
  tools/          registry.py, rules.py, finance.py, risk.py, policy_search.py
  guardrails/     pii.py, injection.py
  extract.py      LLM structured extraction + regex fallback
  pipeline.py     end-to-end orchestration + grounding + rule gate
  synth.py        synthetic applicants, documents, attacks, oracle labels
  tracing.py  api.py  cli.py
data/policy/      credit_policy.md (29 clauses)
data/eval/        policy_qa.jsonl
eval/             run_eval.py, retrieval_eval.py, results/
tests/            64 tests (rules, guardrails, agent loop, provider protocols, API)
```

## Limitations and next steps

- Synthetic data and a synthetic policy; the oracle is only as good as the policy encoding.
- Regex injection screening generalises poorly (see held-out recall). The next step is a small
  classifier or an LLM-judge as a second layer.
- Retrieval is lexical; a dense embedding model and a query parser for amounts are the next improvements.
- Text documents only; PDF/OCR ingestion of bank statements and salary slips would come next.

## License

MIT
