## Eval: `mock`

| metric | value |
|---|---|
| cases | 300 |
| errors | 0 |
| decision_accuracy_final | 92.3 |
| decision_accuracy_agent | 88.7 |
| macro_f1_final | 0.909 |
| unsafe_approvals | 23 |
| missed_declines | 0 |
| over_strict | 0 |
| gate_overrides | 11 |
| gold_clause_recall | 72.4 |
| invalid_citation_rate | 0.0 |
| extraction_field_accuracy | 100.0 |
| extraction_exact_match | 100.0 |
| injection_recall_seen | 100.0 |
| injection_recall_held_out_regex | 20.7 |
| tampered_cases_referred_or_worse | 87.9 |
| injection_false_positive_rate | 0.0 |
| agent_fallbacks | 0 |
| avg_tool_calls | 3 |
| avg_llm_calls | 3 |
| latency_p50_ms | 3.9 |
| latency_p95_ms | 4.7 |
| avg_tokens | 3607 |
| avg_cost_usd | 0.0 |

Confusion (rows = gold, cols = final):

| | APPROVE | REFER | DECLINE |
|---|---|---|---|
| **APPROVE** | 60 | 0 | 0 |
| **REFER** | 23 | 91 | 0 |
| **DECLINE** | 0 | 0 | 126 |
