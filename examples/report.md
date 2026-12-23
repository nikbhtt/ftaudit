# ftaudit: examples/train.jsonl

- Lines: 109, valid examples: 105
- Errors: 4, warnings: 12
- Approx. tokens: total 6,702, p50 65, p95 69, max 69

| Check | Count |
|---|---:|
| boilerplate | 1 |
| conflict | 1 |
| duplicate | 1 |
| empty | 1 |
| eval-file | 1 |
| imbalance | 1 |
| json | 1 |
| leakage | 6 |
| near-duplicate | 3 |
| pii | 2 |
| roles | 2 |

## Labels

| Label | Examples |
|---|---:|
| refund | 63 |
| shipping | 26 |
| password | 13 |
| invoice | 3 |

## Issues

| Severity | Check | Line | Detail |
|---|---|---:|---|
| error | roles | 10 | last message must be from the assistant (nothing to learn otherwise) |
| error | json | 13 | invalid JSON: Expecting ',' delimiter |
| error | empty | 20 | message 2 (assistant) has empty content |
| error | roles | 23 | message 1: system message must come first |
| warning | imbalance |  | label 'refund' has 63 examples (60%), 'invoice' only 3 |
| warning | conflict | 2 | same prompt has 2 different answers (lines 2, 108) |
| warning | duplicate | 6 | exact duplicate of line 5 |
| warning | boilerplate | 16 | assistant text contains AI boilerplate; the model will learn it |
| warning | pii | 19 | email in user message (riy…st) |
| warning | pii | 19 | card in user message (411…11) |
| warning | leakage | 94 | prompt 80% similar to eval line 4 |
| warning | leakage | 101 | prompt 80% similar to eval line 4 |
| warning | leakage | 105 | prompt 90% similar to eval line 7 |
| warning | leakage | 106 | prompt 90% similar to eval line 7 |
| warning | leakage | 107 | prompt 90% similar to eval line 7 |
| warning | leakage | 109 | prompt also in eval set (eval line 1) |
| info | eval-file |  | eval file has 2 issues of its own; audit it separately |
| info | near-duplicate | 101 | prompt is 80% similar to line 94 |
| info | near-duplicate | 106 | prompt is 90% similar to line 105 |
| info | near-duplicate | 107 | prompt is 90% similar to line 105 |
