# ftaudit

[![CI](https://github.com/nikbhtt/ftaudit/actions/workflows/ci.yml/badge.svg)](https://github.com/nikbhtt/ftaudit/actions/workflows/ci.yml)

**Check a chat fine-tuning dataset before you pay for the training run.** ftaudit reads chat-format JSONL (one `{"messages": [...]}` per line, the format used by the OpenAI and most open-source fine-tuning APIs). It reports the problems that get a job rejected or quietly make the model worse.

| Check | Severity | What it catches |
|---|---|---|
| `json`, `schema` | error | Broken JSON; missing `messages`; unknown roles; a `weight` other than 0 or 1. |
| `roles` | error / warning | A system message that isn't first; no user turn; a last message that isn't from the assistant (there's nothing to learn). Two user or two assistant turns in a row is a warning. |
| `empty` | error | Blank messages (tool-call turns are allowed). |
| `length` | warning | Conversations over `--max-tokens`, and empty-ish answers. Token counts are a close approximation with no tokenizer download. |
| `duplicate` | warning | The exact same conversation after normalising case, spacing and punctuation. |
| `conflict` | warning | The same prompt with different target answers. The model can't learn both. |
| `near-duplicate` | info | Prompts at 80% or more shingle similarity, found with MinHash LSH. This is usually templated data that adds little. |
| `pii` | warning | Emails, Indian and US phone numbers, card numbers (Luhn-checked) and API keys. Values are shown masked. |
| `boilerplate` | warning | Assistant answers with "As an AI language model…" style text the model would learn to repeat. |
| `imbalance` | warning | A label with more than 80% share, or more than 10 times the smallest label. The label is read from a field (`--label-field metadata.intent`) or from short assistant answers (`--label-field assistant`). |
| `leakage` | warning | Training prompts that are identical or nearly identical to prompts in your eval set (`--eval`). Leakage inflates your eval scores. |

`--write-clean OUT` writes a copy without the invalid lines and exact duplicates. Every kept line is copied **byte for byte**; ftaudit never rewrites your data.

## Use

```bash
pip install -e .
ftaudit train.jsonl --eval val.jsonl --label-field metadata.intent --max-tokens 4096 \
    --md report.md --json report.json --write-clean train.clean.jsonl
```

Exit codes:
- `1`: errors were found (with `--fail-on warning`, warnings also count);
- `0`: clean;
- `2`: the file can't be read.

## Example

`python examples/make_examples.py` writes a **synthetic** support-bot dataset of 109 lines, plus a 10-line eval split. It contains the defects real exports tend to have:
- a duplicated line, a line with no assistant answer, broken JSON and a whitespace-only answer;
- a misplaced system message and a boilerplate answer;
- a card number and an email in a prompt;
- a conflicting answer and an eval example pasted into train;
- a 63 / 26 / 13 / 3 intent split.

[examples/report.md](examples/report.md) catches all of them.

It also flags something the generator didn't plant on purpose: several training prompts are 80–90% similar to eval prompts, because both come from the same templates. That's exactly the kind of leakage that inflates eval scores.

## Limits

- Token counts are approximate (about ±10% against common BPE tokenizers). Leave headroom under hard limits.
- PII detection is pattern-based. It catches common identifiers, not names or addresses.
- Near-duplicate and leakage checks compare prompts (system plus user text), not answers.

## Tests

```bash
pip install -e ".[dev]" && pytest -q
```

The tests cover:
- the text helpers and PII masking;
- every schema and role error;
- content parts and tool calls;
- duplicates, conflicts and near-duplicates;
- length, boilerplate and imbalance;
- train/eval leakage;
- byte-exact cleaning;
- the example dataset end to end.

MIT licensed.
