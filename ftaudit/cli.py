"""ftaudit: audit a chat fine-tuning JSONL file."""
from __future__ import annotations

import argparse
import json
import sys

from .audit import Config, audit, write_clean


def to_markdown(rep) -> str:
    s = rep.summary()
    t = s["approx_tokens"]
    lines = [f"# ftaudit: {s['file']}", "",
             f"- Lines: {s['lines']}, valid examples: {s['valid_examples']}",
             f"- Errors: {s['errors']}, warnings: {s['warnings']}",
             f"- Approx. tokens: total {t['total']:,}, p50 {t['p50']}, p95 {t['p95']}, max {t['max']}", ""]
    if s["by_check"]:
        lines += ["| Check | Count |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in s["by_check"].items()] + [""]
    if s["labels"]:
        lines += ["## Labels", "", "| Label | Examples |", "|---|---:|"] + \
                 [f"| {k} | {v} |" for k, v in s["labels"].items()] + [""]
    if rep.issues:
        lines += ["## Issues", "", "| Severity | Check | Line | Detail |", "|---|---|---:|---|"]
        order = {"error": 0, "warning": 1, "info": 2}
        for i in sorted(rep.issues, key=lambda i: (order[i.severity], i.line or 0)):
            lines.append(f"| {i.severity} | {i.check} | {i.line or ''} | {i.message.replace('|', '/')} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ftaudit", description=__doc__)
    ap.add_argument("train")
    ap.add_argument("--eval", help="eval/validation JSONL to check for train/eval leakage")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--label-field", help="dotted path to a label (e.g. metadata.intent) or 'assistant'")
    ap.add_argument("--near-dup", type=float, default=0.8)
    ap.add_argument("--write-clean", metavar="OUT", help="write valid, de-duplicated lines to OUT")
    ap.add_argument("--md")
    ap.add_argument("--json")
    ap.add_argument("--fail-on", choices=["error", "warning", "none"], default="error")
    a = ap.parse_args(argv)
    cfg = Config(max_tokens=a.max_tokens, label_field=a.label_field, near_dup_threshold=a.near_dup)
    try:
        rep = audit(a.train, cfg, a.eval)
    except (OSError, UnicodeDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    md = to_markdown(rep)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(md)
    if a.json:
        open(a.json, "w", encoding="utf-8").write(json.dumps(
            {"summary": rep.summary(), "issues": [i.to_dict() for i in rep.issues]}, indent=2) + "\n")
    if not a.md and not a.json:
        print(md)
    if a.write_clean:
        kept = write_clean(a.train, a.write_clean, rep)
        print(f"{kept} lines written to {a.write_clean}", file=sys.stderr)
    s = rep.summary()
    if a.fail_on == "error":
        return 1 if s["errors"] else 0
    if a.fail_on == "warning":
        return 1 if s["errors"] or s["warnings"] else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
