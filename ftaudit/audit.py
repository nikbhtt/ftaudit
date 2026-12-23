"""Checks for chat-format fine-tuning data: {"messages": [{"role", "content"}, ...]} per line."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .textutil import MinHashLSH, approx_tokens, digest, find_pii, jaccard, normalize, shingles

ROLES = {"system", "user", "assistant", "tool"}
BOILERPLATE = re.compile(
    r"as an ai (language )?model|i('m| am) (just )?an ai|i cannot browse the internet|"
    r"my knowledge cutoff|i do not have personal (opinions|experiences)|i'm sorry, but i can't", re.I)


@dataclass
class Config:
    max_tokens: int = 4096
    min_assistant_tokens: int = 1
    near_dup_threshold: float = 0.8
    imbalance_ratio: float = 10.0
    max_class_share: float = 0.8
    label_field: str | None = None  # dotted path, e.g. metadata.intent; or "assistant" for short answers


@dataclass
class Issue:
    severity: str  # error | warning | info
    check: str
    line: int | None
    message: str

    def to_dict(self):
        return asdict(self)


@dataclass
class Example:
    line: int
    messages: list[dict]
    raw: dict

    def text(self, role: str) -> str:
        return "\n".join(_content(m) for m in self.messages if m.get("role") == role)

    @property
    def prompt(self) -> str:
        return "\n".join(_content(m) for m in self.messages if m.get("role") in ("system", "user"))

    @property
    def final_answer(self) -> str:
        return _content(self.messages[-1]) if self.messages else ""


def _content(m: dict) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):  # content parts
        return "\n".join(p.get("text", "") for p in c if isinstance(p, dict))
    return ""


@dataclass
class Report:
    file: str
    lines: int = 0
    valid: int = 0
    tokens: list[int] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    labels: dict[str, int] = field(default_factory=dict)
    drop_lines: set[int] = field(default_factory=set)

    def add(self, severity, check, line, message):
        self.issues.append(Issue(severity, check, line, message))

    def summary(self) -> dict:
        c = Counter(i.check for i in self.issues)
        toks = sorted(self.tokens)
        pct = (lambda q: toks[min(len(toks) - 1, int(q * len(toks)))] if toks else 0)
        return {
            "file": self.file, "lines": self.lines, "valid_examples": self.valid,
            "errors": sum(1 for i in self.issues if i.severity == "error"),
            "warnings": sum(1 for i in self.issues if i.severity == "warning"),
            "by_check": dict(sorted(c.items())),
            "approx_tokens": {"total": sum(toks), "p50": pct(0.5), "p95": pct(0.95), "max": toks[-1] if toks else 0},
            "labels": self.labels,
        }


def _validate(n: int, obj, rep: Report, cfg: Config) -> Example | None:
    if not isinstance(obj, dict) or not isinstance(obj.get("messages"), list) or not obj["messages"]:
        rep.add("error", "schema", n, "line must be an object with a non-empty 'messages' list")
        return None
    msgs = obj["messages"]
    ok = True
    for i, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            rep.add("error", "schema", n, f"message {i}: role must be one of {sorted(ROLES)}")
            ok = False
            continue
        if m["role"] == "system" and i != 0:
            rep.add("error", "roles", n, f"message {i}: system message must come first")
            ok = False
        if not _content(m).strip() and not m.get("tool_calls"):
            rep.add("error", "empty", n, f"message {i} ({m['role']}) has empty content")
            ok = False
        if "weight" in m and m["weight"] not in (0, 1):
            rep.add("error", "schema", n, f"message {i}: weight must be 0 or 1")
            ok = False
    roles = [m.get("role") for m in msgs if isinstance(m, dict)]
    if roles and roles[-1] != "assistant":
        rep.add("error", "roles", n, "last message must be from the assistant (nothing to learn otherwise)")
        ok = False
    if "user" not in roles:
        rep.add("error", "roles", n, "no user message")
        ok = False
    for a, b in zip(roles, roles[1:]):
        if a == b and a in ("user", "assistant"):
            rep.add("warning", "roles", n, f"two {a} messages in a row")
            break
    return Example(n, msgs, obj) if ok else None


def _label(ex: Example, path: str) -> str | None:
    if path == "assistant":
        ans = ex.final_answer.strip()
        return ans if approx_tokens(ans) <= 5 else None
    cur = ex.raw
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return str(cur)


def audit(path: str | Path, cfg: Config | None = None, eval_path: str | Path | None = None) -> Report:
    cfg = cfg or Config()
    rep = Report(str(path))
    examples: list[Example] = []
    for n, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        rep.lines += 1
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            rep.add("error", "json", n, f"invalid JSON: {e.msg}")
            rep.drop_lines.add(n)
            continue
        ex = _validate(n, obj, rep, cfg)
        if ex is None:
            rep.drop_lines.add(n)
            continue
        examples.append(ex)
    rep.valid = len(examples)

    for ex in examples:
        total = sum(approx_tokens(_content(m)) for m in ex.messages)
        rep.tokens.append(total)
        if total > cfg.max_tokens:
            rep.add("warning", "length", ex.line, f"~{total} tokens, over the {cfg.max_tokens} limit (will be truncated or rejected)")
        ans = ex.text("assistant")
        if approx_tokens(ans) < cfg.min_assistant_tokens:
            rep.add("warning", "length", ex.line, "assistant answer is too short")
        if BOILERPLATE.search(ans):
            rep.add("warning", "boilerplate", ex.line, "assistant text contains AI boilerplate; the model will learn it")
        for m in ex.messages:
            for kind, masked in find_pii(_content(m)):
                rep.add("warning", "pii", ex.line, f"{kind} in {m['role']} message ({masked})")

    # exact duplicates (whole conversation) and conflicting answers for the same prompt
    seen: dict[str, int] = {}
    by_prompt: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        key = digest(json.dumps([(m.get("role"), normalize(_content(m))) for m in ex.messages]))
        if key in seen:
            rep.add("warning", "duplicate", ex.line, f"exact duplicate of line {seen[key]}")
            rep.drop_lines.add(ex.line)
        else:
            seen[key] = ex.line
        by_prompt[normalize(ex.prompt)].append(ex)
    for exs in by_prompt.values():
        answers = {normalize(e.final_answer) for e in exs}
        if len(answers) > 1:
            rep.add("warning", "conflict", exs[0].line,
                    f"same prompt has {len(answers)} different answers (lines {', '.join(str(e.line) for e in exs[:6])})")

    # near duplicates on the prompt side
    lsh, shs = MinHashLSH(), {}
    for ex in examples:
        if ex.line in rep.drop_lines:
            continue
        sh = shingles(ex.prompt)
        shs[ex.line] = sh
        for c in sorted(lsh.add(ex.line, lsh.signature(sh))):
            sim = jaccard(sh, shs[c])
            if cfg.near_dup_threshold <= sim < 1.0:
                rep.add("info", "near-duplicate", ex.line, f"prompt is {sim:.0%} similar to line {c}")
                break

    if cfg.label_field:
        counts = Counter(l for l in (_label(e, cfg.label_field) for e in examples) if l is not None)
        rep.labels = dict(counts.most_common())
        if len(counts) >= 2:
            top, low = counts.most_common()[0], counts.most_common()[-1]
            share = top[1] / sum(counts.values())
            if top[1] / low[1] > cfg.imbalance_ratio or share > cfg.max_class_share:
                rep.add("warning", "imbalance", None,
                        f"label '{top[0]}' has {top[1]} examples ({share:.0%}), '{low[0]}' only {low[1]}")

    if eval_path:
        _leakage(examples, eval_path, rep, cfg)
    return rep


def _leakage(train: list[Example], eval_path, rep: Report, cfg: Config):
    ev = audit(eval_path, Config(max_tokens=cfg.max_tokens))
    ev_examples = []
    for n, raw in enumerate(Path(eval_path).read_text(encoding="utf-8").splitlines(), start=1):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("messages"), list):
            ev_examples.append(Example(n, obj["messages"], obj))
    exact = {normalize(e.prompt): e.line for e in ev_examples}
    lsh, shs = MinHashLSH(), {}
    for e in ev_examples:
        sh = shingles(e.prompt)
        shs[e.line] = sh
        lsh.add(-e.line, lsh.signature(sh))
    for ex in train:
        p = normalize(ex.prompt)
        if p in exact:
            rep.add("warning", "leakage", ex.line, f"prompt also in eval set (eval line {exact[p]})")
            continue
        sh = shingles(ex.prompt)
        sig = lsh.signature(sh)
        cands = set()
        for b in range(lsh.bands):
            cands.update(lsh.buckets.get((b, tuple(sig[b * lsh.rows:(b + 1) * lsh.rows])), []))
        best = max(((jaccard(sh, shs[-c]), -c) for c in cands if c < 0), default=(0.0, 0))
        if best[0] >= cfg.near_dup_threshold:
            rep.add("warning", "leakage", ex.line, f"prompt {best[0]:.0%} similar to eval line {best[1]}")
    if ev.issues:
        rep.add("info", "eval-file", None, f"eval file has {len(ev.issues)} issues of its own; audit it separately")


def write_clean(src: str | Path, dst: str | Path, rep: Report) -> int:
    """Copy lines that are valid and not exact duplicates. Content is never modified."""
    kept = 0
    with open(dst, "w", encoding="utf-8") as out:
        for n, raw in enumerate(Path(src).read_text(encoding="utf-8").splitlines(), start=1):
            if raw.strip() and n not in rep.drop_lines:
                out.write(raw + "\n")
                kept += 1
    return kept
