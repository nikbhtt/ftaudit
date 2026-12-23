import json
import subprocess
import sys
from pathlib import Path

import pytest

from ftaudit.audit import Config, audit, write_clean
from ftaudit.cli import main
from ftaudit.textutil import MinHashLSH, approx_tokens, find_pii, jaccard, normalize, shingles

EX = Path(__file__).parent.parent / "examples"


def conv(user, answer, system=None, **extra):
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
    return {"messages": msgs, **extra}


def write(tmp_path, rows, name="d.jsonl"):
    p = tmp_path / name
    p.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n")
    return p


LONG = ("Hello team, I placed an order last week from the mobile app and paid by UPI, the order "
        "number is {} and the tracking page has not changed for four days, please tell me when it will arrive")


def checks(rep, severity=None):
    return sorted(i.check for i in rep.issues if severity is None or i.severity == severity)


def test_text_helpers():
    assert normalize("Héllo,  WORLD!!") == "héllo world"
    assert approx_tokens("refund order #123") == 4
    assert approx_tokens("internationalization") == 4  # long words count as several tokens
    a, b = shingles("where is my order 123 please"), shingles("where is my order 456 please")
    assert 0.2 < jaccard(a, b) < 1.0
    with pytest.raises(ValueError):
        MinHashLSH(perms=10, bands=3)


def test_pii_detection_and_masking():
    found = find_pii("card 4111 1111 1111 1111, mail a.b@corp.in, call +91 98765 43210, key AKIAABCDEFGHIJKLMNOP")
    kinds = sorted(k for k, _ in found)
    assert kinds == ["api key", "card", "email", "phone"]
    assert all("4111 1111" not in m and "a.b@corp.in" not in m for _, m in found)
    assert find_pii("order 1234 5678 9012 3456") == []  # fails the Luhn check
    assert find_pii("write to help@example.com") == []


def test_schema_and_role_errors(tmp_path):
    p = write(tmp_path, [
        "not json",
        {"prompt": "old completion format"},
        {"messages": [{"role": "user", "content": "hi"}]},
        {"messages": [{"role": "user", "content": "hi"}, {"role": "system", "content": "x"},
                      {"role": "assistant", "content": "yo"}]},
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": " "}]},
        {"messages": [{"role": "robot", "content": "hi"}, {"role": "assistant", "content": "x"}]},
        {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "weight": 2}]},
        conv("fine question", "fine answer"),
    ])
    rep = audit(p)
    assert rep.lines == 8 and rep.valid == 1
    assert checks(rep, "error") == ["empty", "json", "roles", "roles", "roles", "schema", "schema", "schema"]
    assert rep.drop_lines == {1, 2, 3, 4, 5, 6, 7}


def test_content_parts_and_tool_calls_are_accepted(tmp_path):
    p = write(tmp_path, [{"messages": [
        {"role": "user", "content": [{"type": "text", "text": "weather in Pune?"}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function"}]},
        {"role": "tool", "content": "31C sunny", "tool_call_id": "1"},
        {"role": "assistant", "content": "It is 31C and sunny in Pune."}]}])
    rep = audit(p)
    assert rep.valid == 1 and checks(rep) == []


def test_duplicates_conflicts_and_near_duplicates(tmp_path):
    rows = [conv("Where is my order 1001?", "It ships today."),
            conv("where is my ORDER 1001", "It ships today."),            # exact after normalising
            conv("Where is my order 1001?", "We have no record of it."),  # conflicting answer
            conv(LONG.format(5555), "It is out for delivery."),
            conv(LONG.format(6666), "It arrives tomorrow.")]
    rep = audit(write(tmp_path, rows))
    assert checks(rep) == ["conflict", "duplicate", "near-duplicate"]
    dup = next(i for i in rep.issues if i.check == "duplicate")
    assert dup.line == 2 and "line 1" in dup.message and 2 in rep.drop_lines


def test_length_boilerplate_and_imbalance(tmp_path):
    long = conv("summarise " + "word " * 300, "ok")
    rows = [long, conv("q", "As an AI language model, I cannot do that.")]
    rows += [conv(f"classify {k}", "positive") for k in range(12)] + [conv("classify x", "negative")]
    rep = audit(write(tmp_path, rows), Config(max_tokens=200, label_field="assistant"))
    assert {"length", "boilerplate", "imbalance"} <= set(checks(rep))
    assert rep.labels == {"positive": 12, "negative": 1, "ok": 1}  # every short answer is a label


def test_train_eval_leakage(tmp_path):
    train = write(tmp_path, [conv("How do I reset my password for the store account?", "Use the reset link."),
                             conv("What is the return window for shoes bought online?", "30 days."),
                             conv("Totally different topic about gift cards", "They never expire.")], "train.jsonl")
    ev = write(tmp_path, [conv("how do i reset my password for the store account", "x"),
                          conv("What is the return window for shoes bought online today?", "y")], "eval.jsonl")
    rep = audit(train, eval_path=ev)
    leaks = sorted(i.line for i in rep.issues if i.check == "leakage")
    assert leaks == [1, 2]


def test_write_clean_keeps_content_byte_for_byte(tmp_path):
    good = json.dumps(conv("Hello there", "Hi! How can I help?"), ensure_ascii=False)
    p = write(tmp_path, [good, "{broken", good, json.dumps(conv("Bye", "Goodbye!"))])
    rep = audit(p)
    out = tmp_path / "clean.jsonl"
    assert write_clean(p, out, rep) == 2
    assert out.read_text().splitlines() == [good, json.dumps(conv("Bye", "Goodbye!"))]


def test_example_dataset_and_cli(tmp_path):
    subprocess.run([sys.executable, str(EX / "make_examples.py")], check=True, capture_output=True)
    js = tmp_path / "r.json"
    rc = main([str(EX / "train.jsonl"), "--eval", str(EX / "eval.jsonl"), "--label-field", "metadata.intent",
               "--json", str(js), "--write-clean", str(tmp_path / "c.jsonl")])
    assert rc == 1
    s = json.loads(js.read_text())["summary"]
    assert s["errors"] == 4
    for check in ("duplicate", "conflict", "pii", "boilerplate", "leakage", "imbalance"):
        assert s["by_check"].get(check), check
    clean = tmp_path / "c.jsonl"
    assert main([str(clean), "--json", str(tmp_path / "r2.json")]) == 0  # no errors left
    assert main([str(tmp_path / "missing.jsonl")]) == 2
