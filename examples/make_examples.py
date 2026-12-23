"""Writes a synthetic support-bot fine-tuning set with realistic defects, plus an eval split.

Every person, address and number here is made up.
"""
import json
import random
from pathlib import Path

here = Path(__file__).parent
rng = random.Random(3)
SYSTEM = {"role": "system", "content": "You are the support assistant for an online store. Be brief and polite."}
TOPICS = {
    "refund": ("I want a refund for order {o}, the {i} arrived damaged.",
               "Sorry about the damaged {i}. I have started a refund for order {o}; it reaches your account in 5-7 working days."),
    "shipping": ("Where is my order {o}? It was supposed to arrive {d}.",
                 "Order {o} is with the courier and should arrive within two days. You will get an SMS with the tracking link."),
    "password": ("I can't log in to account {u}, the reset email never comes ({d}).",
                 "Please check your spam folder. If it is not there, use 'Resend link' on the login page; links expire after 30 minutes."),
    "invoice": ("Can I get a GST invoice for order {o}?",
                "Yes. Open order {o} under My Orders and choose 'Download invoice'. The GSTIN can be added before downloading."),
}
WEIGHTS = {"refund": 60, "shipping": 25, "password": 12, "invoice": 3}
ITEMS = ["kettle", "headphones", "lamp", "mixer", "backpack", "monitor stand"]
DAYS = ["yesterday", "on Monday", "last week", "on the 12th"]


def convo(topic, o, i, d, answer=None):
    q, a = TOPICS[topic]
    u = "shopper" + o.strip("#")[-3:]
    return {"messages": [SYSTEM, {"role": "user", "content": q.format(o=o, i=i, d=d, u=u)},
                         {"role": "assistant", "content": answer or a.format(o=o, i=i)}],
            "metadata": {"intent": topic}}


train, evals = [], []
n = 0
for topic, w in WEIGHTS.items():
    for _ in range(w):
        n += 1
        train.append(convo(topic, f"#{40000 + n * 7}", rng.choice(ITEMS), rng.choice(DAYS)))
for _ in range(10):
    n += 1
    t = rng.choice(list(TOPICS))
    evals.append(convo(t, f"#{90000 + n}", rng.choice(ITEMS), rng.choice(DAYS)))

lines = [json.dumps(x) for x in train]
# defects a real export tends to have
lines.insert(5, lines[4])                                                   # exact duplicate
lines.insert(9, json.dumps({"messages": [SYSTEM, {"role": "user", "content": "Is COD available?"}]}))   # no answer
lines.insert(12, '{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello!"}')  # broken JSON
lines.insert(15, json.dumps({"messages": [{"role": "user", "content": "Track order #40007 please"},
                                          {"role": "assistant", "content": "As an AI language model, I cannot track parcels."}],
                             "metadata": {"intent": "shipping"}}))
lines.insert(18, json.dumps({"messages": [SYSTEM, {"role": "user", "content": "Refund to my card 4111 1111 1111 1111 please, mail me at riya.k@mailbox.test"},
                                          {"role": "assistant", "content": "Done, the refund is on its way to the card ending 1111."}], "metadata": {"intent": "refund"}}))
lines.insert(19, json.dumps({"messages": [SYSTEM, {"role": "user", "content": "Cancel order #40070"},
                                          {"role": "assistant", "content": "   "}]}))
lines.insert(22, json.dumps({"messages": [{"role": "user", "content": "Can I get a GST invoice for order #40266?"},
                                          {"role": "system", "content": "be formal"},
                                          {"role": "assistant", "content": "Yes."}]}))
lines.append(json.dumps(convo("refund", "#40014", "lamp", "", "Refunds are not possible for damaged items.")))  # conflicting answer
leak = json.loads(json.dumps(evals[0]))
lines.append(json.dumps(leak))                                              # eval example copied into train
(here / "train.jsonl").write_text("\n".join(lines) + "\n")
(here / "eval.jsonl").write_text("\n".join(json.dumps(x) for x in evals) + "\n")
print(f"train.jsonl: {len(lines)} lines, eval.jsonl: {len(evals)} lines")
