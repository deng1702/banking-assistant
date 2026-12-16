"""Data preparation: CLINC150 subset (banking + credit_cards domains), splits, noise."""
from __future__ import annotations
import json, random
from pathlib import Path

BANKING = ["freeze_account", "routing", "pin_change", "bill_due", "pay_bill", "account_blocked",
           "interest_rate", "min_payment", "bill_balance", "transfer", "order_checks", "balance",
           "spending_history", "transactions", "report_fraud"]
CARDS = ["replacement_card_duration", "expiration_date", "damaged_card", "improve_credit_score",
         "report_lost_card", "card_declined", "credit_limit_change", "apr", "redeem_rewards",
         "credit_limit", "rewards_balance", "application_status", "credit_score", "new_card",
         "international_fees"]
INTENTS = BANKING + CARDS


def load_clinc(path="data/clinc.json"):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_task(raw, n_per_intent=100, seed=0, n_oos_test=400, n_ood_test=400):
    """Return dict with train / val / test splits for the 30-intent open-set task.

    OOS = (a) genuine CLINC out-of-scope queries, (b) in-scope queries of the other 120 intents.
    """
    rng = random.Random(seed)
    by_int = {}
    for t, l in raw["train"]:
        if l in INTENTS:
            by_int.setdefault(l, []).append(t)
    train = []
    for l in INTENTS:
        xs = by_int[l][:]
        rng.shuffle(xs)
        train += [(x, l) for x in xs[:n_per_intent]]
    r2 = random.Random(1234)  # eval splits fixed independent of training size/seed
    val_in = [(t, l) for t, l in raw["val"] if l in INTENTS]
    test_in = [(t, l) for t, l in raw["test"] if l in INTENTS]
    ood_val = [t for t, l in raw["val"] if l not in INTENTS]
    ood_test = [t for t, l in raw["test"] if l not in INTENTS]
    r2.shuffle(ood_val); r2.shuffle(ood_test)
    oos_test = [t for t, _ in raw["oos_test"]]
    r2.shuffle(oos_test)
    return {
        "train": train,
        "val_in": val_in,
        "val_oos": [t for t, _ in raw["oos_val"]] + ood_val[:200],
        "test_in": test_in,
        "test_oos": oos_test[:n_oos_test] + ood_test[:n_ood_test],
        "n_oos_genuine": n_oos_test,
    }


_KEYS = {c: set() for c in "abcdefghijklmnopqrstuvwxyz"}
for row in ("qwertyuiop", "asdfghjkl", "zxcvbnm"):
    for i, c in enumerate(row):
        for j in (i - 1, i + 1):
            if 0 <= j < len(row):
                _KEYS[c].add(row[j])


def add_noise(text, p, seed=0):
    """Character-level noise (swap, delete, duplicate, keyboard-neighbour substitution)."""
    rng = random.Random(seed)
    out = []
    for w in text.split():
        if len(w) > 3 and rng.random() < p:
            i = rng.randrange(1, len(w) - 1)
            op = rng.choice(["swap", "del", "dup", "sub"])
            if op == "swap":
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == "del":
                w = w[:i] + w[i + 1:]
            elif op == "dup":
                w = w[:i] + w[i] + w[i:]
            else:
                c = w[i]
                if c in _KEYS and _KEYS[c]:
                    w = w[:i] + rng.choice(sorted(_KEYS[c])) + w[i + 1:]
        out.append(w)
    return " ".join(out)
