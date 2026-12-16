"""Human-evaluation toolkit: blinded rating sheet generation and inter-rater agreement."""
import csv, random
import numpy as np
from .stats import krippendorff_alpha
from .responses import RESPONSES, FALLBACK

RUBRIC = ["Correctness (1-5)", "Helpfulness (1-5)", "Naturalness (1-5)"]


def make_sheet(queries, system_outputs, path, n=120, seed=7):
    """queries: list of str; system_outputs: {system: [intent|None per query]}. Writes a blinded CSV."""
    rng = random.Random(seed)
    idx = rng.sample(range(len(queries)), min(n, len(queries)))
    codes = {s: f"S{k+1}" for k, s in enumerate(rng.sample(sorted(system_outputs), len(system_outputs)))}
    rows = []
    for i in idx:
        for s, outs in system_outputs.items():
            o = outs[i]
            rows.append({"item": f"{i}-{codes[s]}", "user_query": queries[i],
                         "assistant_reply": RESPONSES.get(o, FALLBACK), **{r: "" for r in RUBRIC}})
    rng.shuffle(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    return codes


def agreement_selftest(n_items=60, n_raters=3, seed=0):
    """Method verification on SYNTHETIC ratings (not research data)."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(1, 6, n_items)
    R = np.array([np.clip(truth + rng.integers(-1, 2, n_items), 1, 5) for _ in range(n_raters)], float)
    R[rng.random(R.shape) < 0.05] = np.nan
    return krippendorff_alpha(R, "ordinal")
