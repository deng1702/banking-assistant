"""Evaluation metrics for open-set intent recognition and practical (engineering) measures."""
import time, pickle, io
import numpy as np
from sklearn.metrics import f1_score

OOS = "oos"


def closed_metrics(y_true, y_pred):
    y_pred = ["none" if p is None else p for p in y_pred]
    acc = float(np.mean([a == b for a, b in zip(y_true, y_pred)]))
    f1 = float(f1_score(y_true, y_pred, average="macro", labels=sorted(set(y_true)), zero_division=0))
    return acc, f1


def apply_threshold(preds_conf, thr):
    return [p if (p is not None and c >= thr) else OOS for p, c in preds_conf]


def open_metrics(in_true, in_pc, oos_pc, thr):
    ip = apply_threshold(in_pc, thr)
    op = apply_threshold(oos_pc, thr)
    in_acc = float(np.mean([a == b for a, b in zip(in_true, ip)]))
    oos_rec = float(np.mean([p == OOS for p in op]))
    tp = sum(p == OOS for p in op)
    fp = sum(p == OOS for p in ip)
    prec = tp / (tp + fp) if tp + fp else 0.0
    return {"in_acc_open": in_acc, "oos_recall": oos_rec, "oos_precision": float(prec),
            "balanced": (in_acc + oos_rec) / 2}


def tune_threshold(val_true, val_in_pc, val_oos_pc):
    cands = sorted({c for _, c in val_in_pc} | {c for _, c in val_oos_pc})
    cands = [0.0] + cands
    best, bt = -1, 0.0
    for t in cands[:: max(1, len(cands) // 300)]:
        b = open_metrics(val_true, val_in_pc, val_oos_pc, t)["balanced"]
        if b > best:
            best, bt = b, t
    return bt


def latency_ms(model, texts, n=200, warm=5):
    texts = texts[:n]
    for t in texts[:warm]:
        _call(model, t)
    ts = []
    for t in texts:
        s = time.perf_counter(); _call(model, t); ts.append((time.perf_counter() - s) * 1000)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def _call(model, t):
    try:
        return model.predict_conf([t], use_cache=False)
    except TypeError:
        return model.predict_conf([t])


def bootstrap_ci(correct, B=2000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.asarray(correct, float)
    m = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(B)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
