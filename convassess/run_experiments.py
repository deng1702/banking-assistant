"""Run the full comparative experiment and write results/*.json (reproducible, seeded)."""
import json, time, io, pickle, os, sys
import numpy as np, pandas as pd
from .data import load_clinc, build_task, add_noise, INTENTS
from .metrics import (closed_metrics, open_metrics, tune_threshold, latency_ms, bootstrap_ci)
from .stats import mcnemar_exact, friedman_with_posthoc
from .mcdm import topsis, sensitivity
from .rules import RuleBasedClassifier
from .classical import TfidfClassifier
from .neural import BiLSTMAttention
from . import transformer as TR

SIZES = [5, 10, 20, 50, 100]
SEEDS = [0, 1, 2]
NOISE = [0.0, 0.1, 0.2, 0.3]
OUT = "results"


def make(sys_name, seed):
    return {"rules": lambda: RuleBasedClassifier(),
            "classical": lambda: TfidfClassifier("lr", seed),
            "classical_nb": lambda: TfidfClassifier("nb", seed),
            "neural": lambda: BiLSTMAttention(seed=seed),
            "transformer": lambda: TR.TransformerProbe(seed=seed)}[sys_name]()


def size_mb(name, m):
    if name == "rules":
        return os.path.getsize("convassess/rules.py") / 1e6
    if name.startswith("classical"):
        return len(pickle.dumps(m.pipe)) / 1e6
    if name == "neural":
        import torch
        b = io.BytesIO(); torch.save(m.net.state_dict(), b); return len(b.getvalue()) / 1e6
    return TR.model_size_mb() + 0.05


def main():
    t0 = time.time()
    raw = load_clinc()
    names = ["rules", "classical", "classical_nb", "neural", "transformer"]
    main_sys = ["rules", "classical", "neural", "transformer"]
    res = {"curve": [], "main": {}, "noise": {}, "stats": {}, "mcdm": {}}
    T = build_task(raw, 100, 0)
    vt = [l for _, l in T["val_in"]]; vx = [t for t, _ in T["val_in"]]
    tt = [l for _, l in T["test_in"]]; tx = [t for t, _ in T["test_in"]]
    sizes_info = {k: len(v) for k, v in T.items() if isinstance(v, list)}
    res["data"] = sizes_info
    trx = [t for t, _ in T["train"]]; trl = [l for _, l in T["train"]]
    noisy = {p: [add_noise(t, p, seed=i) for i, t in enumerate(tx)] for p in NOISE}

    # ---- warm the embedding cache for the transformer ----
    allx = trx + vx + T["val_oos"] + tx + T["test_oos"] + [t for p in NOISE[1:] for t in noisy[p]]
    print("encoding", len(set(allx)), "unique texts with RoBERTa ..."); sys.stdout.flush()
    te = time.time(); TR.encode(allx); TR.save_cache(); enc_time = time.time() - te
    n_unique_train = len(set(trx))
    print("encoding done", round(enc_time), "s")

    preds0 = {}
    for name in names:
        seeds = SEEDS if name in ("neural",) else [0]
        runs = []
        for sd in seeds:
            m = make(name, sd)
            s = time.time(); m.fit(trx, trl); fit_s = time.time() - s
            if name == "transformer":  # add the (uncached) cost of encoding the training utterances
                te2 = time.time(); TR.encode(trx, use_cache=False); fit_s += time.time() - te2
            pc_in = m.predict_conf(tx); pc_val = m.predict_conf(vx); pc_voos = m.predict_conf(T["val_oos"])
            pc_oos = m.predict_conf(T["test_oos"])
            thr = tune_threshold(vt, pc_val, pc_voos)
            yp = [p for p, _ in pc_in]
            acc, f1 = closed_metrics(tt, yp)
            om = open_metrics(tt, pc_in, pc_oos, thr)
            nz = {}
            for p in NOISE:
                pn = m.predict_conf(noisy[p]); nz[p] = closed_metrics(tt, [q for q, _ in pn])[0]
            runs.append({"seed": sd, "acc": acc, "f1": f1, **om, "thr": thr, "fit_s": fit_s, "noise": nz,
                         "correct": [a == b for a, b in zip(tt, yp)], "pred": yp,
                         "oos_conf": [c for _, c in pc_oos], "in_conf": [c for _, c in pc_in],
                         "val_oos_conf": [c for _, c in pc_voos], "val_in_conf": [c for _, c in pc_val],
                         "in_pred_conf_pairs": None})
            if sd == 0:
                lat = latency_ms(m, tx, 150)
                runs[-1]["lat_med"], runs[-1]["lat_p95"] = lat
                runs[-1]["size_mb"] = size_mb(name, m)
                preds0[name] = (m, thr)
                if name == "neural":
                    runs[-1]["n_params"] = m.n_params()
                if name == "rules":
                    runs[-1]["n_rules"] = m.n_rules()
            print(name, sd, round(acc, 4), round(f1, 4), om, flush=True)
        res["main"][name] = runs

    # ---- learning curves ----
    for name in names:
        for n in SIZES:
            for sd in SEEDS:
                if name == "rules" and (n != 100 and sd != 0):
                    pass
                Tn = build_task(raw, n, sd)
                a = [t for t, _ in Tn["train"]]; b = [l for _, l in Tn["train"]]
                if name == "transformer":
                    TR.encode(a)
                m = make(name, sd).fit(a, b)
                acc, f1 = closed_metrics(tt, [p for p, _ in m.predict_conf(tx)])
                res["curve"].append({"system": name, "n": n, "seed": sd, "acc": acc, "f1": f1})
            print("curve", name, n, flush=True)
    TR.save_cache()

    # ---- statistics (seed 0, N=100) ----
    ms = main_sys
    corr = {n: np.array(res["main"][n][0]["correct"]) for n in ms}
    res["stats"]["ci"] = {n: bootstrap_ci(corr[n]) for n in ms}
    pairs = [(a, b) for i, a in enumerate(ms) for b in ms[i + 1:]]
    res["stats"]["mcnemar"] = {f"{a}|{b}": mcnemar_exact(corr[a], corr[b]) for a, b in pairs}
    ytrue = np.array(tt)
    table = np.array([[corr[n][ytrue == l].mean() for n in ms] for l in INTENTS])
    res["stats"]["per_intent"] = {n: table[:, j].tolist() for j, n in enumerate(ms)}
    res["stats"]["friedman"] = friedman_with_posthoc(table, ms)
    # same on noisy-20% accuracy per intent
    res["stats"]["friedman_noise20"] = None

    # ---- MCDM ----
    crit = ["F1 (clean)", "OOS recall", "Acc @20% noise", "Acc @10 ex/intent", "Latency (ms)", "Model size (MB)", "Training time (s)", "Interpretability (1-5)"]
    benefit = np.array([1, 1, 1, 1, 0, 0, 0, 1], bool)
    interp = {"rules": 5, "classical": 4, "neural": 2, "transformer": 1}
    curve = pd.DataFrame(res["curve"])
    M = []
    for n in ms:
        r = res["main"][n]; r0 = r[0]
        f1 = float(np.mean([x["f1"] for x in r])); oos = float(np.mean([x["oos_recall"] for x in r]))
        n20 = float(np.mean([x["noise"][0.2] for x in r]))
        lc = float(curve[(curve.system == n) & (curve.n == 10)].acc.mean())
        M.append([f1, oos, n20, lc, r0["lat_med"], r0["size_mb"], float(np.mean([x["fit_s"] for x in r])), interp[n]])
    M = np.array(M)
    scen = {
     "S1 Accuracy-critical support": [.25, .20, .20, .05, .05, .02, .03, .20][:8],
     "S2 Edge / low-cost device": [.15, .05, .10, .05, .25, .25, .05, .10],
     "S3 Regulated / auditable": [.10, .15, .05, .05, .05, .05, .05, .50],
     "S4 Rapid prototype, little data": [.10, .10, .10, .35, .05, .05, .15, .10],
    }
    res["mcdm"] = {"criteria": crit, "benefit": benefit.tolist(), "systems": ms, "matrix": M.tolist(), "scenarios": {}}
    for sname, w in scen.items():
        w = np.array(w) / np.sum(w)
        c = topsis(M, w, benefit)
        fr = sensitivity(M, w, benefit)
        res["mcdm"]["scenarios"][sname] = {"weights": w.tolist(), "closeness": c.tolist(), "rank_freq": fr.tolist()}
    res["runtime_s"] = time.time() - t0
    # strip bulky arrays except those needed for figures
    json.dump(res, open(f"{OUT}/results.json", "w"))
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
