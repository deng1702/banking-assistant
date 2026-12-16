"""Generate academic-style figures (PNG, 300 dpi) from results/results.json."""
import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from .data import INTENTS

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
                     "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "axes.grid": True, "grid.alpha": .25})
SYS = ["rules", "classical", "neural", "transformer"]
LAB = {"rules": "Rule-based", "classical": "Classical ML\n(TF-IDF+LR)", "classical_nb": "TF-IDF+NB",
       "neural": "Neural seq.\n(BiLSTM+att.)", "transformer": "Transformer\n(RoBERTa+LR)"}
LAB1 = {k: v.replace("\n", " ") for k, v in LAB.items()}
COL = {"rules": "#8c8c8c", "classical": "#4d4d4d", "classical_nb": "#b3b3b3", "neural": "#d9d9d9", "transformer": "#1a1a1a"}
HAT = {"rules": "//", "classical": "..", "classical_nb": "--", "neural": "xx", "transformer": ""}
MK = {"rules": "s", "classical": "o", "classical_nb": "v", "neural": "^", "transformer": "D"}
LS = {"rules": ":", "classical": "-", "classical_nb": "-.", "neural": "--", "transformer": (0, (5, 1, 1, 1))}
OUT = "figures"


def box(ax, x, y, w, h, text, fc="#f2f2f2", fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.04", fc=fc, ec="black", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None)


def arrow(ax, p, q, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=9, lw=0.9, color="black"))


def fig_evolution():
    fig, ax = plt.subplots(figsize=(6.4, 3.0)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.2)
    ax.plot([0.3, 9.7], [2.0, 2.0], color="black", lw=1.2)
    ev = [(0.9, "1966", "ELIZA\n(Weizenbaum)", 1), (2.4, "1990s-2000s", "AIML / ALICE,\nSVM, Naive Bayes", 0),
          (4.0, "1997", "LSTM\n(Hochreiter &\nSchmidhuber)", 1), (5.4, "2014-2015", "Seq2Seq +\nattention", 0),
          (6.9, "2017", "Transformer\n(Vaswani et al.)", 1), (8.3, "2018-2023", "BERT, GPT,\nRLHF, RAG", 0)]
    for x, yr, t, up in ev:
        ax.plot([x], [2.0], "ko", ms=5)
        y0, y1 = (2.0, 2.55) if up else (2.0, 1.45)
        ax.plot([x, x], [y0, y1], color="black", lw=0.7)
        ax.text(x, 2.62 if up else 1.38, f"{yr}\n{t}" if up else f"{yr}\n{t}", ha="center", va="bottom" if up else "top", fontsize=7.5)
    for (a, b, t, fc) in [(0.3, 3.3, "Paradigm 1\nRule-based", "#e6e6e6"), (2.0, 5.0, "Paradigm 2\nClassical ML", "#d0d0d0")]:
        pass
    ax.text(5.0, 4.05, "Rule-based  ->  Classical ML  ->  Neural sequence models  ->  Pre-trained Transformers", ha="center", fontsize=8.5, fontweight="bold")
    plt.savefig(f"{OUT}/fig_2_1_evolution.png"); plt.close()


def fig_taxonomy():
    fig, ax = plt.subplots(figsize=(6.4, 3.5)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    box(ax, 3.2, 5.1, 3.6, 0.75, "NLP algorithms for\nconversational assistants", "#d9d9d9", 8.5, True)
    cols = [(0.1, "Rule-based", "pattern matching\nhand-written rules\n(AIML, regex)"),
            (2.6, "Classical ML", "TF-IDF features\nNaive Bayes, SVM,\nlogistic regression"),
            (5.1, "Neural seq2seq", "embeddings + LSTM\nencoder-decoder,\nattention"),
            (7.6, "Transformer / LLM", "self-attention,\npre-training, RLHF,\nRAG")]
    for x, t, d in cols:
        box(ax, x, 3.35, 2.3, 0.7, t, "#f2f2f2", 8.5, True)
        box(ax, x, 1.7, 2.3, 1.25, d, "white", 7.8)
        arrow(ax, (5.0, 5.1), (x + 1.15, 4.05)); arrow(ax, (x + 1.15, 3.35), (x + 1.15, 2.95))
    ax.text(5, 1.05, "Computation: symbolic  ->  statistical  ->  neural  ->  neural with massive pre-training", ha="center", fontsize=7.8)
    ax.text(5, 0.6, "Knowledge source: human-authored  ->  labelled data  ->  text corpora  ->  web-scale corpora", ha="center", fontsize=7.8)
    ax.text(5, 0.15, "Architecture: modular  ->  modular pipeline  ->  end-to-end  ->  end-to-end", ha="center", fontsize=7.8)
    plt.savefig(f"{OUT}/fig_2_2_taxonomy.png"); plt.close()


def fig_framework():
    fig, ax = plt.subplots(figsize=(6.4, 3.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    box(ax, 0.1, 3.3, 1.9, 1.2, "Data layer\nCLINC150 subset\n(30 intents + OOS)", "#f2f2f2", 7.8)
    box(ax, 2.3, 3.3, 2.9, 1.2, "Systems under test\nRule-based | TF-IDF+LR\nBiLSTM+att. | RoBERTa+LR", "#d9d9d9", 7.4)
    box(ax, 5.6, 3.3, 1.9, 1.2, "Perturbation\nnoise 0-30 %,\nlow-resource", "#f2f2f2", 7.8)
    box(ax, 8.0, 3.3, 1.9, 1.2, "Open-set decision\nconfidence\nthreshold", "#f2f2f2", 7.8)
    for a, b in [(2.0, 2.3), (5.2, 5.6), (7.5, 8.0)]:
        arrow(ax, (a, 3.9), (b, 3.9))
    box(ax, 0.1, 1.5, 2.9, 1.0, "Measurements\nF1, OOS recall, robustness,\nlatency, size, training time", "#f2f2f2", 7.6)
    box(ax, 3.4, 1.5, 3.0, 1.0, "Statistical analysis\nBootstrap CI, McNemar,\nFriedman + Wilcoxon-Holm", "#f2f2f2", 7.6)
    box(ax, 6.8, 1.5, 3.1, 1.0, "Multi-criteria decision\nweighted TOPSIS +\nMonte-Carlo sensitivity", "#f2f2f2", 7.6)
    for x in (1.5, 4.9, 8.35):
        arrow(ax, (x if x != 4.9 else 4.9, 3.3), (x, 2.5))
    arrow(ax, (3.0, 2.0), (3.4, 2.0)); arrow(ax, (6.4, 2.0), (6.8, 2.0))
    box(ax, 1.8, 0.1, 6.4, 0.75, "Selection framework: scenario-specific recommendation", "#d9d9d9", 7.6)
    arrow(ax, (8.35, 1.5), (7.5, 0.85))
    plt.savefig(f"{OUT}/fig_2_3_framework.png"); plt.close()


def _res():
    return json.load(open("results/results.json"))


def fig_main(R):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
    xs = np.arange(len(SYS))
    acc = [np.mean([r["acc"] for r in R["main"][s]]) for s in SYS]
    f1 = [np.mean([r["f1"] for r in R["main"][s]]) for s in SYS]
    ci = [R["stats"]["ci"][s] for s in SYS]
    err = np.array([[a - c[0], c[1] - a] for a, c in zip(acc, ci)]).T
    for i, s in enumerate(SYS):
        axs[0].bar(i, acc[i], color=COL[s], hatch=HAT[s], edgecolor="black", lw=.8, yerr=err[:, [i]], capsize=3)
        axs[0].text(i, acc[i] + .03, f"{acc[i]:.3f}", ha="center", fontsize=7.5)
        axs[1].bar(i, f1[i], color=COL[s], hatch=HAT[s], edgecolor="black", lw=.8)
        axs[1].text(i, f1[i] + .012, f"{f1[i]:.3f}", ha="center", fontsize=7.5)
    for a, t in zip(axs, ["(a) Closed-set accuracy (95 % bootstrap CI)", "(b) Macro-F1"]):
        a.set_xticks(xs); a.set_xticklabels([LAB[s] for s in SYS], fontsize=7); a.set_ylim(0, 1.08); a.set_title(t); a.grid(axis="x", visible=False)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_3_1_main.png"); plt.close()


def fig_curve(R):
    import pandas as pd
    df = pd.DataFrame(R["curve"])
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for s in SYS + ["classical_nb"]:
        g = df[df.system == s].groupby("n").acc.agg(["mean", "std"]).reset_index()
        ax.errorbar(g.n, g["mean"], yerr=g["std"].fillna(0), color="black" if s != "classical_nb" else "gray", ls=LS[s], marker=MK[s], mfc="white" if s in ("rules", "neural") else "black",
                    ms=4.5, lw=1, capsize=2, label=LAB1[s])
    ax.set_xscale("log"); ax.set_xticks([5, 10, 20, 50, 100]); ax.set_xticklabels(["5", "10", "20", "50", "100"])
    ax.set_xlabel("Training examples per intent"); ax.set_ylabel("Closed-set accuracy"); ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right", frameon=False); plt.savefig(f"{OUT}/fig_3_2_curve.png"); plt.close()


def fig_noise(R):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ps = [0.0, 0.1, 0.2, 0.3]
    for s in SYS:
        y = [np.mean([r["noise"][str(p)] for r in R["main"][s]]) for p in ps]
        ax.plot([int(p * 100) for p in ps], y, color="black", ls=LS[s], marker=MK[s], mfc="white" if s in ("rules", "neural") else "black", ms=4.5, lw=1, label=LAB1[s])
    ax.set_xlabel("Character-noise level (% of words perturbed)"); ax.set_ylabel("Closed-set accuracy"); ax.set_xticks([0, 10, 20, 30]); ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower left"); plt.savefig(f"{OUT}/fig_3_3_noise.png"); plt.close()


def fig_openset(R):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for s in SYS:
        r = R["main"][s][0]
        c_in = np.array(r["in_conf"]); ok = np.array(r["correct"]); c_oos = np.array(r["oos_conf"])
        th = np.unique(np.concatenate([[0], c_in, c_oos, [1.01]]))
        if len(th) > 400: th = th[:: len(th) // 400]
        ia = [(ok & (c_in >= t)).mean() for t in th]; orc = [(c_oos < t).mean() for t in th]
        ax.plot(orc, ia, color="black", ls=LS[s], lw=1.1, label=LAB1[s])
        ax.plot([r["oos_recall"]], [r["in_acc_open"]], marker=MK[s], color="black", mfc="white" if s in ("rules", "neural") else "black", ms=6)
    ax.set_xlabel("Out-of-scope recall"); ax.set_ylabel("In-scope accuracy (with rejection)")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.legend(frameon=False, loc="lower left"); plt.savefig(f"{OUT}/fig_3_4_openset.png"); plt.close()


def fig_pareto(R):
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for s in SYS:
        r = R["main"][s][0]; acc = np.mean([x["acc"] for x in R["main"][s]])
        ax.scatter(r["lat_med"], acc, s=40 + 14 * np.sqrt(max(r["size_mb"], .01)), c=COL[s], edgecolor="black", marker=MK[s], zorder=3)
        off = {"rules": (8, -4), "classical": (-8, 10), "neural": (8, -14), "transformer": (-120, -22)}[s]
        ax.annotate(LAB1[s], (r["lat_med"], acc), textcoords="offset points", xytext=off, fontsize=7.5)
    ax.set_xscale("log"); ax.set_xlabel("Median single-query latency, ms (log scale; marker area ~ model size)"); ax.set_ylabel("Closed-set accuracy")
    ax.set_ylim(0.6, 1.02); plt.savefig(f"{OUT}/fig_3_5_pareto.png"); plt.close()


def fig_heat(R):
    P = R["stats"]["per_intent"]
    A = np.array([P[s] for s in SYS]).T
    order = np.argsort(A.mean(1))
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    im = ax.imshow(A[order], aspect="auto", cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(4)); ax.set_xticklabels([LAB[s] for s in SYS], fontsize=7)
    ax.set_yticks(range(len(INTENTS))); ax.set_yticklabels([INTENTS[i] for i in order], fontsize=6.5)
    for i in range(len(order)):
        for j in range(4):
            ax.text(j, i, f"{A[order][i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if A[order][i, j] > .6 else "black")
    ax.grid(False); plt.colorbar(im, ax=ax, fraction=.04, label="Per-intent accuracy"); plt.savefig(f"{OUT}/fig_3_6_heat.png"); plt.close()


def fig_topsis(R):
    sc = R["mcdm"]["scenarios"]; fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.6), sharey=True)
    for ax, (name, d) in zip(axs.ravel(), sc.items()):
        c = d["closeness"]
        for i, s in enumerate(SYS):
            ax.bar(i, c[i], color=COL[s], hatch=HAT[s], edgecolor="black", lw=.8); ax.text(i, c[i] + .02, f"{c[i]:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(range(4)); ax.set_xticklabels(["Rule", "TF-IDF\n+LR", "BiLSTM\n+att.", "RoBERTa\n+LR"], fontsize=7); ax.set_title(name, fontsize=8.5); ax.set_ylim(0, 1.05); ax.grid(axis="x", visible=False)
    for a in axs[:, 0]: a.set_ylabel("TOPSIS closeness")
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_3_7_topsis.png"); plt.close()


def fig_sens(R):
    sc = R["mcdm"]["scenarios"]; fig, axs = plt.subplots(1, 4, figsize=(6.8, 2.6), sharey=True)
    for ax, (name, d) in zip(axs, sc.items()):
        F = np.array(d["rank_freq"]); ax.imshow(F, cmap="Greys", vmin=0, vmax=1, aspect="auto")
        for i in range(4):
            for j in range(4): ax.text(j, i, f"{F[i, j]*100:.0f}", ha="center", va="center", fontsize=6.5, color="white" if F[i, j] > .5 else "black")
        ax.set_xticks(range(4)); ax.set_xticklabels(["1", "2", "3", "4"], fontsize=7); ax.set_title(name.split(" ")[0], fontsize=8.5); ax.set_xlabel("Rank"); ax.grid(False)
    axs[0].set_yticks(range(4)); axs[0].set_yticklabels(["Rule", "TF-IDF+LR", "BiLSTM+att.", "RoBERTa+LR"], fontsize=7)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_3_8_sens.png"); plt.close()


def fig_radar(R):
    M = np.array(R["mcdm"]["matrix"]); names = ["F1", "OOS\nrecall", "Noise\nrobustness", "Low-data\naccuracy", "Speed", "Compactness", "Training\nspeed", "Interpret-\nability"]
    S = np.zeros((4, 8))
    S[:, 0:4] = M[:, 0:4] / M[:, 0:4].max(0)
    for j, col in zip((4, 5, 6), (4, 5, 6)):
        v = np.log10(np.maximum(M[:, col], 1e-3)); S[:, j] = 1 - (v - v.min()) / (v.max() - v.min())
    S[:, 7] = M[:, 7] / 5
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False); ang = np.r_[ang, ang[0]]
    fig = plt.figure(figsize=(5.4, 4.6)); ax = fig.add_subplot(111, polar=True)
    for i, s in enumerate(SYS):
        v = np.r_[S[i], S[i][0]]
        ax.plot(ang, v, color="black", ls=LS[s], marker=MK[s], mfc="white" if s in ("rules", "neural") else "black", ms=4, lw=1.1, label=LAB1[s])
        ax.fill(ang, v, color=COL[s], alpha=0.07)
    ax.set_xticks(ang[:-1]); ax.set_xticklabels(names, fontsize=7.5); ax.set_ylim(0, 1); ax.set_yticks([.25, .5, .75, 1]); ax.set_yticklabels(["", "0.5", "", "1"], fontsize=6.5)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), frameon=False, fontsize=7.5)
    plt.savefig(f"{OUT}/fig_4_1_radar.png"); plt.close()


def _dia(ax, x, y, w, h, text, fc="white", fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", fc=fc, ec="black", lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def fig_decision():
    fig, ax = plt.subplots(figsize=(6.4, 5.0)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.3, 8)
    _dia(ax, 2.7, 7.1, 4.6, 0.7, "Task: intent recognition for a new assistant", "#d9d9d9")
    _dia(ax, 3.1, 5.8, 3.8, 0.8, "Free-form generation or\nknowledge answers required?", "#f2f2f2")
    _dia(ax, 7.4, 5.85, 2.5, 0.7, "Transformer / LLM\n+ retrieval + guardrails", "#d9d9d9")
    _dia(ax, 3.1, 4.5, 3.8, 0.8, "Auditability of every\ndecision mandatory?", "#f2f2f2")
    _dia(ax, 7.4, 4.55, 2.5, 0.7, "Rule-based\n(TF-IDF+LR as 2nd choice)", "#d9d9d9")
    _dia(ax, 3.1, 3.2, 3.8, 0.8, "Labelled examples per intent\navailable?", "#f2f2f2")
    _dia(ax, 0.1, 3.25, 2.5, 0.7, "< 5: rules; 5-10: TF-IDF+LR", "#d9d9d9")
    _dia(ax, 3.1, 1.9, 3.8, 0.8, ">= 100 per intent, GPU training\nand contextual cues needed?", "#f2f2f2")
    _dia(ax, 7.4, 1.95, 2.5, 0.7, "BiLSTM or fine-tuned\nTransformer", "#d9d9d9")
    _dia(ax, 3.1, 0.7, 3.8, 0.7, "TF-IDF + logistic regression", "#bfbfbf")
    _dia(ax, 0.3, -0.2, 9.4, 0.5, "In all cases: tune rejection threshold on validation data, add fallback / human hand-off, monitor live traffic", "white", 7)
    def ar(p, q, t=None):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="black"))
        if t: ax.text((p[0] + q[0]) / 2 + (0.05 if p[0] == q[0] else 0), (p[1] + q[1]) / 2 + (0.0 if p[0] == q[0] else 0.12), t, fontsize=7, ha="left" if p[0] == q[0] else "center")
    ar((5, 7.1), (5, 6.6)); ar((6.9, 6.2), (7.4, 6.2), "yes"); ar((5, 5.8), (5, 5.3), "no")
    ar((6.9, 4.9), (7.4, 4.9), "yes"); ar((5, 4.5), (5, 4.0), "no"); ar((3.1, 3.6), (2.6, 3.6), "few")
    ar((5, 3.2), (5, 2.7), "enough"); ar((6.9, 2.3), (7.4, 2.3), "yes"); ar((5, 1.9), (5, 1.4), "no")
    plt.savefig(f"{OUT}/fig_4_2_decision.png"); plt.close()


def fig_hybrid():
    fig, ax = plt.subplots(figsize=(6.4, 3.4)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.2)
    _dia(ax, 0.1, 2.2, 1.5, 0.9, "User\nutterance", "#d9d9d9", 8)
    _dia(ax, 2.0, 2.2, 1.6, 0.9, "Spelling\nnormalisation", "#f2f2f2", 8)
    _dia(ax, 4.0, 3.6, 2.2, 0.9, "Rules for critical\nintents (high precision)", "#f2f2f2", 7.5)
    _dia(ax, 4.0, 2.2, 2.2, 0.9, "Lightweight classifier\nTF-IDF + LR", "#bfbfbf", 7.5)
    _dia(ax, 3.8, 0.6, 2.6, 0.9, "Transformer / LLM + RAG\n(long-tail questions)", "#f2f2f2", 7.2)
    _dia(ax, 6.7, 2.2, 1.4, 0.9, "Confidence\n>= tau* ?", "white", 8)
    _dia(ax, 8.5, 3.2, 1.4, 0.9, "Response\nlibrary", "#d9d9d9", 8)
    _dia(ax, 8.5, 0.9, 1.4, 0.9, "Fallback /\nhuman hand-off", "#d9d9d9", 8)
    def ar(p, q, t=None):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="black"))
        if t: ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.1, t, fontsize=7, ha="center")
    ar((1.6, 2.65), (2.0, 2.65)); ar((3.6, 2.8), (4.0, 4.0)); ar((3.6, 2.65), (4.0, 2.65)); ar((3.6, 2.5), (4.0, 1.2))
    ar((6.2, 4.05), (8.5, 3.8), "match"); ar((6.2, 2.65), (6.7, 2.65)); ar((6.4, 1.1), (8.5, 1.3))
    ar((8.1, 2.9), (8.5, 3.4)); ar((7.4, 2.2), (8.5, 1.6)); ax.text(8.45, 3.0, "yes", fontsize=7); ax.text(7.7, 1.7, "no", fontsize=7)
    plt.savefig(f"{OUT}/fig_4_3_hybrid.png"); plt.close()


if __name__ == "__main__":
    fig_evolution(); fig_taxonomy(); fig_framework(); fig_decision(); fig_hybrid()
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        R = _res()
        for f in (fig_main, fig_curve, fig_noise, fig_openset, fig_pareto, fig_heat, fig_topsis, fig_sens, fig_radar): f(R)
    print("figures done")
