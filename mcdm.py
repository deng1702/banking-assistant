"""Multi-criteria decision analysis: weighted TOPSIS, scenario weights, Monte-Carlo sensitivity."""
import numpy as np


def topsis(M, w, benefit):
    M = np.asarray(M, float); w = np.asarray(w, float); w = w / w.sum()
    R = M / (np.sqrt((M ** 2).sum(0)) + 1e-12)
    V = R * w
    ideal = np.where(benefit, V.max(0), V.min(0))
    anti = np.where(benefit, V.min(0), V.max(0))
    dp = np.sqrt(((V - ideal) ** 2).sum(1)); dm = np.sqrt(((V - anti) ** 2).sum(1))
    return dm / (dp + dm + 1e-12)


def sensitivity(M, w, benefit, n=5000, conc=60, seed=0):
    """Draw weight vectors from Dirichlet(conc*w); return rank-frequency matrix (alt x rank)."""
    rng = np.random.default_rng(seed)
    w = np.asarray(w, float) / np.sum(w)
    k = len(M)
    freq = np.zeros((k, k))
    for _ in range(n):
        ww = rng.dirichlet(conc * w + 1e-3)
        c = topsis(M, ww, benefit)
        order = np.argsort(-c)
        for r, a in enumerate(order):
            freq[a, r] += 1
    return freq / n
