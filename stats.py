"""Statistical procedures: McNemar, Friedman, Wilcoxon + Holm, Kendall's W, Krippendorff's alpha."""
import itertools
import numpy as np
from scipy import stats


def mcnemar_exact(c1, c2):
    c1, c2 = np.asarray(c1, bool), np.asarray(c2, bool)
    b = int(np.sum(c1 & ~c2)); c = int(np.sum(~c1 & c2))
    n = b + c
    p = 1.0 if n == 0 else float(stats.binomtest(min(b, c), n, 0.5).pvalue)
    return {"b": b, "c": c, "p": p}


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def friedman_with_posthoc(table, names):
    """table: (n_blocks, k_systems). Returns Friedman result, Kendall's W and Holm-adjusted Wilcoxon."""
    n, k = table.shape
    chi2, p = stats.friedmanchisquare(*[table[:, j] for j in range(k)])
    W = chi2 / (n * (k - 1))
    ranks = stats.rankdata(-table, axis=1).mean(0)
    pairs = list(itertools.combinations(range(k), 2))
    raw, eff = [], []
    for i, j in pairs:
        d = table[:, i] - table[:, j]
        if np.allclose(d, 0):
            raw.append(1.0); eff.append(0.0)
        else:
            res = stats.wilcoxon(table[:, i], table[:, j])
            raw.append(float(res.pvalue))
            eff.append(float(np.mean(d > 0) - np.mean(d < 0)))  # rank-biserial-like (sign) effect
    adj = holm(np.array(raw))
    post = [{"a": names[i], "b": names[j], "p_raw": r, "p_holm": float(a), "effect": e}
            for (i, j), r, a, e in zip(pairs, raw, adj, eff)]
    return {"chi2": float(chi2), "p": float(p), "n": n, "k": k, "W": float(W),
            "mean_ranks": dict(zip(names, map(float, ranks))), "posthoc": post}


def krippendorff_alpha(data, level="ordinal"):
    """data: (raters, items) array with np.nan for missing. Hayes & Krippendorff (2007)."""
    D = np.asarray(data, float)
    vals = np.unique(D[~np.isnan(D)])
    idx = {v: i for i, v in enumerate(vals)}
    nv = len(vals)
    o = np.zeros((nv, nv))
    for u in range(D.shape[1]):
        col = D[:, u]; col = col[~np.isnan(col)]
        m = len(col)
        if m < 2:
            continue
        for a in range(m):
            for b in range(m):
                if a != b:
                    o[idx[col[a]], idx[col[b]]] += 1.0 / (m - 1)
    nc = o.sum(1); n = nc.sum()
    def delta(i, j):
        if level == "nominal":
            return 0.0 if i == j else 1.0
        if level == "interval":
            return (vals[i] - vals[j]) ** 2
        lo, hi = min(i, j), max(i, j)
        s = nc[lo:hi + 1].sum() - (nc[lo] + nc[hi]) / 2
        return s ** 2
    Do = sum(o[i, j] * delta(i, j) for i in range(nv) for j in range(nv)) / n
    De = sum(nc[i] * nc[j] * delta(i, j) for i in range(nv) for j in range(nv)) / (n * (n - 1))
    return 1.0 - Do / De if De > 0 else 1.0
