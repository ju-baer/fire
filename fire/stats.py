import numpy as np
from scipy.stats import spearmanr


def paired_boot(diff, n=10000, seed=0):
    """Bootstrap over independent units (rules). Returns mean, 95% CI, two-sided p."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff, float)
    idx = rng.integers(len(diff), size=(n, len(diff)))
    means = diff[idx].mean(1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return diff.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), max(p, 1 / n)


def holm(pvals):
    order = np.argsort(pvals)
    m = len(pvals)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


def spearman_boot(x, y, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    r = spearmanr(x, y).statistic
    bs = []
    for _ in range(n):
        i = rng.integers(len(x), size=len(x))
        bs.append(spearmanr(x[i], y[i]).statistic)
    return r, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
