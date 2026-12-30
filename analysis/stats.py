"""Statistics of the paper: paired relative changes with bootstrap intervals, Wilcoxon
signed-rank tests with Holm adjustment, effect sizes, equivalence and Kaplan-Meier."""
import os, pickle
import numpy as np
from scipy.stats import wilcoxon, t as tdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    return pickle.load(open(os.path.join(ROOT, "results", name + ".pkl"), "rb"))


def vec(R, key, metric, seeds=None):
    d = R[key]
    s = sorted(d) if seeds is None else seeds
    return np.array([d[i][metric] for i in s], float), s


def paired(R, a, b, metric, n=None):
    """Values of methods a and b on their common seeds (first n)."""
    s = sorted(set(R[a]) & set(R[b]))
    if n is not None:
        s = s[:n]
    return np.array([R[a][i][metric] for i in s], float), np.array([R[b][i][metric] for i in s], float)


def rel(x, y, B=4000, q=(2.5, 97.5), seed=0):
    """Relative change of mean(x) against mean(y) in %, with a paired bootstrap interval."""
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(x), size=(B, len(x)))
    r = 100 * (x[idx].mean(1) / y[idx].mean(1) - 1)
    return 100 * (x.mean() / y.mean() - 1), np.percentile(r, q)


def wil(x, y):
    m = ~(np.isnan(x) | np.isnan(y))
    d = x[m] - y[m]
    if np.all(d == 0):
        return 1.0
    return float(wilcoxon(x[m], y[m]).pvalue)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.
    for i, j in enumerate(o):
        run = max(run, min(1., (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def es(x, y):
    d = x - y
    d = d[~np.isnan(d)]
    return float(d.mean() / d.std(ddof=1))


def ci95(x):
    x = x[~np.isnan(x)]
    return float(x.mean()), float(tdist.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def km(records):
    """Kaplan-Meier estimate of the share identified, records = [(time, event)]."""
    r = np.array(records, float)
    times = np.unique(r[r[:, 1] == 1, 0])
    surv, out = 1.0, [(0., 0.)]
    for t in times:
        at_risk = (r[:, 0] >= t).sum()
        d = ((r[:, 0] == t) & (r[:, 1] == 1)).sum()
        surv *= 1 - d / at_risk
        out.append((t, 1 - surv))
    return np.array(out)


def km_at(curve, t):
    i = np.searchsorted(curve[:, 0], t, side="right") - 1
    return float(curve[max(i, 0), 1])


def km_time(curve, level):
    """First time at which the share identified reaches `level`."""
    i = np.nonzero(curve[:, 1] >= level)[0]
    return float(curve[i[0], 0]) if len(i) else np.nan
