"""Bayesian model reduction of the mapping structure (Eq. 28) on the learned counts."""
import numpy as np
from scipy.special import gammaln
from hfai.core import PSI_TRUE, PSI_WRONG

ADM = np.r_[[[1, 1, 0]] * 4, [[0, 0, 1]] * 2].astype(float)
A_MIN = 0.01


def lnB(a):
    return gammaln(a).sum(0) - gammaln(a.sum(0))


def dF(n, keep, a0=None):
    """Log evidence of the structure `keep` (boolean links) relative to the permissive prior."""
    a0 = ADM + A_MIN * (1 - ADM) if a0 is None else a0
    ar = np.where(keep, a0, A_MIN)
    return float((lnB(ar + n) - lnB(ar) - lnB(a0 + n) + lnB(a0)).sum())


def prior_of(prior):
    if prior == "expert-learn":
        return 5. * PSI_WRONG + .25 * ADM * (PSI_WRONG == 0) + .01 * (1 - ADM)
    return ADM + .01 * (1 - ADM)


def compare(runs, prior):
    """Evidence of the true over the expert structure after flights 1 and 8 (min, mean over runs),
    and the share of runs in which the true structure leads by more than 3 nats."""
    a_prior = prior_of(prior)
    out = {}
    for f in (0, 7):
        d = []
        for r in runs.values():
            n = np.maximum(r["flights"][f]["alpha"] - a_prior, 0)
            d.append(dF(n, PSI_TRUE > 0) - dF(n, PSI_WRONG > 0))
        d = np.array(d)
        out[f"flight{f + 1}"] = dict(min=round(float(d.min()), 1), mean=round(float(d.mean()), 1), share_gt3=float((d > 3).mean()))
    return out
