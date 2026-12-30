"""Occupancy-weighted mapping of the realistic world: the distribution of behaviour
modes among the contacts that occupy a cell, over 60 ground-truth runs."""
import numpy as np
from hfai.core import Params, Truth, NK


def psi_bar(n=60):
    c = np.zeros((NK, 3))
    for seed in range(n):
        tr = Truth(Params(), 60_000 + seed)
        for a in tr.steps:
            for _, r, cc, s, k in a:
                c[k, s - 1] += 1
    return c / c.sum(0, keepdims=True)
