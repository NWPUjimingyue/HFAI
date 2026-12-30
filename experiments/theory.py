"""Theory checks of Section 5.2 (Fig. 3), Fig. 4(b) and the planning-rule tests of 5.3.

Usage: python experiments/theory.py [--quick]
Writes results/theory.pkl.
"""
import os, sys, pickle, time, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hfai import theory as TH                       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    f = .1 if a.quick else 1.
    out, t0 = {}, time.time()
    steps = [
        ("fig3a", lambda: TH.fig3a(n_seq=max(2, int(40 * f)), T=60)),
        ("fig3b", lambda: TH.fig3b(n_seq=max(2, int(40 * f)), T=60)),
        ("product", lambda: TH.product_vs_pooled(n=int(2000 * f))),
        ("tc", lambda: TH.total_correlation(n_mc=int(40000 * f))),
        ("exits", lambda: TH.exits(n_plans=max(3, int(60 * f)))),
        ("translations", lambda: TH.translations_lemma2(n_seq=max(1, int(20 * f)), n_mc=40)),
        ("closed_form", lambda: TH.closed_form_vs_mc(n_beliefs=max(5, int(60 * f)), n_mc=4000)),
        ("greedy", lambda: TH.greedy_vs_exhaustive(n=int(1200 * f))),
        ("footprint_values", TH.footprint_values),
        ("violations", lambda: TH.world_violations(n=int(200 * f))),
    ]
    path = os.path.join(ROOT, "results", "theory.pkl")
    for name, fn in steps:
        t = time.time()
        out[name] = fn()
        pickle.dump(out, open(path, "wb"))
        print(f"{name}: {time.time() - t:.0f} s", flush=True)
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
