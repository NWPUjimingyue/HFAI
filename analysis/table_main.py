"""LaTeX rows of Table 4: mean +- 95% CI over 40 paired runs; dagger: Holm-adjusted
Wilcoxon p<0.05 against HFAI; bold: best realisable value (references TRK-A, TRK excluded)."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.stats import load, paired, wil, holm, ci95   # noqa: E402

ROWS = ["Ship", "MS", "IG-SM", "HomFI", "DEC", "CEN", "TRK-A", "TRK", "HFAI"]
NAME = {"Ship": "Ship only", "TRK-A": r"TRK-A$^{\ddagger}$", "TRK": r"TRK$^{\ddagger}$"}
COLS = [("miss", 1, min), ("FA", 1, min), ("ID", 1, max), ("TTI", 1, min), ("LL", 3, min), ("LLint", 2, min),
        ("bytes", 0, min), ("cpu_ship", 1, min)]


def main():
    R = load("main")
    M = {m: {s: R[("main", m)][s] for s in sorted(R[("main", m)])[:40]} for m in ROWS}
    cells = {m: [] for m in ROWS}
    for c, dig, best in COLS:
        pv = []
        for m in ROWS[:-1]:
            if c == "bytes" and m == "Ship":
                pv.append(np.nan); continue
            pv.append(wil(*paired({"a": M[m], "b": M["HFAI"]}, "a", "b", c)))
        pv = np.array(pv); ok = ~np.isnan(pv)
        adj = np.full(len(pv), np.nan); adj[ok] = holm(pv[ok])
        mu = {m: ci95(np.array([M[m][s][c] for s in M[m]], float)) for m in ROWS}
        real = [m for m in ROWS if m not in ("TRK-A", "TRK") and not (c == "bytes" and m == "Ship")]
        bv = round(mu[best(real, key=lambda m: round(mu[m][0], dig))][0], dig)
        bold = {m for m in real if round(mu[m][0], dig) == bv}          # ties at the printed precision
        for i, m in enumerate(ROWS):
            if c == "bytes" and m == "Ship":
                cells[m].append("--"); continue
            v, h = mu[m]
            if c == "bytes":
                s = f"{v / 1e3:.1f}\\,k" if v >= 1e4 else f"{v:.0f}"
            elif c == "cpu_ship":
                s = f"{v:.1f}"
            else:
                s = f"{v:.{dig}f}{{\\scriptsize$\\pm${h:.{dig if dig > 1 else 1}f}}}"
            if m in bold:
                s = f"\\textbf{{{s}}}"
            if i < len(ROWS) - 1 and not np.isnan(adj[i]) and adj[i] < .05:
                s += "$^{\\dagger}$"
            cells[m].append(s)
    for m in ROWS:
        if m == "HFAI":
            print("\\midrule")
        print(NAME.get(m, m) + " & " + " & ".join(cells[m]) + "\\\\")


if __name__ == "__main__":
    main()
