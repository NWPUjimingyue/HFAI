"""Print every number quoted in Section 5 and Table 4 of the manuscript.

Usage: python analysis/textnums.py [section ...]     sections: table theory planning learning robust maritime field
Reads results/*.pkl (produced by experiments/run.py and experiments/theory.py).
"""
import os, sys, pickle
import numpy as np
from scipy.stats import spearmanr, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis.stats import load, paired, rel, wil, holm, es, ci95, km, km_at, km_time   # noqa: E402

BASE = ["Ship", "MS", "IG-SM", "HomFI", "DEC", "CEN", "TRK-A", "TRK"]
COLS = [("miss", "Miss (%)"), ("FA", "FA (%)"), ("ID", "ID (%)"), ("TTI", "TTI (min)"), ("LL", "LL"),
        ("LLint", "LL_int"), ("bytes", "Link (B)"), ("cpu_ship", "Ship CPU (ms)")]


def p(*a):
    print(*a)


def sub(R, key, n):
    return {k: R[key][k] for k in sorted(R[key])[:n]}


def table(R):
    p("== Table 4 (40 paired runs, mean +- 95% CI; dagger: Holm-adjusted Wilcoxon p<0.05 vs HFAI)")
    M = {m: sub(R, ("main", m), 40) for m in BASE + ["HFAI"]}
    for c, name in COLS:
        pv = []
        for m in BASE:
            if c in ("bytes",) and m == "Ship":
                pv.append(np.nan); continue
            x, y = paired({m: M[m], "HFAI": M["HFAI"]}, m, "HFAI", c)
            pv.append(wil(x, y))
        ok = [i for i, v in enumerate(pv) if not np.isnan(v)]
        adj = np.full(len(pv), np.nan); adj[ok] = holm(np.array(pv)[ok])
        line = []
        for i, m in enumerate(BASE + ["HFAI"]):
            v = np.array([M[m][s][c] for s in M[m]], float)
            mu, h = ci95(v)
            dag = "+" if i < len(BASE) and not np.isnan(adj[i]) and adj[i] < .05 else ""
            line.append(f"{m}={mu:.4g}±{h:.3g}{dag}")
        p(f"  {name:14s}", "  ".join(line))


def theory(T):
    p("== 5.2 translation (model-consistent world)")
    rows, ll = T["fig3a"]
    for k, v in rows.items():
        v = np.array(v); p(f"  fig3a {k}: n={len(v)} max={v.max():.3g} median={np.median(v):.3g}")
    a, b = np.array(ll["omega"]), np.array(ll["w0"])
    p(f"  log-loss true state: tracks {a.mean():.3f}, reset {b.mean():.3f}, Wilcoxon p={wilcoxon(a, b).pvalue:.2g}, n={len(a)}")
    pts, nce = T["fig3b"]
    for k, v in pts.items():
        th, kl_ = v.T; m = th < 1
        bound = th[m] ** 2 / (1 - th[m]) ** 2
        sm = (th > 0) & (th < .05) & (kl_ > 0)
        slope = np.polyfit(np.log10(th[sm]), np.log10(kl_[sm]), 1)[0] if sm.sum() > 5 else np.nan
        p(f"  fig3b {k}: cases(theta<1)={m.sum()} over {nce} cell-epochs, all below bound={bool((kl_[m] <= bound + 1e-15).all())}, "
          f"max ratio={np.max(kl_[m] / bound):.3g}, slope(theta<0.05)={slope:.2f}")
    for o, (lp, lq) in T["product"].items():
        p(f"  product vs pooled overlap {o}: pooled {lp.mean():.4f} product {lq.mean():.4f} rise {100 * (lq.mean() / lp.mean() - 1):.1f}% p={wilcoxon(lq, lp).pvalue:.2g} n={len(lp)}")
    for o, d in T["tc"].items():
        p(f"  TC overlap {o} cells: TC={d['tc']:.3f} MC mean log-ratio={d['mc']:.3f} +- {d['ci']:.3f}")
    for e, (x, b) in T["exits"].items():
        p(f"  exits eps={e}: excess={x:.4f} bound={b:.4f} ratio={100 * x / b:.1f}%")
    for k, (x, b, n) in T["translations"].items():
        p(f"  {k}: excess={x:.5f} bound={b:.5f} ratio={100 * x / b:.1f}% (n={n})")
    v = T["violations"]
    p(f"  realistic world: contacts changing cell within an epoch {100 * v['moved']:.1f}% (merchant, suspicious, air "
      f"{', '.join(f'{100 * x:.1f}' for x in v['by_class'])}%), occupied cells with >1 contact {100 * v['multi']:.1f}%, mixed {100 * v['mixed']:.1f}%")
    cf, mc = T["closed_form"]
    p(f"  closed form vs MC with false alarms: n={len(cf)} mean excess {100 * np.mean(cf / mc - 1):.1f}%, "
      f"Pearson {np.corrcoef(cf, mc)[0, 1]:.3f}, Spearman {spearmanr(cf, mc).correlation:.3f}")
    g, gb = T["greedy"]
    p(f"  greedy/optimum: n={len(g)} mean {100 * g.mean():.1f}% min {100 * g.min():.1f}%; with beta=0.25 mean {100 * gb.mean():.1f}% min {100 * gb.min():.1f}%")
    fv = T["footprint_values"]
    allp = np.concatenate(list(fv.values()))
    for k, v in fv.items():
        p(f"  fig4b {k}: n={len(v)} mean I(s;o)={v[:, 0].mean():.3f} mean nuisance={v[:, 1].mean():.3f} max nuisance={v[:, 1].max():.2f}")
    p(f"  fig4b correlation over {len(allp)} footprints: {np.corrcoef(allp[:, 0], allp[:, 1])[0, 1]:.3f}")


def scaling(S, R):
    p("== 5.2 message size and computation")
    for K in (4, 6, 8, 10, 12):
        d = {m: S[(f"K={K}", m)] for m in ("HFAI", "HomFI", "CEN")}
        p(f"  K={K} |L|={K * K}: " + " ".join(f"{m}: {np.mean([r['bytes'] for r in v.values()]):.0f} B, uav {np.mean([r['cpu_uav'] for r in v.values()]):.1f} ms, ship {np.mean([r['cpu_ship'] for r in v.values()]):.1f} ms;" for m, v in d.items()))
    for m in ("HFAI", "HomFI", "CEN"):
        L = np.array([K * K for K in (4, 6, 8, 10, 12)])
        b = np.array([np.mean([r["bytes"] for r in S[(f"K={K}", m)].values()]) for K in (4, 6, 8, 10, 12)])
        p(f"  log-log slope of link load in |L| for {m}: {np.polyfit(np.log(L), np.log(b), 1)[0]:.2f}")
    h = sub(R, ("main", "HFAI"), 40)
    b = np.mean([r["bytes"] for r in h.values()])
    p(f"  nominal HFAI link load {b:.0f} B per epoch = {8 * b / 60:.0f} bit/s")


def planning(R, I):
    p("== 5.3 planning")
    M = {m: sub(R, ("main", m), 40) for m in BASE + ["HFAI"]}
    sh, hf = M["Ship"], M["HFAI"]
    x, y = paired({"a": hf, "b": sh}, "a", "b", "LLint")
    p(f"  HFAI vs ship alone LL_int {rel(x, y)[0]:.1f}%")
    for c in ("miss", "FA", "ID", "TTI"):
        p(f"  {c}: ship {np.nanmean([r[c] for r in sh.values()]):.1f} HFAI {np.nanmean([r[c] for r in hf.values()]):.1f}")
    curves = {}
    for m in ("HFAI", "CEN", "IG-SM", "HomFI", "MS", "Ship", "DEC"):
        rec = [k for r in M[m].values() for k in r["km"]]
        curves[m] = km(rec)
        p(f"  KM {m}: 50% at {km_time(curves[m], .5)} min, 80% at {km_time(curves[m], .8)} min, at 30 min {100 * km_at(curves[m], 30):.0f}%")
    pv, rows = [], []
    for m in BASE:
        for c in ("LL", "LLint"):
            a, b = paired({"a": hf, "b": M[m]}, "a", "b", c)
            rows.append((m, c, rel(a, b)[0], es(a, b))); pv.append(wil(a, b))
    adj = holm(pv)
    for (m, c, r, e), q in zip(rows, adj):
        p(f"  HFAI vs {m} {c}: {r:+.1f}% (Holm p={q:.2g}, ES={e:.2f})")
    for m in BASE:
        a, b = paired({"a": M[m], "b": hf}, "a", "b", "ID")
        p(f"  ID {m}: {np.nanmean(a):.1f} vs HFAI {np.nanmean(b):.1f} p={wil(a, b):.2g}")
    H200 = R[("main", "HFAI")]
    for m in ("IG-SM", "CEN", "HFAI-R"):
        for c in ("LLint", "LL", "miss"):
            a, b = paired({"a": R[("main", m)], "b": H200}, "a", "b", c)
            r, iv = rel(a, b, q=(5, 95))
            p(f"  200 runs {m} vs HFAI {c}: {r:+.1f}% 90% [{iv[0]:.1f},{iv[1]:.1f}] p={wil(a, b):.2g} n={len(a)}")
    cpu = {m: np.mean([r["cpu_ship"] for r in M[m].values()]) for m in M}
    cpuu = {m: np.mean([r["cpu_uav"] for r in M[m].values()]) for m in M}
    p(f"  ship CPU CEN/HFAI = {cpu['CEN'] / cpu['HFAI']:.0f}; UAV CPU DEC/HFAI = {cpuu['DEC'] / cpuu['HFAI']:.0f}")
    a, b = paired({"a": M["DEC"], "b": hf}, "a", "b", "LLint"); p(f"  DEC vs HFAI LL_int {rel(a, b)[0]:+.1f}% p={wil(a, b):.2g}")
    for m in ("HFAI", "IG-SM", "CEN", "DEC", "MS", "HomFI"):
        nr = [r["near"] for r in M[m].values()]
        p(f"  near {m}: within 500 m {100 * np.mean([x['near'] for x in nr]):.0f}%, of which identified {100 * np.mean([x['near_id_given_near'] for x in nr]):.0f}%, steps >4.5 km {100 * np.mean([x['far'] for x in nr]):.0f}%")
    p("  identification-limited (40 runs):")
    S_, H_ = I[("idlim", "Ship")], I[("idlim", "HFAI")]
    a, b = paired({"a": H_, "b": S_}, "a", "b", "LLint"); p(f"    HFAI vs ship {rel(a, b)[0]:.1f}%")
    for m in ("HomFI", "HFAI-T"):
        a, b = paired({"a": I[("idlim", m)], "b": H_}, "a", "b", "LLint"); p(f"    {m} vs HFAI {rel(a, b)[0]:+.1f}% p={wil(a, b):.2g}")
    return curves


def learning(L):
    p("== 5.4 learning (30 runs per configuration)")
    from hfai.core import PSI_TRUE, PSI_WRONG
    from analysis.psibar import psi_bar
    pb = psi_bar()
    ADM = np.r_[[[1, 1, 0]] * 4, [[0, 0, 1]] * 2].astype(float)

    def tv(a, b):
        return float(0.5 * np.abs(a - b).sum(0).mean())
    for world in ("model", "real", "spoof"):
        tgt = PSI_TRUE if world == "model" else pb
        for prior in ("expert-learn", "flat"):
            runs = L[(f"{world}:{prior}", "HFAI")]
            d = np.array([[tv(f["psi"], tgt) for f in r["flights"]] for r in runs.values()])
            p0 = np.array([[5 * PSI_WRONG + .25 * ADM * (PSI_WRONG == 0) + .01 * (1 - ADM)]]) if prior == "expert-learn" else None
            start = tv((p0[0, 0] / p0[0, 0].sum(0)) if p0 is not None else ADM / ADM.sum(0), tgt)
            p(f"  {world} {prior}: TV start {start:.3f}, after flights 1,4,8: {d[:, 0].mean():.3f} {d[:, 3].mean():.3f} {d[:, 7].mean():.3f}")
        for a_, b_ in (("expert", "true"), ("expert-learn", "expert"), ("flat", "expert")):
            A, B = L[(f"{world}:{a_}", "HFAI")], L[(f"{world}:{b_}", "HFAI")]
            s = sorted(set(A) & set(B))
            x = np.array([np.nanmean([f["catll"] for f in A[i]["flights"]]) for i in s])
            y = np.array([np.nanmean([f["catll"] for f in B[i]["flights"]]) for i in s])
            xl = np.array([np.mean([f["LLint"] for f in A[i]["flights"]]) for i in s])
            yl = np.array([np.mean([f["LLint"] for f in B[i]["flights"]]) for i in s])
            p(f"  {world} category log-loss {a_} vs {b_}: {rel(x, y)[0]:+.1f}% p={wil(x, y):.2g}; LL_int {rel(xl, yl)[0]:+.1f}%")
        bl = [f["bytes"] for r in L[(f"{world}:expert-learn", "HFAI")].values() for f in r["flights"]]
        b0 = [f["bytes"] for r in L[(f"{world}:expert", "HFAI")].values() for f in r["flights"]]
        p(f"  {world} learning statistic adds {np.mean(bl) - np.mean(b0):.0f} B per epoch on average")
    # Bayesian model reduction on the data counts of every run
    from analysis.bmr import compare
    for world in ("model", "real"):
        for prior in ("expert-learn", "flat"):
            res = compare(L[(f"{world}:{prior}", "HFAI")], prior)
            p(f"  BMR {world} {prior}: {res}")


def robust(N, U, Dn, R, E, Pt):
    p("== 5.5 scaling, loss, variants")
    sh = N[("N=0", "Ship")]
    for m in ("HFAI", "IG-SM", "HomFI", "MS"):
        red = []
        for n in (1, 2, 3, 4, 5):
            a, b = paired({"a": N[(f"N={n}", m)], "b": sh}, "a", "b", "LLint"); red.append(-rel(a, b)[0])
        p(f"  fleet {m}: reduction of LL_int vs ship alone for N=1..5: " + ", ".join(f"{x:.1f}%" for x in red))
    shu = U[("p=0", "Ship")]
    for pl in (0., .2, .4, .6, .8):
        a, b = paired({"a": U[(f"p={pl}", "HFAI")], "b": shu}, "a", "b", "LLint"); p(f"  uplink loss {pl}: reduction {-rel(a, b)[0]:.1f}%")
    for pl in (0., .2, .4, .6):
        H_ = Dn[(f"p={pl}", "HFAI")]
        for m in ("HFAI-PS", "CF", "CF-ACK"):
            for c in ("LL", "LLint"):
                a, b = paired({"a": Dn[(f"p={pl}", m)], "b": H_}, "a", "b", c)
                p(f"  downlink {pl} {m} vs HFAI {c}: {rel(a, b)[0]:+.1f}% p={wil(a, b):.2g}")
    hf = sub(R, ("main", "HFAI"), 40)
    pv, rows = [], []
    for m in ("HFAI-R", "HFAI-T", "HFAI-U", "HFAI-NP", "HFAI-PS"):
        for c in ("LLint", "miss"):
            a, b = paired({"a": sub(R, ("main", m), 40), "b": hf}, "a", "b", c)
            rows.append((m, c, rel(a, b)[0])); pv.append(wil(a, b))
    for (m, c, r), q in zip(rows, holm(pv)):
        p(f"  variant {m} {c}: {r:+.1f}% Holm p={q:.2g}")
    h30 = sub(R, ("main", "HFAI"), 30)
    for k in [("eta=0.1", "HFAI"), ("eta=0.3", "HFAI"), ("eta=1.0", "HFAI"), ("rho=1", "HFAI")]:
        a, b = paired({"a": E[k], "b": h30}, "a", "b", "LLint"); p(f"  {k[0]} LL_int {rel(a, b)[0]:+.1f}% p={wil(a, b):.2g}")
    base = {m: sub(R, ("main", m), 30) for m in ("Ship", "MS", "IG-SM", "HomFI", "CEN", "HFAI")}
    for c in ("exec", "pd", "label"):
        line = []
        for m in ("MS", "IG-SM", "HomFI", "CEN", "HFAI"):
            a, b = paired({"a": Pt[(c, m)], "b": base[m]}, "a", "b", "LLint")
            ra, _ = rel(*paired({"a": Pt[(c, m)], "b": Pt[(c, "Ship")]}, "a", "b", "LLint"))
            r0, _ = rel(*paired({"a": base[m], "b": base["Ship"]}, "a", "b", "LLint"))
            line.append(f"{m}: change {rel(a, b)[0]:+.1f}% (p={wil(a, b):.2g}), reduction vs ship {-r0:.1f}%->{-ra:.1f}%")
        p(f"  perturbation {c}: " + "; ".join(line))


def maritime(Mr):
    p("== 5.6 maritime (40 runs)")
    meths = ["Ship", "MS", "IG-SM", "HomFI", "CEN", "HFAI"]
    for c in ("nominal", "v5", "v10", "v15", "seaM", "seaR", "seaRmis", "d12", "d8", "d5", "all"):
        if (c, "HFAI") not in Mr:
            continue
        H_ = Mr[(c, "HFAI")]
        line = [f"HFAI miss {np.mean([r['miss'] for r in H_.values()]):.1f}% FA {np.mean([r['FA'] for r in H_.values()]):.1f}% up-loss {np.mean([r['up'] for r in H_.values()]):.0f}%"]
        if (c, "Ship") not in Mr:                          # sensor models for calm sea in rough sea: HFAI only
            a, b = paired({"a": H_, "b": Mr[("seaR", "HFAI")]}, "a", "b", "LL")
            p(f"  {c}: " + line[0] + f"; LL vs models of the rough sea {rel(a, b)[0]:+.1f}% p={wil(a, b):.2g}")
            continue
        a, b = paired({"a": H_, "b": Mr[(c, "Ship")]}, "a", "b", "LLint"); line.append(f"red vs ship {-rel(a, b)[0]:.1f}% (ship miss {np.mean([r['miss'] for r in Mr[(c, 'Ship')].values()]):.1f}%)")
        pv, rr = [], []
        for m in meths[1:-1]:
            if (c, m) not in Mr:
                continue
            for k in ("LLint", "miss"):
                a, b = paired({"a": Mr[(c, m)], "b": H_}, "a", "b", k); rr.append(f"{m} {k} {rel(a, b)[0]:+.1f}%"); pv.append(wil(a, b))
        adj = holm(pv)
        line += [f"{x} (p={q:.2g})" for x, q in zip(rr, adj)]
        if (c, "CEN") in Mr:
            a, b = paired({"a": Mr[(c, "CEN")], "b": Mr[(c, "Ship")]}, "a", "b", "LLint"); line.append(f"CEN red vs ship {-rel(a, b)[0]:.1f}%")
        p(f"  {c}: " + "; ".join(line))


def field(A, Y=None, sitl=None):
    p("== 5.7 AIS-driven world (40 runs)")
    H_ = A[("ais", "HFAI")]
    a, b = paired({"a": H_, "b": A[("ais", "Ship")]}, "a", "b", "LLint")
    p(f"  HFAI vs ship LL_int {rel(a, b)[0]:.1f}%, miss ship {np.mean([r['miss'] for r in A[('ais', 'Ship')].values()]):.1f}% -> HFAI {np.mean([r['miss'] for r in H_.values()]):.1f}%")
    pv, rr = [], []
    for m in ("MS", "IG-SM", "HomFI", "DEC", "CEN", "TRK-A"):
        for k in ("LLint", "miss"):
            a, b = paired({"a": A[("ais", m)], "b": H_}, "a", "b", k); rr.append(f"{m} {k} {rel(a, b)[0]:+.1f}%"); pv.append(wil(a, b))
    for x, q in zip(rr, holm(pv)):
        p(f"  {x} Holm p={q:.2g}")
    a, b = paired({"a": A[("ais", "HFAI-R")], "b": H_}, "a", "b", "LLint"); p(f"  HFAI-R LL_int {rel(a, b)[0]:+.1f}% p={wil(a, b):.2g}")
    for m in ("Ship", "MS", "IG-SM", "HomFI", "DEC", "CEN", "TRK-A", "HFAI", "HFAI-R"):
        v = np.array([r["LLint"] for r in A[("ais", m)].values()])
        p(f"  fig5a {m}: p5 {np.percentile(v, 5):.3f} median {np.median(v):.3f} p95 {np.percentile(v, 95):.3f} mean {v.mean():.3f}")


def main():
    secs = sys.argv[1:] or ["table", "theory", "planning", "learning", "robust", "maritime", "field"]
    R = load("main")
    if "table" in secs:
        table(R)
    if "theory" in secs:
        theory(load("theory")); scaling(load("scaling"), R)
    if "planning" in secs:
        planning(R, load("idlim"))
    if "learning" in secs:
        learning(load("learning"))
    if "robust" in secs:
        robust(load("nuav"), load("uplink"), load("downlink"), R, load("eta"), load("perturb"))
    if "maritime" in secs:
        maritime(load("maritime"))
    if "field" in secs:
        field(load("ais"))


if __name__ == "__main__":
    main()
