"""Run the simulation experiments of Section 5 and store the raw results.

Usage: python experiments/run.py EXPERIMENT [--procs N]
Each experiment writes results/EXPERIMENT.pkl, a dict {(tag, method): {seed: metrics}}.
Episodes are independent and seeded, so any subset can be rerun.

Experiments (paper section, runs):
  main      Table 4 and Fig. 4(a): all methods and variants, seeds 0-39;
            HFAI, IG-SM, HFAI-R, CEN and the ship alone also seeds 40-199   (5.2-5.5)
  idlim     identification-limited world, 40 runs                           (5.3)
  eta       nuisance weight and relevance weights, 30 runs                  (5.5)
  nuav      fleet sizes 1-5, 30 runs                                        (5.5)
  uplink    uplink loss 0-0.8, 30 runs                                      (5.5)
  downlink  downlink loss 0-0.6 for the uplink message types, 30 runs       (5.5)
  perturb   execution errors, lower detection probability, label noise      (5.5)
  scaling   fine resolution N_f = 4-12 at constant footprint and speeds, 30 runs (5.2)
  maritime  ship motion, sea state, link range and their combination, 40    (5.6)
  learning  eight flights with online learning of the mapping, 30 runs      (5.4)
  ais       AIS-driven world, 40 runs                                       (5.7)
  py30      Python counterparts of the software-in-the-loop flights, 5 runs (5.7)
"""
import os, sys, pickle, time, argparse
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from hfai import runner as R                          # noqa: E402
from hfai.core import PSI_TRUE, PSI_WRONG            # noqa: E402

OUT = os.path.join(ROOT, "results")
BASELINES = ["Ship", "MS", "IG-SM", "HomFI", "DEC", "CEN", "TRK-A", "TRK", "HFAI"]
VARIANTS = ["HFAI-R", "HFAI-T", "HFAI-U", "HFAI-NP", "HFAI-PS"]
SEA = {"moderate": (.8, .04, .9, .9, .005), "rough": (.6, .08, .8, .8, .015)}


def jobs(exp):
    J = []
    if exp == "main":
        for m in BASELINES + VARIANTS:
            J += [("main", m, s, dict(log=True)) for s in range(40)]
        for m in ["HFAI", "IG-SM", "HFAI-R", "CEN", "Ship"]:
            J += [("main", m, s, dict(log=True)) for s in range(40, 200)]
    elif exp == "idlim":
        for m in ["Ship", "HFAI", "HomFI", "HFAI-T"]:
            J += [("idlim", m, s, dict(radar2=.95, ais2=.6)) for s in range(40)]
    elif exp == "eta":
        for eta in (.1, .3, 1.):
            J += [(f"eta={eta}", "HFAI", s, dict(over=dict(eta=eta))) for s in range(30)]
        J += [("rho=1", "HFAI", s, dict(over=dict(rho=False))) for s in range(30)]
    elif exp == "nuav":
        for n in (1, 2, 3, 4, 5):
            for m in ["HFAI", "IG-SM", "HomFI", "MS"]:
                J += [(f"N={n}", m, s, dict(n_uav=n)) for s in range(30)]
        J += [("N=0", "Ship", s, {}) for s in range(30)]
    elif exp == "uplink":
        for p in (0., .2, .4, .6, .8):
            J += [(f"p={p}", "HFAI", s, dict(p_loss=p)) for s in range(30)]
        J += [("p=0", "Ship", s, {}) for s in range(30)]
    elif exp == "downlink":
        for p in (0., .2, .4, .6):
            for m in ["HFAI-PS", "CF", "CF-ACK", "HFAI"]:
                J += [(f"p={p}", m, s, dict(p_down=p)) for s in range(30)]
    elif exp == "perturb":
        conds = {"exec": dict(exec_err=.475), "pd": dict(pd_scale=.85), "label": dict(label_noise=.2)}
        for c, kw in conds.items():
            for m in ["Ship", "MS", "IG-SM", "HomFI", "CEN", "HFAI"]:
                J += [(c, m, s, kw) for s in range(30)]
    elif exp == "scaling":
        for K in (4, 6, 8, 10, 12):
            for m in ["HFAI", "HomFI", "CEN"]:
                J += [(f"K={K}", m, s, dict(K=K, n_epochs=12)) for s in range(30)]
    elif exp == "maritime":
        conds = {"v5": (dict(speed_kn=5), ["Ship", "MS", "IG-SM", "HFAI"]),
                 "v10": (dict(speed_kn=10), ["Ship", "MS", "IG-SM", "HFAI"]),
                 "v15": (dict(speed_kn=15), ["Ship", "MS", "IG-SM", "HFAI"]),
                 "seaM": (dict(sea=SEA["moderate"]), ["Ship", "MS", "IG-SM", "HFAI"]),
                 "seaR": (dict(sea=SEA["rough"]), ["Ship", "MS", "IG-SM", "HFAI"]),
                 "seaRmis": (dict(sea=SEA["rough"], sea_known=False), ["HFAI"]),
                 "d12": (dict(d50=12.), ["Ship", "CEN", "HFAI"]),
                 "d8": (dict(d50=8.), ["Ship", "CEN", "HFAI"]),
                 "d5": (dict(d50=5.), ["Ship", "CEN", "HFAI"]),
                 "all": (dict(speed_kn=10, sea=SEA["moderate"], d50=8.), ["Ship", "MS", "IG-SM", "HomFI", "CEN", "HFAI"])}
        for c, (kw, meths) in conds.items():
            for m in meths:
                J += [(c, m, s, kw) for s in range(40)]
    elif exp in ("ais", "py30"):
        from hfai.worlds import ais_model
        psi, mu = ais_model()
        kw = dict(world="ais", psi_alpha=50. * psi + .01, mu=tuple(mu))
        if exp == "ais":
            for m in ["Ship", "MS", "IG-SM", "HomFI", "DEC", "CEN", "TRK-A", "HFAI", "HFAI-R"]:
                J += [("ais", m, s, dict(kw)) for s in range(40)]
        else:                                    # Python counterparts of the software-in-the-loop flights
            for m in ["Ship", "MS", "IG-SM", "HFAI"]:
                J += [("py30", m, s, dict(kw, n_epochs=30, log=True)) for s in range(5)]
    elif exp == "learning":
        for world, kw in (("model", dict(world="model")), ("real", {}), ("spoof", dict(ais2=.6))):
            for prior in ("true", "expert", "flat", "expert-learn"):
                J += [(f"{world}:{prior}", "HFAI", s, dict(kw, prior=prior)) for s in range(30)]
    return J


ADM = np.r_[[[1, 1, 0]] * 4, [[0, 0, 1]] * 2].astype(float)     # admissible links of the permissive structure


def prior_counts(prior):
    """Dirichlet counts of the mapping: true or expert mapping held fixed, a flat prior,
    or an expert prior with concentration 5 on the expert links and 0.25 on the other
    admissible links."""
    if prior == "true":
        return 50. * PSI_TRUE + .01
    if prior == "expert":
        return 50. * PSI_WRONG + .01
    if prior == "expert-learn":
        return 5. * PSI_WRONG + .25 * ADM * (PSI_WRONG == 0) + .01 * (1 - ADM)
    return ADM + .01 * (1 - ADM)


def job(a):
    tag, m, s, kw = a
    kw = dict(kw)
    t = time.time()
    if "prior" in kw:                                    # eight flights with carried-over counts
        prior = kw.pop("prior")
        alpha, learn = prior_counts(prior), prior in ("flat", "expert-learn")
        flights = []
        for f in range(8):
            r = R.run(m, 1000 * s + f, psi_alpha=alpha, learn=learn, conf_p=.5, **kw)
            alpha = r["alpha"]
            r["psi"] = alpha / alpha.sum(0, keepdims=True)
            flights.append(r)
        res = dict(flights=flights)
    else:
        res = R.run(m, s, **kw)
    res["wall"] = time.time() - t
    return (tag, m), s, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("NPROC", "2")))
    ap.add_argument("--seeds", type=int, default=None, help="limit the number of seeds (quick test)")
    a = ap.parse_args()
    J = jobs(a.exp)
    if a.seeds is not None:
        J = [j for j in J if j[2] < a.seeds]
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, a.exp + ".pkl")
    res = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    J = [j for j in J if j[2] not in res.get((j[0], j[1]), {})]       # resume
    print(f"{a.exp}: {len(J)} episodes to run", flush=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, (key, s, r) in enumerate(pool.imap_unordered(job, J)):
            res.setdefault(key, {})[s] = r
            if (i + 1) % 20 == 0 or i + 1 == len(J):
                pickle.dump(res, open(path + ".tmp", "wb")); os.replace(path + ".tmp", path)
                print(f"  {i + 1}/{len(J)} done, {time.time() - t0:.0f} s", flush=True)
    pickle.dump(res, open(path, "wb"))


if __name__ == "__main__":
    main()
