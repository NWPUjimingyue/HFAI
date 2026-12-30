"""Numbers of the software-in-the-loop flights (Section 5.7) and the tracks of Fig. 5(b).

Usage: python analysis/sitl.py [seed_for_fig5b]
Reads results/sitl/METHOD_sSEED/{ship,uav0,uav1,uav2}.pkl (copied there by sitl/batch.sh) and results/py30.pkl; writes
results/sitl_summary.pkl and results/sitl_tracks.json.
"""
import glob, json, os, pickle, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
LOG = os.path.join(ROOT, "results", "sitl")
E0 = 10                                   # metrics over epochs 11-30, as in the Python runs


def flights(m):
    out = []
    for d in sorted(glob.glob(f"{LOG}/{m}_s*")):
        if not os.path.exists(f"{d}/ship.pkl"):
            continue
        sh = pickle.load(open(f"{d}/ship.pkl", "rb"))
        uv = [pickle.load(open(f"{d}/uav{u}.pkl", "rb")) for u in range(3)]
        out.append((int(d.split("_s")[-1]), sh, uv))
    return out


def main():
    py = pickle.load(open(os.path.join(ROOT, "results", "py30.pkl"), "rb"))
    summ, lat, inc = {}, [], {}
    for m in ("HFAI", "IG-SM", "MS"):
        rows = []
        for s, sh, uv in flights(m):
            err = []
            for x in uv:
                L = x["log"]; t = L["t"]
                for k in range(1, int(t.max() // 10) + 1):
                    i = np.argmin(np.abs(t - k * 10))
                    err.append(np.hypot(L["x"][i] - L["wpx"][max(i - 1, 0)], L["y"][i] - L["wpy"][max(i - 1, 0)]))
                if m == "HFAI":
                    for v in x["lat"].values():
                        lat += list(v)
            n_ep = len(sh["hist"]["kl"])
            rows.append(dict(seed=s, LLint=float(np.nanmean(sh["hist"]["kl_threat"][E0:])),
                             LLint_py=float(py[("py30", m)][s]["LLint"]), LLint_ship=float(py[("py30", "Ship")][s]["LLint"]),
                             incell=float(np.mean(np.array(err) < 125.0)), up_B=sh["bytes"]["up_rx"] / n_ep,
                             down_B=sh["bytes"]["down"] / n_ep, cpu_ship=1e3 * sh["cpu"] / n_ep,
                             cpu_uav=float(np.mean([1e3 * x["cpu"] / n_ep for x in uv]))))
        summ[m] = rows
        if rows:
            A = {k: np.array([r[k] for r in rows]) for k in rows[0]}
            print(f"{m} (n={len(rows)}): LL_int SITL {A['LLint'].mean():.3f}, Python {A['LLint_py'].mean():.3f} "
                  f"(+{100 * (A['LLint'].mean() / A['LLint_py'].mean() - 1):.1f}%), ship alone {A['LLint_ship'].mean():.3f}; "
                  f"in planned cell {100 * A['incell'].mean():.0f}%; uplink {A['up_B'].mean():.0f} B, downlink {A['down_B'].mean():.0f} B per epoch; "
                  f"CPU ship {A['cpu_ship'].mean():.0f} ms, UAV node {A['cpu_uav'].mean():.0f} ms per epoch")
    if summ["HFAI"]:
        h = {r["seed"]: r["LLint"] for r in summ["HFAI"]}
        for m in ("IG-SM", "MS"):
            o = {r["seed"]: r["LLint"] for r in summ[m]}
            c = [s for s in h if s in o]
            print(f"HFAI lower than {m} in {sum(h[s] < o[s] for s in c)} of {len(c)} flights")
    lat = 1e3 * np.array(lat)
    if len(lat):
        print(f"DDS latency median {np.median(lat):.1f} ms, 99th percentile {np.percentile(lat, 99):.1f} ms")
    pickle.dump(summ, open(os.path.join(ROOT, "results", "sitl_summary.pkl"), "wb"))
    tracks(int(sys.argv[1]) if len(sys.argv) > 1 else 0)


def tracks(seed, t0=1200.0, t1=1800.0):
    """UAV trails and contact tracks of minutes 20-30 of one HFAI flight (km)."""
    sys.path.insert(0, os.path.join(ROOT, "sitl", "nodes"))
    from hfai.core import Params
    from hfai.worlds import AISTruth, ais_model
    psi, mu = ais_model()
    P = Params(mu_leave=tuple(mu), n_epochs=30, n_uav=3)
    tr = AISTruth(P, seed)
    d = f"{LOG}/HFAI_s{seed}"
    out = {"uav": [], "merchant": [], "suspicious": [], "air": [], "ship": [P.ship_xy[0] / 1e3, P.ship_xy[1] / 1e3]}
    for u in range(3):
        L = pickle.load(open(f"{d}/uav{u}.pkl", "rb"))["log"]
        m = (L["t"] >= t0) & (L["t"] <= t1)
        out["uav"].append(np.c_[L["x"][m], L["y"][m]][::5].__truediv__(1e3).round(3).tolist())
    paths = {}
    for k in range(int(t0 // P.dt), int(t1 // P.dt) + 1):
        for i, r, c, s, kk in tr.steps[k]:
            paths.setdefault((int(i), int(s)), []).append(((c + .5) * P.fine_m / 1e3, (r + .5) * P.fine_m / 1e3))
    for (i, s), pts in paths.items():
        out[{1: "merchant", 2: "suspicious", 3: "air"}[s]].append(np.round(pts, 3).tolist())
    json.dump(out, open(os.path.join(ROOT, "results", "sitl_tracks.json"), "w"))


if __name__ == "__main__":
    main()
