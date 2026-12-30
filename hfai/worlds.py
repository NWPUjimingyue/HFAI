"""Ground-truth worlds beyond the realistic world of core.Truth.

PersistentModelTruth  model-consistent world of Eq. (8): independent coarse cells,
                      a persisting contact keeps its fine state across the epoch
                      boundary and a new contact draws its fine state from D.
AISTruth              AIS-driven world: merchants replay recorded AIS tracks of
                      cargo and tanker vessels; suspicious craft and aircraft
                      follow the realistic world.
"""
import pickle, os
import numpy as np
from .core import Params, Truth, NK, fine_to_coarse, fine_transitions

HERE = os.path.dirname(os.path.abspath(__file__))
AIS_POOL = os.path.join(HERE, "..", "data", "ais_pool.pkl")


class PersistentModelTruth:
    """Model-consistent world with persistent fine states (Eq. 8)."""

    def __init__(self, P: Params, seed: int, b_occ=0.06):
        rng = np.random.default_rng(30_000 + seed)
        self.P, self.b_occ = P, b_occ
        T, W = P.n_epochs, fine_transitions(P)
        mu, pri = np.array(P.mu_leave), np.array(P.class_prior)
        p_occ = sum(P.n0_by_class) / P.NC
        S = np.zeros((T, P.NC), int)
        S[0] = np.where(rng.random(P.NC) < p_occ, 1 + rng.choice(3, P.NC, p=pri), 0)
        new = np.zeros((T, P.NC), bool)
        new[0] = S[0] > 0
        for e in range(1, T):
            prev = S[e - 1]
            stay = (prev > 0) & (rng.random(P.NC) >= mu[np.maximum(prev, 1) - 1])
            born = (prev == 0) & (rng.random(P.NC) < b_occ)     # only an empty cell receives a contact
            S[e] = np.where(stay, prev, np.where(born, 1 + rng.choice(3, P.NC, p=pri), 0))
            new[e] = born
        self.S, self.new = S, new
        R0, C0 = np.divmod(np.arange(P.NC), P.nc)
        k = np.zeros(P.NC, int); l = np.zeros(P.NC, int); ids = np.full(P.NC, -1)
        nid = 0
        self.steps = [np.zeros((0, 5), int)]
        self.cls, self.birth_epoch, self.fine0 = {}, {}, {}
        for e in range(T):
            for c in np.nonzero(new[e])[0]:
                s = S[e, c]
                k[c] = rng.choice(NK, p=P.psi_true[:, s - 1]); l[c] = rng.integers(P.L)
                ids[c] = nid; self.cls[nid] = s; self.birth_epoch[nid] = e; nid += 1
            occ = np.nonzero(S[e])[0]
            for c in occ:
                self.fine0[(e, c)] = (k[c], l[c])
            for _ in range(P.M):
                for c in occ:
                    s = S[e, c]
                    if rng.random() < P.mode_switch:
                        k[c] = rng.choice(NK, p=P.psi_true[:, s - 1])
                    l[c] = rng.choice(P.L, p=W[k[c], l[c]])
                rr, cc = R0[occ] * P.K + l[occ] // P.K, C0[occ] * P.K + l[occ] % P.K
                self.steps.append(np.stack([ids[occ], rr, cc, S[e, occ], k[occ]], 1).reshape(-1, 5))
        self.n_targets = nid

    def coarse_state(self, t):
        return self.S[min(t // self.P.M, self.P.n_epochs - 1)]

    def coarse_epoch(self, e):
        return self.S[e]

    def epoch_targets(self, e):
        a = self.steps[e * self.P.M + 1]
        if not len(a):
            return np.zeros((0, 3), int)
        ci, _ = fine_to_coarse(self.P, a[:, 1], a[:, 2])
        return np.stack([a[:, 0], ci, a[:, 3]], 1)

    def occupancy(self, t):
        return {(int(r), int(c)): (int(k), int(s)) for _, r, c, s, k in self.steps[t]}


_POOL = None


def ais_pool():
    global _POOL
    if _POOL is None:
        _POOL = pickle.load(open(AIS_POOL, "rb"))
    return _POOL


class AISTruth(Truth):
    """Realistic world in which every merchant follows a recorded AIS track.

    A merchant takes a segment of a test-vessel track, rotated by a random angle
    and translated so that it starts at the merchant's initial position.  Its
    mode is transit at speeds of at least 3 kn and loiter below.  Positions are
    interpolated from the 10-min AIS grid to the UAV step."""

    def __init__(self, P: Params, seed: int, split="test"):
        super().__init__(P, seed)
        rng = np.random.default_rng(40_000 + seed)
        tracks = ais_pool()[split]
        G, fm, dt = P.G, P.fine_m, P.dt
        n_steps = len(self.steps)
        # first step and initial position of every merchant in the realistic world
        start = {}
        for t, a in enumerate(self.steps):
            for tid, r, c, s, k in a:
                if s == 1 and tid not in start:
                    start[tid] = (t, (c + .5) * fm, (r + .5) * fm)
        repl = {}
        for tid, (t0, x0, y0) in start.items():
            for _ in range(50):
                tr = tracks[rng.integers(len(tracks))]
                n_need = int(np.ceil((n_steps - t0) * dt / 600.0)) + 2
                if len(tr["x"]) < 3:
                    continue
                i0 = rng.integers(max(1, len(tr["x"]) - 1))
                seg = slice(i0, min(len(tr["x"]), i0 + n_need))
                x, y, v = tr["x"][seg], tr["y"][seg], tr["sog"][seg]
                if len(x) >= 2:
                    break
            th = rng.uniform(0, 2 * np.pi)
            dx, dy = x - x[0], y - y[0]
            X = x0 + np.cos(th) * dx - np.sin(th) * dy
            Y = y0 + np.sin(th) * dx + np.cos(th) * dy
            tt = np.arange(n_steps - t0) * dt / 600.0
            idx = np.arange(len(X))
            xs, ys = np.interp(tt, idx, X), np.interp(tt, idx, Y)
            vs = np.interp(tt, idx, v)
            alive = (tt <= idx[-1]) & (xs >= 0) & (xs < G * fm) & (ys >= 0) & (ys < G * fm)
            if not alive.all():
                alive[np.argmin(alive):] = False
            repl[tid] = (t0, xs, ys, vs, alive)
        new_steps = []
        for t, a in enumerate(self.steps):
            rows = [row for row in a if row[3] != 1]
            for tid, (t0, xs, ys, vs, alive) in repl.items():
                j = t - t0
                if 0 <= j < len(xs) and alive[j]:
                    r, c = int(ys[j] // fm), int(xs[j] // fm)
                    k = 0 if vs[j] >= 3.0 else 2          # transit or loiter
                    rows.append(np.array([tid, r, c, 1, k]))
            new_steps.append(np.array(rows, int).reshape(-1, 5))
        self.steps = new_steps


def ais_model(n_seeds=20):
    """Ship model of the AIS-driven world calibrated on the training vessels:
    merchant mapping (transit, loiter) and merchant leave rate per epoch."""
    from .core import PSI_TRUE
    st = ais_pool()["stats"]
    tr, lo = st["psi_merchant_train"]
    psi = PSI_TRUE.copy()
    psi[:, 0] = 0.0
    psi[0, 0], psi[2, 0] = tr, lo
    P = Params()
    n = leave = 0
    for seed in range(n_seeds):
        t = AISTruth(P, 50_000 + seed, split="train")
        prev = None
        for e in range(P.n_epochs):
            cur = {int(i): int(c) for i, c, s in t.epoch_targets(e) if s == 1}
            if prev is not None:
                for i, c in prev.items():
                    n += 1
                    leave += cur.get(i, -1) != c
            prev = cur
    mu = np.array(P.mu_leave, float)
    mu[0] = leave / max(n, 1)
    return psi, mu
