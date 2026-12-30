"""
Core model definitions for heterogeneous federated active inference (HFAI)
in an air--sea surveillance scenario: one surface ship (coarse model) and
several ship-borne UAVs (fine model).

Conventions
-----------
* Fine grid: G x G cells (G = nc*K), cell size `fine_m` metres.
  Fine index (r, c): r = row (north), c = column (east).
* Coarse grid: nc x nc cells, each made of K x K fine cells.
  Coarse index ci = R*nc + C with R = r//K, C = c//K.
  Local fine index inside a coarse cell: l = (r%K)*K + (c%K).
* Coarse (ship) state per cell: s in {0: empty, 1: merchant, 2: suspicious
  small craft, 3: low-altitude air target}.
* Fine (UAV) state per coarse cell: z = (l, k) or empty, where k is the
  behaviour mode (6 modes) and l the fine location.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field

S_NAMES = ["empty", "merchant", "suspicious", "air"]
K_NAMES = ["transit", "fishing", "loiter", "high-speed", "hover", "fly-by"]
NS = 4   # coarse states incl. empty
NK = 6   # behaviour modes

# True semantic mapping Psi[k, s-1] = p(k | s), s = merchant/suspicious/air:
# stationary distribution of behaviour modes given the coarse category.
PSI_TRUE = np.array([
    [0.60, 0.05, 0.00],
    [0.30, 0.30, 0.00],
    [0.10, 0.30, 0.00],
    [0.00, 0.35, 0.00],
    [0.00, 0.00, 0.45],
    [0.00, 0.00, 0.55],
])
# "Doctrinal" (mis-specified) mapping used in robustness tests: merchants are
# assumed to transit or wait at anchor, suspicious craft to pose as fishing
# boats or to sprint.  Neutral fishing vessels and loitering intruders are
# therefore misread.
PSI_WRONG = np.array([
    [0.70, 0.00, 0.00],
    [0.00, 0.60, 0.00],
    [0.30, 0.00, 0.00],
    [0.00, 0.40, 0.00],
    [0.00, 0.00, 0.45],
    [0.00, 0.00, 0.55],
])

# UAV label confusion C[k, khat]
CONF = np.array([
    [0.85, 0.02, 0.03, 0.08, 0.01, 0.01],
    [0.03, 0.82, 0.12, 0.01, 0.01, 0.01],
    [0.04, 0.10, 0.82, 0.02, 0.01, 0.01],
    [0.08, 0.01, 0.02, 0.87, 0.01, 0.01],
    [0.01, 0.01, 0.01, 0.01, 0.86, 0.10],
    [0.01, 0.01, 0.01, 0.01, 0.08, 0.88],
])
# per-step move probability (= speed * dt / fine_m): 6, 1.5, 2.5, 15, 1, 12 m/s
MOVE_P = np.array([0.24, 0.06, 0.10, 0.60, 0.04, 0.48])
DIRECTIONAL = np.array([True, False, False, True, False, True])
DIRS = np.array([(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)])


@dataclass
class Params:
    nc: int = 6                 # coarse cells per side
    K: int = 6                  # fine cells per coarse side
    fine_m: float = 250.0       # fine cell size [m]
    M: int = 6                  # UAV steps per ship epoch
    dt: float = 10.0            # UAV step [s]
    n_epochs: int = 60
    n_uav: int = 3
    ship_xy: tuple = (4500.0, 750.0)   # ship position [m]
    # targets
    n0_by_class: tuple = (5, 3, 2)
    birth_rate: float = 0.12    # per epoch
    class_prior: tuple = (0.5, 0.3, 0.2)
    mode_switch: float = 0.10   # per UAV step
    psi_true: np.ndarray = field(default_factory=lambda: PSI_TRUE.copy())
    # UAV sensor
    pd_centre: float = 0.92
    pd_edge: float = 0.85
    pd_outer: float = 0.75
    fp_r: int = 2               # footprint half-width in fine cells (1: 3x3, 2: 5x5)
    ais: tuple = (0.005, 0.60, 0.10, 0.0)   # p(AIS received | s)
    pfa: float = 0.0015
    # ship coarse dynamics (calibrated offline, see calibrate.py)
    mu_leave: tuple = (0.21, 0.29, 0.30)
    border_birth: float = 0.006
    # relevance weights rho_c = 1 + beta*exp(-d/d0)
    rho_beta: float = 1.0
    rho_d0: float = 3000.0
    # ship tasking visit model
    p_vis: float = 0.80
    fa_vis: float = 0.01
    t_hor_steps: float = 12.0
    eo_range: float = 2.0       # ship EO identification range [km] (0 = off)
    conf_p: float = 0.0         # UAV close-range confirmation prob. (target under nadir)
    conf_acc: float = 0.95
    conf_fa: float = 1e-4

    @property
    def G(self):
        return self.nc * self.K

    @property
    def NC(self):
        return self.nc * self.nc

    @property
    def L(self):
        return self.K * self.K


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def coarse_centres(P: Params):
    R, C = np.divmod(np.arange(P.NC), P.nc)
    size = P.K * P.fine_m
    return np.stack([(C + 0.5) * size, (R + 0.5) * size], 1)   # (x, y)


def ship_ranges(P: Params):
    cc = coarse_centres(P)
    return np.hypot(cc[:, 0] - P.ship_xy[0], cc[:, 1] - P.ship_xy[1]) / 1000.0  # km


def relevance(P: Params):
    d = ship_ranges(P) * 1000.0
    return 1.0 + P.rho_beta * np.exp(-d / P.rho_d0)


def fine_to_coarse(P: Params, r, c):
    return (r // P.K) * P.nc + (c // P.K), (r % P.K) * P.K + (c % P.K)


def ship_fine_pos(P: Params):
    return (int(P.ship_xy[1] // P.fine_m), int(P.ship_xy[0] // P.fine_m))


# ---------------------------------------------------------------------------
# fine (UAV-model) within-cell dynamics W_k (isotropic, reflecting)
# ---------------------------------------------------------------------------
def fine_transitions(P: Params, move_p=MOVE_P):
    K, L = P.K, P.L
    W = np.zeros((NK, L, L))
    for k in range(NK):
        for l in range(L):
            r, c = divmod(l, K)
            W[k, l, l] += 1 - move_p[k]
            for dr, dc in DIRS:
                rr, cc = r + dr, c + dc
                if 0 <= rr < K and 0 <= cc < K:
                    W[k, l, rr * K + cc] += move_p[k] / 8
                else:
                    W[k, l, l] += move_p[k] / 8
    return W


# ---------------------------------------------------------------------------
# ship sensor models
# ---------------------------------------------------------------------------
def radar_lik(P: Params):
    """R[c, o, s] = p(o_radar | s) for every coarse cell, o in {none, surf, air}."""
    r = ship_ranges(P)
    pd = np.zeros((P.NC, NS))
    pd[:, 1] = 0.95
    pd[:, 2] = 0.85 * np.exp(-r / 5.0)
    pd[:, 3] = np.where(r <= 3.0, 0.9, 0.9 * np.exp(-(r - 3.0) / 1.5))
    R = np.zeros((P.NC, 3, NS))
    R[:, 0, 0] = 1 - 0.02 - 0.005
    R[:, 1, 0] = 0.02
    R[:, 2, 0] = 0.005
    for s, (ps, pa) in zip((1, 2, 3), ((0.95, 0.05), (0.95, 0.05), (0.15, 0.85))):
        R[:, 0, s] = 1 - pd[:, s]
        R[:, 1, s] = pd[:, s] * ps
        R[:, 2, s] = pd[:, s] * pa
    return R


AIS_P = np.array([0.005, 0.60, 0.10, 0.0])   # p(AIS received | s)


def eo_lik(P: Params):
    """Ship electro-optical identification E[c, o, s], o in {none, M, S, A}:
    reliable only at short range (the `teacher' for mapping learning)."""
    r = ship_ranges(P)
    pid = np.where(r <= P.eo_range, 0.8, 0.8 * np.exp(-(r - P.eo_range) / 1.0)) if P.eo_range > 0 else np.zeros_like(r)
    E = np.zeros((P.NC, 4, NS))
    E[:, 0, 0] = 1.0
    for s in (1, 2, 3):
        E[:, 0, s] = 1 - pid
        for o in (1, 2, 3):
            E[:, o, s] = pid * (0.9 if o == s else 0.05)
    return E


def ship_observe(P: Params, s_true, R, rng, E=None):
    """Sample radar, AIS and (optionally) EO outcomes for every coarse cell."""
    u = rng.random(P.NC)
    cdf = np.cumsum(R[np.arange(P.NC), :, s_true], axis=1)
    o_r = (u[:, None] > cdf).sum(1)
    o_a = (rng.random(P.NC) < np.array(P.ais)[s_true]).astype(int)
    if E is None:
        return o_r, o_a, None
    u = rng.random(P.NC)
    cdf = np.cumsum(E[np.arange(P.NC), :, s_true], axis=1)
    o_e = np.minimum((u[:, None] > cdf).sum(1), 3)
    return o_r, o_a, o_e


def ship_obs_lik(R, o_r, o_a, E=None, o_e=None, ais=AIS_P):
    """Likelihood over s (NC, NS) of the ship's own radar + AIS (+ EO) outcomes."""
    lr = R[np.arange(R.shape[0]), o_r, :]
    la = np.where(o_a[:, None] == 1, ais[None, :], 1 - ais[None, :])
    out = lr * la
    if E is not None:
        out = out * E[np.arange(E.shape[0]), o_e, :]
    return out


# ---------------------------------------------------------------------------
# UAV sensor model
# ---------------------------------------------------------------------------
def footprint(P: Params, r, c):
    """Fine cells in the (2R+1)x(2R+1) footprint centred at (r, c) with detection
    probabilities that decrease from nadir to the outer ring."""
    out = []
    R = P.fp_r
    for dr in range(-R, R + 1):
        for dc in range(-R, R + 1):
            rr, cc = r + dr, c + dc
            if 0 <= rr < P.G and 0 <= cc < P.G:
                ring = max(abs(dr), abs(dc))
                pd = P.pd_centre if ring == 0 else (P.pd_edge if ring == 1 else P.pd_outer)
                out.append((rr, cc, pd))
    return out


def uav_observe(P: Params, fp, occ, rng):
    """Generate fine observations for footprint `fp` given occupancy dict
    occ[(r,c)] = (k, s). Returns (labels, conf): labels per footprint cell
    (0 = none, j = behaviour label j-1) and the close-range confirmation
    outcome for the nadir cell (0 = none, s = category)."""
    obs = []
    conf = 0
    for i, (rr, cc, pd) in enumerate(fp):
        ks = occ.get((rr, cc))
        nadir = (pd == P.pd_centre)
        if ks is not None:
            k, s = ks[0], ks[1]
            if rng.random() < pd:
                # label from the confusion model, or from a classifier's output
                # probabilities on real data (AIS-driven world)
                pk = CONF[k] if len(ks) == 2 else ks[2] / ks[2].sum()
                obs.append(1 + rng.choice(NK, p=pk))
            else:
                obs.append(0)
            if nadir and P.conf_p > 0 and rng.random() < P.conf_p:
                conf = s if rng.random() < P.conf_acc else int(rng.choice([x for x in (1, 2, 3) if x != s]))
        else:
            obs.append(1 + rng.integers(NK) if rng.random() < P.pfa else 0)
            if nadir and P.conf_p > 0 and rng.random() < P.conf_fa:
                conf = int(rng.integers(1, 4))
    return obs, conf


def conf_ratio(P: Params, conf):
    """c[s-1] = p(conf | target of class s under nadir) / p(conf | no target)."""
    if conf == 0:
        return np.full(3, (1 - P.conf_p) / (1 - P.conf_fa))
    c = np.full(3, P.conf_p * (1 - P.conf_acc) / 2)
    c[conf - 1] = P.conf_p * P.conf_acc
    return c / (P.conf_fa / 3)


def p0_obs(P: Params, o):
    return (1 - P.pfa) if o == 0 else P.pfa / NK


def lik_ratio(P: Params, o, pd):
    """ratio[k] = p(o | target with mode k in this fine cell) / p(o | no target)."""
    if o == 0:
        return np.full(NK, (1 - pd) / (1 - P.pfa))
    return pd * CONF[:, o - 1] / (P.pfa / NK)


# ---------------------------------------------------------------------------
# rotary-wing propulsion power model (Zeng, Xu & Zhang, 2019)
# ---------------------------------------------------------------------------
def rotor_power(V):
    P0, Pi, Utip, v0, d0, rho, s, A = 79.86, 88.63, 120.0, 4.03, 0.6, 1.225, 0.05, 0.503
    V = np.asarray(V, float)
    blade = P0 * (1 + 3 * V ** 2 / Utip ** 2)
    induced = Pi * np.sqrt(np.sqrt(1 + V ** 4 / (4 * v0 ** 4)) - V ** 2 / (2 * v0 ** 2))
    parasite = 0.5 * d0 * rho * s * A * V ** 3
    return blade + induced + parasite


# ---------------------------------------------------------------------------
# ground truth
# ---------------------------------------------------------------------------
class Truth:
    """Pre-generated ground-truth target trajectories (independent of UAVs)."""

    def __init__(self, P: Params, seed: int):
        rng = np.random.default_rng(10_000 + seed)
        self.P = P
        T = P.n_epochs * P.M + 1
        G = P.G
        tg = []   # each target: dict(id, s, r, c, k, h, alive)
        nid = 0
        used = set()
        for s, n in zip((1, 2, 3), P.n0_by_class):
            for _ in range(n):
                while True:
                    r, c = rng.integers(G), rng.integers(G)
                    ci, _ = fine_to_coarse(P, r, c)
                    # keep initial targets away from the ship's own cell
                    if ci not in used and np.hypot((c + .5) * P.fine_m - P.ship_xy[0],
                                                   (r + .5) * P.fine_m - P.ship_xy[1]) > 1500:
                        used.add(ci)
                        break
                k = rng.choice(NK, p=P.psi_true[:, s - 1])
                tg.append(dict(id=nid, s=s, r=r, c=c, k=k, h=rng.integers(8), birth=0, alive=True))
                nid += 1
        self.steps = []      # per step: array (n, 5) [id, r, c, s, k]
        self.birth_epoch = {t["id"]: 0 for t in tg}
        self.cls = {t["id"]: t["s"] for t in tg}
        for t in range(T):
            if t > 0:
                # births at epoch boundaries
                if t % P.M == 0:
                    for _ in range(rng.poisson(P.birth_rate)):
                        s = 1 + rng.choice(3, p=np.array(P.class_prior))
                        side = rng.integers(4)
                        pos = rng.integers(G)
                        r, c, h = [(0, pos, 5), (G - 1, pos, 1), (pos, 0, 3), (pos, G - 1, 7)][side]
                        k = rng.choice(NK, p=P.psi_true[:, s - 1])
                        tg.append(dict(id=nid, s=s, r=r, c=c, k=k, h=h, birth=t // P.M, alive=True))
                        self.birth_epoch[nid] = t // P.M
                        self.cls[nid] = s
                        nid += 1
                for x in tg:
                    if not x["alive"]:
                        continue
                    if rng.random() < P.mode_switch:
                        x["k"] = rng.choice(NK, p=P.psi_true[:, x["s"] - 1])
                    k = x["k"]
                    if rng.random() < MOVE_P[k]:
                        if DIRECTIONAL[k]:
                            if rng.random() < 0.15:
                                x["h"] = (x["h"] + rng.choice([-1, 1])) % 8
                            dr, dc = DIRS[[0, 1, 2, 4, 7, 6, 5, 3][x["h"]]]
                        else:
                            dr, dc = DIRS[rng.integers(8)]
                        rr, cc = x["r"] + dr, x["c"] + dc
                        if 0 <= rr < G and 0 <= cc < G:
                            x["r"], x["c"] = rr, cc
                        elif DIRECTIONAL[k] and rng.random() < 0.5:
                            x["alive"] = False          # leaves the area
                        else:
                            x["h"] = (x["h"] + 4) % 8   # turns back
            self.steps.append(np.array([[x["id"], x["r"], x["c"], x["s"], x["k"]]
                                        for x in tg if x["alive"]], dtype=int).reshape(-1, 5))
        self.n_targets = nid

    def coarse_state(self, t):
        P = self.P
        s = np.zeros(P.NC, dtype=int)
        a = self.steps[t]
        if len(a):
            ci, _ = fine_to_coarse(P, a[:, 1], a[:, 2])
            np.maximum.at(s, ci, a[:, 3])
        return s

    def epoch_targets(self, e):
        """Spatio-temporal block coarse-graining of epoch e: every target is
        assigned to the coarse cell it occupies for the majority of the epoch.
        Returns array (n, 3) [id, cell, s]."""
        P = self.P
        t0, t1 = e * P.M, (e + 1) * P.M
        cells = {}
        for t in range(t0, t1 + 1):
            for tid, r, c, s, k in self.steps[t]:
                ci, _ = fine_to_coarse(P, r, c)
                cells.setdefault((int(tid), int(s)), []).append(int(ci))
        out = []
        for (tid, s), cs in cells.items():
            if len(cs) * 2 < (t1 - t0 + 1):
                continue                      # present for less than half the epoch
            vals, cnt = np.unique(cs, return_counts=True)
            out.append((tid, vals[np.argmax(cnt)], s))
        return np.array(out, dtype=int).reshape(-1, 3)

    def coarse_epoch(self, e):
        s = np.zeros(self.P.NC, dtype=int)
        a = self.epoch_targets(e)
        if len(a):
            np.maximum.at(s, a[:, 1], a[:, 2])
        return s

    def occupancy(self, t):
        return {(int(r), int(c)): (int(k), int(s)) for _, r, c, s, k in self.steps[t]}


class ModelTruth:
    """Model-consistent world: data generated exactly by the hierarchical
    generative model assumed by HFAI (per-cell coarse Markov chain; within an
    epoch an s-conditioned fine process, re-initialised from Gamma(z|s) at the
    start of every epoch).  Used to validate the theory."""

    def __init__(self, P: Params, seed: int, b_occ=0.06):
        rng = np.random.default_rng(20_000 + seed)
        self.P = P
        T = P.n_epochs
        W = fine_transitions(P)
        mu = np.array(P.mu_leave)
        pri = np.array(P.class_prior)
        p_occ = sum(P.n0_by_class) / P.NC
        S = np.zeros((T + 1, P.NC), int)
        S[0] = np.where(rng.random(P.NC) < p_occ, 1 + rng.choice(3, P.NC, p=pri), 0)
        for e in range(1, T + 1):
            prev = S[e - 1]
            stay = rng.random(P.NC) >= np.where(prev > 0, mu[np.maximum(prev, 1) - 1], 1.0)
            born = rng.random(P.NC) < b_occ
            S[e] = np.where(prev > 0, np.where(stay, prev, 0),
                            np.where(born, 1 + rng.choice(3, P.NC, p=pri), 0))
        self.S = S
        self.b_occ = b_occ
        self.steps = [np.zeros((0, 5), int)]
        R0, C0 = np.divmod(np.arange(P.NC), P.nc)
        for e in range(T):
            occ = np.nonzero(S[e])[0]
            k = np.array([rng.choice(NK, p=P.psi_true[:, S[e, c] - 1]) for c in occ], int)
            l = rng.integers(P.L, size=len(occ))
            for t in range(P.M):
                for i, c in enumerate(occ):
                    if rng.random() < P.mode_switch:
                        k[i] = rng.choice(NK, p=P.psi_true[:, S[e, c] - 1])
                    l[i] = rng.choice(P.L, p=W[k[i], l[i]])
                rr = R0[occ] * P.K + l // P.K
                cc = C0[occ] * P.K + l % P.K
                ids = e * P.NC + occ
                self.steps.append(np.stack([ids, rr, cc, S[e, occ], k], 1).reshape(-1, 5))
        self.birth_epoch, self.cls = {}, {}
        for e in range(T):
            for c in np.nonzero(S[e])[0]:
                self.birth_epoch[e * P.NC + c] = e
                self.cls[e * P.NC + c] = S[e, c]

    def coarse_state(self, t):
        return self.S[min(t // self.P.M, self.P.n_epochs - 1)]

    def coarse_epoch(self, e):
        return self.S[e]

    def epoch_targets(self, e):
        c = np.nonzero(self.S[e])[0]
        return np.stack([e * self.P.NC + c, c, self.S[e, c]], 1).reshape(-1, 3)

    def occupancy(self, t):
        return {(int(r), int(c)): (int(k), int(s)) for _, r, c, s, k in self.steps[t]}
