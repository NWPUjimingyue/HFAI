"""
Episode runner for heterogeneous federated active inference (HFAI) and the
baselines used in the paper.

Methods (key in METHODS)
------------------------
HFAI      likelihood uplink + belief downlink, ship-relevant (coarse) epistemic
          value for UAV control, conditional-greedy epistemic tasking.
HFAI-PS   as HFAI but UAVs uplink coarse *posteriors* (naive belief sharing).
HFAI-NP   as HFAI but no fine-level pre-fusion inside the UAV layer; the ship
          multiplies per-UAV coarse likelihoods (naive product).
HomFI     homogeneous federated inference: every platform runs the shared fine
          model; fine messages each UAV step; fine-state epistemic value.
IG-SM     information-gain sensor management on the target-existence map.
MS        master--slave: UAVs fly preset lawn-mower patterns.
CEN       centralised: raw detections to the ship every step, optimal
          assignment and two-step look-ahead.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import linear_sum_assignment
from .core import (Params, Truth, NS, NK, CONF, DIRS, fine_transitions, radar_lik, eo_lik,
                   relevance, ship_observe, ship_obs_lik, footprint, uav_observe,
                   lik_ratio, conf_ratio, fine_to_coarse, ship_fine_pos, coarse_centres,
                   rotor_power, PSI_TRUE)

EPS = 1e-300
F32 = 4  # bytes per float


def xlogx(p):
    p = np.asarray(p, float)
    return np.where(p > 0, p * np.log(np.maximum(p, EPS)), 0.0)


def ent(p, axis=None):
    return -xlogx(p).sum(axis=axis)


METHODS = {
    "HFAI":    dict(fusion="lik",  mesh=True,  obj="coarse", eta=0.0, rho=True,  task="cond",  learn=False),
    "HFAI-PS": dict(fusion="post", mesh=True,  obj="coarse", eta=0.0, rho=True,  task="cond",  learn=False),
    "HFAI-NP": dict(fusion="lik",  mesh=False, obj="coarse", eta=0.0, rho=True,  task="cond",  learn=False),
    "HomFI":   dict(fusion="lik",  mesh=True,  obj="fine",   eta=1.0, rho=False, task="fine",  learn=False, kg=0.25),
    "IG-SM":   dict(fusion="lik",  mesh=True,  obj="exist",  eta=0.0, rho=False, task="exist", learn=False, kg=0.25),
    "MS":      dict(fusion="lik",  mesh=True,  obj="lawn",   eta=0.0, rho=False, task="none",  learn=False),
    "Ship":    dict(fusion="lik",  mesh=True,  obj="coarse", eta=0.0, rho=True,  task="none",  learn=False),
    "CEN":     dict(fusion="lik",  mesh=True,  obj="coarse", eta=0.0, rho=True,  task="assign", learn=False,
                    lookahead=2),
}


# ---------------------------------------------------------------------------
# ship (coarse) model
# ---------------------------------------------------------------------------
class Ship:
    def __init__(self, P: Params, psi_alpha):
        self.P = P
        self.R = radar_lik(P)
        self.ais = np.array(P.ais)
        self.E = eo_lik(P) if P.eo_range > 0 else None
        self.alpha = np.array(psi_alpha, float)      # Dirichlet counts (NK, 3)
        p_occ = sum(P.n0_by_class) / P.NC
        q0 = np.array([1 - p_occ] + [p_occ * x for x in P.class_prior])
        self.q = np.tile(q0, (P.NC, 1))
        nc = P.nc
        self.border = np.zeros((nc, nc), bool)
        self.border[0, :] = self.border[-1, :] = self.border[:, 0] = self.border[:, -1] = True
        self.border = self.border.ravel()

    def psi(self):
        return self.alpha / self.alpha.sum(0, keepdims=True)

    def predict(self):
        P, nc = self.P, self.P.nc
        if getattr(self, "indep_b", None) is not None:
            # per-cell independent chain (model-consistent world)
            mu = np.array(P.mu_leave)
            q = self.q
            new = np.zeros_like(q)
            new[:, 1:] = q[:, 1:] * (1 - mu)[None] + q[:, :1] * self.indep_b * np.array(P.class_prior)[None]
            new[:, 0] = q[:, 0] * (1 - self.indep_b) + (q[:, 1:] * mu[None]).sum(1)
            self.q = new
            return
        new = np.zeros_like(self.q)
        for s in (1, 2, 3):
            m = self.q[:, s].reshape(nc, nc)
            mu = P.mu_leave[s - 1]
            out = np.pad(mu * m / 8.0, 1)
            inflow = sum(out[1 + dr:1 + dr + nc, 1 + dc:1 + dc + nc] for dr, dc in DIRS)
            new[:, s] = ((1 - mu) * m + inflow).ravel() + self.border * P.border_birth * P.class_prior[s - 1]
        tot = new[:, 1:].sum(1)
        scale = np.where(tot > 0.995, 0.995 / np.maximum(tot, 1e-12), 1.0)
        new[:, 1:] *= scale[:, None]
        new[:, 0] = 1 - new[:, 1:].sum(1)
        self.q = new

    def own_update(self, o_r, o_a, o_e=None):
        L = ship_obs_lik(self.R, o_r, o_a, self.E, o_e, self.ais)
        q = self.q * L
        self.q = q / q.sum(1, keepdims=True)
        if hasattr(self, "qt"):
            qt = self.qt * L
            self.qt = qt / qt.sum(1, keepdims=True)

    def predict_teacher(self):
        """Teacher belief: same coarse dynamics, behaviour-independent evidence."""
        q, self.q = self.q, self.qt
        self.predict()
        self.qt, self.q = self.q, q

    def fuse(self, ci, loglik):
        lq = np.log(np.maximum(self.q[ci], 1e-300)) + loglik
        lq -= logsumexp(lq)
        self.q[ci] = np.exp(lq)


# ---------------------------------------------------------------------------
# fine filter bank: hypothesis-conditioned filters (Theorem 1)
# ---------------------------------------------------------------------------
class FilterBank:
    """For every coarse cell c and coarse hypothesis s in {1,2,3} the UAV layer
    runs a forward filter over the fine state z = (k, l) under the
    s-conditioned fine dynamics (mode switching to Psi(.|s), then motion W_k).
    Messages are kept as ratios to the `empty' hypothesis, so that
    lambda(s) = exp(logc[c, s]) is the translated coarse likelihood."""

    def __init__(self, P: Params, W, nu):
        self.P, self.W, self.nu = P, W, nu
        self.reset(PSI_TRUE)

    def reset(self, psi):
        P = self.P
        self.psi = np.array(psi, float)
        self.init = np.repeat((self.psi.T / P.L)[:, :, None], P.L, axis=2)   # (3, NK, L)
        self.alpha = np.broadcast_to(self.init, (P.NC, 3, NK, P.L)).copy()
        self.logc = np.zeros((P.NC, 3))
        self.touched = np.zeros(P.NC, bool)
        self.det = np.zeros(P.NC, bool)
        self.conf = np.zeros(P.NC, bool)
        self.conf_ll = np.zeros((P.NC, 3))
        self.obs_log = {}
        self.det_steps = {}
        self.tau = 0

    def _transition(self, a):
        """a[..., s, k, l]: mode switching to Psi(.|s), then motion W_k."""
        tot = a.sum(-2, keepdims=True)
        a = (1 - self.nu) * a + self.nu * self.psi.T[:, :, None] * tot
        return np.einsum("...kl,klm->...km", a, self.W)

    def predict(self):
        self.tau += 1
        idx = np.nonzero(self.touched)[0]
        if len(idx):
            self.alpha[idx] = self._transition(self.alpha[idx])

    def update(self, fp, obs, conf=0):
        P = self.P
        cells = {}
        for (rr, cc, pd), o in zip(fp, obs):
            ci, l = fine_to_coarse(P, rr, cc)
            r = np.broadcast_to(lik_ratio(P, o, pd)[None, :], (3, NK))
            if P.conf_p > 0 and pd == P.pd_centre:
                r = r * conf_ratio(P, conf)[:, None]
                if conf > 0:
                    self.conf[ci] = True
                    self.conf_ll[ci] += np.log(conf_ratio(P, conf))
            self.alpha[ci][:, :, l] *= r
            lg = self.obs_log.setdefault(ci, {}).setdefault(self.tau, np.ones((3, NK, P.L)))
            lg[:, :, l] *= r
            cells[ci] = cells.get(ci, False) or (o > 0)
        for ci, d in cells.items():
            z = self.alpha[ci].sum((1, 2))
            self.alpha[ci] /= z[:, None, None]
            self.logc[ci] += np.log(z)
            self.touched[ci] = True
            self.det[ci] |= d
            if d:
                self.det_steps.setdefault(ci, set()).add(self.tau)

    def expected_counts(self, ci):
        """Learning statistic for the semantic mapping (one pseudo-draw per
        cell-epoch with detections): the smoothed mode marginal under each
        hypothesis s, averaged over the detection instants.  Because the mode
        chain is stationary with marginal Psi(.|s), its expectation equals
        Psi(.|s); unlike full VB counts, unobserved switch events (whose
        posterior merely reproduces the current estimate) are not counted."""
        P, nu, W = self.P, self.nu, self.W
        T = self.tau
        log = self.obs_log.get(ci, {})
        ob = [log.get(t, None) for t in range(T + 1)]
        f = [self.init.copy()]
        for t in range(1, T + 1):
            a = self._transition(f[-1])
            if ob[t] is not None:
                a = a * ob[t]
            f.append(a / a.sum((1, 2), keepdims=True))
        psiT = self.psi.T
        Tm = (1 - nu) * np.eye(NK)[None] + nu * psiT[:, None, :]    # (3, k, k')
        b = np.ones((3, NK, P.L))
        dsteps = self.det_steps.get(ci, set())
        n = np.zeros((NK, 3))
        for t in range(T, 0, -1):
            if t in dsteps:
                g = f[t] * b
                g /= g.sum((1, 2), keepdims=True)
                n += g.sum(2).T
            gb = b * ob[t] if ob[t] is not None else b
            h = np.einsum("klm,skm->skl", W, gb)
            bp = np.einsum("skj,sjl->skl", Tm, h)
            b = bp / bp.max()
        return n / max(len(dsteps), 1)


def hallucinate(P, alpha_c, logc_c, ls, pds):
    """No-detection pseudo-update used for sequential plan conditioning."""
    a = alpha_c.copy()
    for l, pd in zip(ls, pds):
        a[:, :, l] *= (1 - pd) / (1 - P.pfa)
    z = a.sum((1, 2))
    return a / z[:, None, None], logc_c + np.log(z)


# ---------------------------------------------------------------------------
# epistemic value of a footprint (Proposition 4 decomposition)
# ---------------------------------------------------------------------------
def _lse(x):
    m = x.max()
    return m + np.log(np.exp(x - m).sum())


def joint_belief(qS_c, alpha_c, logc_c):
    """q0 and q(s, k, l) for one coarse cell given the downlinked prior."""
    lw = np.log(np.maximum(qS_c[1:], 1e-300)) + logc_c
    l0 = np.log(max(qS_c[0], 1e-300))
    m = max(lw.max(), l0)
    w = np.exp(lw - m)
    w0 = np.exp(l0 - m)
    Z = w.sum() + w0
    return w0 / Z, (w / Z)[:, None, None] * alpha_c


_HPD = {}


def _h_given_z(pd):
    if pd not in _HPD:
        v = np.concatenate([np.full((NK, 1), 1 - pd), pd * CONF], 1)
        hb = -(pd * np.log(pd) + (1 - pd) * np.log(1 - pd))
        _HPD[pd] = (ent(v, axis=1), hb)
    return _HPD[pd]


def _xl(x):
    return x * np.log(x) if x > 0 else 0.0


def footprint_value(q0, qskl, ls, pds):
    """Return (I(s;o), I(z;o|s), I(e;o)) for fine cells `ls` of one coarse cell."""
    qf = qskl[:, :, ls]                                   # (3, NK, nf)
    pds = np.asarray(pds, float)
    J = np.einsum("skf,kj->sfj", qf, CONF) * pds[None, :, None]
    qs = qskl.sum((1, 2))
    Js = J.sum((1, 2))
    Jn = qs - Js
    po = J.sum(0)
    pn = q0 + Jn.sum()
    xJ = xlogx(J).sum()
    H_o = -xlogx(po).sum() - _xl(pn)
    lqs = np.log(np.maximum(qs, EPS))
    H_os = -(xJ - (Js * lqs).sum()) - (xlogx(Jn).sum() - (Jn * lqs).sum())
    I_s = max(H_o - H_os, 0.0)
    qkf = qf.sum(0)
    hz = [_h_given_z(pd) for pd in pds]
    H_oz = float((qkf * np.stack([h[0] for h in hz], 1)).sum())
    I_z = max(H_o - H_oz, I_s)
    qf_loc = qkf.sum(0)
    pe = qf_loc * pds
    H_e = -xlogx(pe).sum() - _xl(1 - pe.sum())
    H_el = float((qf_loc * np.array([h[1] for h in hz])).sum())
    return I_s, I_z - I_s, max(H_e - H_el, 0.0)


# ---------------------------------------------------------------------------
# ship-side tasking (coarse visit model; Proposition 6)
# ---------------------------------------------------------------------------
def visit_lik(P, psi, pv):
    """Lv[o, s]: outcome o in {none, label 1..NK} of one visit with det. prob pv."""
    m = (CONF.T @ psi)                                    # (NK, 3): p(khat|s)
    Lv = np.zeros((NK + 1, NS))
    Lv[0, 0] = 1 - P.fa_vis
    Lv[1:, 0] = P.fa_vis / NK
    Lv[0, 1:] = 1 - pv
    Lv[1:, 1:] = pv * m
    return Lv


def mi_visits(P, q, psi, pvs):
    """I(s; o_1..o_n) for independent visits with detection probs pvs."""
    if len(pvs) == 0:
        return 0.0
    J = q.copy()[None, :]                                  # (outcomes, NS)
    for pv in pvs:
        Lv = visit_lik(P, psi, pv)
        J = (J[:, None, :] * Lv[None, :, :]).reshape(-1, NS)
    po = J.sum(1)
    return ent(po) - ent(J) + ent(q)   # H(o) - H(o|s)


def travel_weight(P, uav_rc, ci):
    cc = coarse_centres(P)[ci]
    d = np.hypot(cc[0] - (uav_rc[1] + .5) * P.fine_m, cc[1] - (uav_rc[0] + .5) * P.fine_m)
    steps = d / P.fine_m
    return float(np.clip(1 - steps / P.t_hor_steps, 0.05, 1.0))


def task_cond_greedy(P, q, psi, rho, uav_pos, prev, hyst=0.25):
    """Sequential greedy maximisation of relevance-weighted conditional gains."""
    A = {}
    out = []
    for i, pos in enumerate(uav_pos):
        best, bc = -1, 0
        for ci in range(P.NC):
            pv = P.p_vis * travel_weight(P, pos, ci)
            base = A.get(ci, [])
            g = rho[ci] * (mi_visits(P, q[ci], psi, base + [pv]) - mi_visits(P, q[ci], psi, base))
            if prev is not None and prev[i] == ci:
                g *= 1 + hyst
            if g > best:
                best, bc = g, ci
        A.setdefault(bc, []).append(P.p_vis * travel_weight(P, pos, bc))
        out.append(bc)
    return out


def task_assign(P, q, psi, rho, uav_pos, prev, hyst=0.25):
    """Centralised optimal assignment (distinct cells) on single-visit gains."""
    V = np.zeros((len(uav_pos), P.NC))
    for i, pos in enumerate(uav_pos):
        for ci in range(P.NC):
            V[i, ci] = rho[ci] * mi_visits(P, q[ci], psi, [P.p_vis * travel_weight(P, pos, ci)])
            if prev is not None and prev[i] == ci:
                V[i, ci] *= 1 + hyst
    r, c = linear_sum_assignment(-V)
    out = [0] * len(uav_pos)
    for a, b in zip(r, c):
        out[a] = b
    return out


def task_value_single(P, q, psi, ci, pv, kind):
    if kind == "fine":
        Is = mi_visits(P, q, psi, [pv])
        m = CONF.T @ psi
        hC = ent(CONF, axis=1)
        Izs = sum(q[s] * pv * (np.log(P.L) + ent(m[:, s - 1]) - psi[:, s - 1] @ hC) for s in (1, 2, 3))
        return Is + Izs
    if kind == "exist":
        pe = 1 - q[0]
        pd1 = pe * pv + (1 - pe) * P.fa_vis
        return ent(pd1) + ent(1 - pd1) - pe * (ent(pv) + ent(1 - pv)) - (1 - pe) * (ent(P.fa_vis) + ent(1 - P.fa_vis))
    raise ValueError(kind)


def task_distinct(P, q, psi, uav_pos, prev, kind, hyst=0.25):
    out, used = [], set()
    for i, pos in enumerate(uav_pos):
        best, bc = -1, 0
        for ci in range(P.NC):
            if ci in used:
                continue
            g = task_value_single(P, q[ci], psi, ci, P.p_vis * travel_weight(P, pos, ci), kind)
            if prev is not None and prev[i] == ci:
                g *= 1 + hyst
            if g > best:
                best, bc = g, ci
        used.add(bc)
        out.append(bc)
    return out


# ---------------------------------------------------------------------------
# UAV motion
# ---------------------------------------------------------------------------
MOVES = [(0, 0)] + [tuple(d) for d in DIRS]
STEP_E = {0: rotor_power(0.0) * 10 / 1e3, 1: rotor_power(20.0) * 10 / 1e3,
          2: rotor_power(20.0 * np.sqrt(2)) * 10 / 1e3}     # kJ per step


def move_kind(m):
    return 0 if m == (0, 0) else (2 if (m[0] != 0 and m[1] != 0) else 1)


def d_task(P, rc, ci):
    R, C = divmod(ci, P.nc)
    r0, r1, c0, c1 = R * P.K, R * P.K + P.K - 1, C * P.K, C * P.K + P.K - 1
    dr = max(r0 - rc[0], 0, rc[0] - r1)
    dc = max(c0 - rc[1], 0, rc[1] - c1)
    return max(dr, dc)


def lawnmower_path(P, n_uav, i, start):
    G = P.G
    w = G // n_uav
    c0, c1 = i * w, (i + 1) * w if i < n_uav - 1 else G
    sp = 2 * P.fp_r + 1
    lanes = list(range(c0 + P.fp_r, c1, sp))
    wps = []
    for j, c in enumerate(lanes):
        rows = (1, G - 2) if j % 2 == 0 else (G - 2, 1)
        wps += [(rows[0], c), (rows[1], c)]
    return wps


# ---------------------------------------------------------------------------
# episode
# ---------------------------------------------------------------------------
def run_episode(P: Params, method: str, seed: int, psi_alpha=None, learn=None, eta=None,
                rho_on=None, p_loss=0.0, record=False, truth=None, kappa_g=0.06, overrides=None):
    cfg = dict(METHODS[method])
    if overrides:
        cfg.update(overrides)
    if learn is not None:
        cfg["learn"] = learn
    if eta is not None:
        cfg["eta"] = eta
    if rho_on is not None:
        cfg["rho"] = rho_on
    kappa_g = cfg.get("kg", kappa_g)          # per-method tuned guidance weight
    rng = np.random.default_rng([seed, 2])          # UAV sensing / planning noise
    rng_ship = np.random.default_rng([seed, 1])     # ship sensing (common random numbers)
    rng_loss = np.random.default_rng([seed, 3])     # packet losses
    truth = truth if truth is not None else Truth(P, seed)
    W = fine_transitions(P)
    if psi_alpha is None:
        psi_alpha = 50.0 * PSI_TRUE + 0.01
    ship = Ship(P, psi_alpha)
    if hasattr(truth, "b_occ"):
        ship.indep_b = truth.b_occ
    if cfg["learn"]:
        ship.qt = ship.q.copy()
    rho = relevance(P) if cfg["rho"] else np.ones(P.NC)
    rho_eval = relevance(P)
    n_u = P.n_uav
    banks = [FilterBank(P, W, P.mode_switch)] if cfg["mesh"] else [FilterBank(P, W, P.mode_switch) for _ in range(n_u)]
    pos = [ship_fine_pos(P) for _ in range(n_u)]
    tasks = None
    lawn = [lawnmower_path(P, n_u, i, pos[i]) for i in range(n_u)]
    lawn_ptr = [0] * n_u
    clock = dict(ship=0.0, uav=0.0)
    comm = dict(up=0, down=0, mesh=0)
    path_len = np.zeros(n_u)
    energy = np.zeros(n_u)
    T = P.n_epochs
    hist = {k: np.zeros(T) for k in ("kl", "kl_w", "acc", "brier", "kl_threat")}
    hist["alpha"] = np.zeros((T, NK, 3))
    hist["kl_ms_vis"] = np.full(T, np.nan)
    hist["msg_ls"] = np.zeros(T)
    hist["msg_n"] = np.zeros(T)
    hist["n_ms_vis"] = np.zeros(T)
    hist["n_cells_uav"] = np.zeros(T)
    calib_p, calib_y = [], []
    ident = {}
    last_alive = {}
    snaps = [] if record else None
    traj = [[tuple(p)] for p in pos] if record else None
    fine_centres_on = cfg["obj"] != "lawn"
    for e in range(T):
        t0 = e * P.M
        # ---------------- ship: predict, own sensing, tasking, broadcast ------
        tic = time.perf_counter()
        if e > 0:
            if cfg["learn"]:
                ship.predict_teacher()
            ship.predict()
        s_true = truth.coarse_state(t0)
        o_r, o_a, o_e = ship_observe(P, s_true, ship.R, rng_ship, ship.E)
        ship.own_update(o_r, o_a, o_e)
        qS = ship.q.copy()
        psi = ship.psi()
        if cfg["task"] == "cond":
            tasks = task_cond_greedy(P, qS, psi, rho, pos, tasks)
        elif cfg["task"] == "assign":
            tasks = task_assign(P, qS, psi, rho, pos, tasks)
        elif cfg["task"] in ("fine", "exist"):
            tasks = task_distinct(P, qS, psi, pos, tasks, cfg["task"])
        clock["ship"] += time.perf_counter() - tic
        # downlink accounting
        if cfg["obj"] == "lawn":
            pass
        elif method == "HomFI":
            comm["down"] += n_u * 2
        elif method == "CEN":
            pass
        else:
            comm["down"] += P.NC * 3 * F32 + n_u * 2 + (NK * 3 * F32 if cfg["learn"] else 0)
        for b in banks:
            b.reset(psi)
        # ---------------- UAV steps ------------------------------------------
        for t in range(t0 + 1, t0 + P.M + 1):
            tic = time.perf_counter()
            for b in banks:
                b.predict()
            new_pos = []
            # planning working copies (shared within mesh)
            work = {}
            for u in range(n_u):
                bank = banks[0] if cfg["mesh"] else banks[u]
                wk = work if cfg["mesh"] else {}
                if cfg["obj"] == "lawn":
                    wp = lawn[u][lawn_ptr[u] % len(lawn[u])]
                    if tuple(pos[u]) == tuple(wp):
                        lawn_ptr[u] += 1
                        wp = lawn[u][lawn_ptr[u] % len(lawn[u])]
                    m = (int(np.sign(wp[0] - pos[u][0])), int(np.sign(wp[1] - pos[u][1])))
                    new_pos.append((pos[u][0] + m[0], pos[u][1] + m[1]))
                    energy[u] += STEP_E[move_kind(m)]
                    continue
                best, bm = -np.inf, (0, 0)
                la = cfg.get("lookahead", 1)
                for m in MOVES:
                    rc = (pos[u][0] + m[0], pos[u][1] + m[1])
                    if not (0 <= rc[0] < P.G and 0 <= rc[1] < P.G):
                        continue
                    v = _fp_value(P, bank, wk, qS, psi, rho, rc, cfg)
                    v -= kappa_g * d_task(P, rc, tasks[u]) + 0.004 * STEP_E[move_kind(m)]
                    if la == 2:
                        wk2 = dict(wk)
                        _commit(P, bank, wk2, rc)
                        v2 = -np.inf
                        for m2 in MOVES:
                            rc2 = (rc[0] + m2[0], rc[1] + m2[1])
                            if not (0 <= rc2[0] < P.G and 0 <= rc2[1] < P.G):
                                continue
                            x = _fp_value(P, bank, wk2, qS, psi, rho, rc2, cfg) \
                                - kappa_g * d_task(P, rc2, tasks[u]) - 0.004 * STEP_E[move_kind(m2)]
                            v2 = max(v2, x)
                        v += 0.9 * v2
                    v += 1e-9 * rng.random()
                    if v > best:
                        best, bm = v, m
                rc = (pos[u][0] + bm[0], pos[u][1] + bm[1])
                _commit(P, bank, wk, rc)
                new_pos.append(rc)
                energy[u] += STEP_E[move_kind(bm)]
            dt_plan = time.perf_counter() - tic
            # move and observe
            occ = truth.occupancy(t)
            tic = time.perf_counter()
            for u in range(n_u):
                m = (new_pos[u][0] - pos[u][0], new_pos[u][1] - pos[u][1])
                path_len[u] += P.fine_m * (np.sqrt(2) if (m[0] and m[1]) else (1 if (m[0] or m[1]) else 0))
                pos[u] = new_pos[u]
                fp = footprint(P, *pos[u])
                obs, conf = uav_observe(P, fp, occ, rng)
                bank = banks[0] if cfg["mesh"] else banks[u]
                bank.update(fp, obs, conf)
                ndet = sum(1 for o in obs if o > 0)
                if cfg["mesh"] and n_u > 1:
                    comm["mesh"] += (n_u - 1) * (2 + 3 * ndet)
                if method == "CEN":
                    comm["up"] += 2 + len(obs)
                    comm["down"] += 2
                if method == "HomFI":
                    tc = {fine_to_coarse(P, rr, cc)[0] for rr, cc, _ in fp}
                    comm["up"] += len(tc) * (1 + NK * P.L * F32)
                    comm["down"] += len(tc) * (1 + (NK * P.L * 3 + 1) * F32)
                if record:
                    traj[u].append(tuple(pos[u]))
            dt_obs = time.perf_counter() - tic
            if method in ("CEN", "HomFI"):
                clock["ship"] += dt_plan + dt_obs
            else:
                clock["uav"] += dt_plan + dt_obs
        # ---------------- uplink and fusion -----------------------------------
        tic = time.perf_counter()
        psi = ship.psi()
        s_ep = truth.coarse_epoch(e)
        for b in banks:
            for ci in np.nonzero(b.touched)[0]:
                if b.det[ci] and s_ep[ci] > 0 and not b.conf[ci]:
                    logmsg = np.concatenate([[0.0], b.logc[ci]])
                    hist["msg_ls"][e] += -(logmsg[s_ep[ci]] - logsumexp(logmsg))
                    hist["msg_n"][e] += 1
                if p_loss > 0 and rng_loss.random() < p_loss:
                    continue
                ll = np.concatenate([[0.0], b.logc[ci]])
                if cfg["fusion"] == "post":
                    # UAV posterior (includes downlinked prior) multiplied naively
                    lq = np.log(np.maximum(qS[ci], 1e-300)) + ll
                    ll = lq - logsumexp(lq)
                ship.fuse(ci, ll)
                if method not in ("CEN", "HomFI"):
                    comm["up"] += 1 + 3 * F32 + (3 * NK * F32 if (cfg["learn"] and b.det[ci]) else 0)
        if cfg["learn"]:
            # VB update of the Dirichlet mapping: E-step statistics from the UAV
            # layer (expected draws under each hypothesis) weighted by the ship's
            # posterior over s (Eq. learn).
            for b in banks:
                for ci in np.nonzero(b.conf)[0]:
                    lt = np.log(np.maximum(ship.qt[ci], 1e-300)) + np.concatenate([[np.log(P.conf_fa)], b.conf_ll[ci]])
                    ship.qt[ci] = np.exp(lt - logsumexp(lt))
                for ci in np.nonzero(b.touched & b.det)[0]:
                    n = b.expected_counts(ci)                 # (NK, 3)
                    w = ship.qt[ci, 1:] if cfg.get("teacher") == "decoupled" else ship.q[ci, 1:]
                    if cfg.get("gate", 0.0) > 0 and ship.q[ci].max() < cfg["gate"]:
                        continue                              # confidence gating of the teacher
                    ship.alpha += n * w[None, :]
        clock["ship"] += time.perf_counter() - tic
        # ---------------- metrics ---------------------------------------------
        t1 = t0 + P.M
        s_end = truth.coarse_epoch(e)
        q = ship.q
        pt = np.maximum(q[np.arange(P.NC), s_end], 1e-12)
        nll = -np.log(pt)
        hist["kl"][e] = nll.mean()
        hist["kl_w"][e] = (rho_eval * nll).sum() / rho_eval.sum()
        thr = s_end >= 2
        hist["kl_threat"][e] = nll[thr].mean() if thr.any() else np.nan
        hist["acc"][e] = (q.argmax(1) == s_end).mean()
        Y = np.eye(NS)[s_end]
        hist["brier"][e] = ((q - Y) ** 2).sum(1).mean()
        hist["alpha"][e] = ship.alpha
        vis = np.zeros(P.NC, bool)
        for b in banks:
            vis |= b.touched & b.det
        sel = vis & ((s_end == 1) | (s_end == 2))
        if sel.any():
            hist["kl_ms_vis"][e] = nll[sel].sum()
            hist["n_ms_vis"][e] = sel.sum()
        hist["n_cells_uav"][e] = sum(int(b.touched.sum()) for b in banks)
        calib_p.append(q.ravel().copy())
        calib_y.append(Y.ravel().copy())
        for tid, ci, s in truth.epoch_targets(e):
            last_alive[tid] = e
            if tid not in ident and s_end[ci] == s and q[ci, s] >= 0.9:
                ident[tid] = e - truth.birth_epoch[tid] + 1
        if record:
            vis = np.zeros(P.NC, bool)
            for b in banks:
                vis |= b.touched
            snaps.append(dict(q=q.copy(), s=s_end.copy(), visited=vis, det=sum(b.det for b in banks) > 0, tasks=list(tasks) if tasks else None,
                              pos=[tuple(p) for p in pos], targets=truth.steps[t1].copy()))
    tti = []
    for tid, le in last_alive.items():
        s = truth.cls[tid]
        if tid in ident:
            tti.append((s, ident[tid], 1))
        else:
            tti.append((s, le - truth.birth_epoch[tid] + 1, 0))
    out = dict(hist=hist, tti=np.array(tti), clock=clock, comm=comm, path=path_len,
               energy=energy, alpha=ship.alpha.copy(),
               calib=(np.concatenate(calib_p), np.concatenate(calib_y)))
    if record:
        out["snaps"] = snaps
        out["traj"] = traj
    return out


def _cell_view(P, bank, wk, ci):
    if ci in wk:
        return wk[ci]
    return bank.alpha[ci], bank.logc[ci]


def _commit(P, bank, wk, rc):
    groups = {}
    for rr, cc, pd in footprint(P, *rc):
        ci, l = fine_to_coarse(P, rr, cc)
        groups.setdefault(ci, ([], []))
        groups[ci][0].append(l)
        groups[ci][1].append(pd)
    for ci, (ls, pds) in groups.items():
        a, lr = _cell_view(P, bank, wk, ci)
        wk[ci] = hallucinate(P, a, lr, ls, pds)


def _fp_value(P, bank, wk, qS, psi, rho, rc, cfg):
    groups = {}
    for rr, cc, pd in footprint(P, *rc):
        ci, l = fine_to_coarse(P, rr, cc)
        groups.setdefault(ci, ([], []))
        groups[ci][0].append(l)
        groups[ci][1].append(pd)
    v = 0.0
    for ci, (ls, pds) in groups.items():
        a, lr = _cell_view(P, bank, wk, ci)
        q0, qskl = joint_belief(qS[ci], a, lr)
        Is, Izs, Ie = footprint_value(q0, qskl, ls, pds)
        if cfg["obj"] == "coarse":
            v += rho[ci] * (Is + cfg["eta"] * Izs)
        elif cfg["obj"] == "fine":
            v += rho[ci] * (Is + Izs)
        elif cfg["obj"] == "exist":
            v += rho[ci] * Ie
    return v
