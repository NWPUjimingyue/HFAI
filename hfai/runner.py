"""Episode runner of all compared methods (Section 5 of the manuscript).

Every method shares the ship model, the sensor models and, except for the fusion
variants, the track-preserving likelihood translation of Theorem 1: hypothesis-
conditioned filters start each epoch from the mixture of Eq. (11) with the
persistence weight of Eq. (10), and an unacknowledged uplink replaces the stored
track by its M-step prediction.
"""
import copy, time
import numpy as np
from math import erf, sqrt, log10
from scipy.special import logsumexp
from . import core as C, sim as S, decmcts as DM
from .core import (Params, Truth, NS, NK, PSI_TRUE, fine_transitions, relevance, ship_observe, ship_obs_lik,
                   footprint, uav_observe, fine_to_coarse, ship_fine_pos, ship_ranges)
from .worlds import PersistentModelTruth, AISTruth
from .tracks import TrackFusion

BASE = dict(obj="coarse", eta=0., rho=True, task="cond", kg=.06, fusion="lik", mesh=True, planner="greedy")
METHODS = {
    "HFAI": {},
    "HFAI-R": dict(reset=True),
    "HFAI-T": dict(obj="none"),
    "HFAI-U": dict(task="none", kg=0.),
    "HFAI-NP": dict(mesh=False),
    "HFAI-PS": dict(fusion="post"),
    "CF": dict(fusion="cf"),
    "CF-ACK": dict(fusion="cfack"),
    "HomFI": dict(obj="fine", eta=1., rho=False, task="fine", kg=.25),
    "IG-SM": dict(obj="exist", rho=False, task="exist", kg=1.0),
    "MS": dict(obj="lawn", rho=False, task="none", kg=0.),
    "CEN": dict(task="assign", kg=.015, lookahead=2),
    "DEC": dict(kg=.0075, planner="dec"),
    "TRK-A": dict(task="assign", kg=.015, lookahead=2, fusion="track"),
    "TRK": dict(task="assign", kg=.015, lookahead=2, fusion="track", oracle=True),
    "Ship": dict(task="none", kg=0.),
}
SHIP_SIDE = {"CEN", "TRK-A", "TRK"}          # planning on the ship
F32 = 4                                      # bytes per real number


class Bank(S.FilterBank):
    """Hypothesis-conditioned filters with persistent tracks (Eqs. 11-12)."""

    def start(self, psi):
        self.reset(psi)
        self.phi = self.init[None].repeat(self.P.NC, 0).copy()
        self.track = np.zeros(self.P.NC, bool)

    def set_psi(self, psi):
        self.psi = np.array(psi, float)
        self.init = np.repeat((self.psi.T / self.P.L)[:, :, None], self.P.L, axis=2)

    def new_epoch(self, omega):
        P = self.P
        w = omega[:, :, None, None]
        self.alpha = w * self.phi + (1 - w) * self.init[None]
        self.alpha0 = self.alpha.copy()
        self.active = self.track & (omega.max(1) > 0)
        self.pred = self.alpha.copy()
        self.logc = np.zeros((P.NC, 3))
        self.touched = np.zeros(P.NC, bool); self.det = np.zeros(P.NC, bool); self.conf = np.zeros(P.NC, bool)
        self.conf_ll = np.zeros((P.NC, 3))
        self.near = np.full(P.NC, np.inf)
        self.obs_log, self.det_steps, self.tau = {}, {}, 0

    def predict(self):
        self.tau += 1
        i = np.nonzero(self.active)[0]
        if len(i):
            self.pred[i] = self._transition(self.pred[i])
        j = np.nonzero(self.active | self.touched)[0]
        if len(j):
            self.alpha[j] = self._transition(self.alpha[j])

    def store(self, ack):
        """Received cells keep the filtered track, all others the prediction."""
        self.phi = self.pred.copy()
        self.phi[ack] = self.alpha[ack]
        self.track = self.active.copy()
        self.track[ack] = True

    def expected_counts(self, ci):
        """Smoothed mode marginal averaged over the detection instants (Eq. 26),
        with the backward pass started from the epoch's initial message."""
        P, nu, W, T = self.P, self.nu, self.W, self.tau
        log = self.obs_log.get(ci, {})
        f = [self.alpha0[ci] / self.alpha0[ci].sum((1, 2), keepdims=True)]
        for t in range(1, T + 1):
            a = self._transition(f[-1])
            if t in log:
                a = a * log[t]
            f.append(a / a.sum((1, 2), keepdims=True))
        Tm = (1 - nu) * np.eye(NK)[None] + nu * self.psi.T[:, None, :]
        b = np.ones((3, NK, P.L)); n = np.zeros((NK, 3)); ds = self.det_steps.get(ci, set())
        for t in range(T, 0, -1):
            if t in ds:
                g = f[t] * b
                n += (g / g.sum((1, 2), keepdims=True)).sum(2).T
            gb = b * log[t] if t in log else b
            h = np.einsum("klm,skm->skl", W, gb)
            bp = np.einsum("skj,sjl->skl", Tm, h)
            b = bp / bp.max()
        return n / max(len(ds), 1)


def loss_prob(d_km, d50, sigma=4.0):
    if d50 is None:
        return 0.0
    return .5 * (1 + erf(20 * log10(max(d_km, .05) / d50) / sigma / sqrt(2)))


def scaled(P, sea, pd_scale=1.0):
    """Sensor parameters under a sea state (radar P_D factor of small craft, radar
    surface false alarm, EO factor, UAV P_D factor, UAV false alarm) and a P_D factor."""
    Q = copy.copy(P)
    Q.sea = sea
    f = (sea[3] if sea else 1.0) * pd_scale
    Q.pd_centre, Q.pd_edge, Q.pd_outer = (x * f for x in (P.pd_centre, P.pd_edge, P.pd_outer))
    if sea:
        Q.pfa = sea[4]
    return Q


def ship_sensors(P, radar2=None):
    """Radar and EO tables for the present ship position, sea state and scenario."""
    r = ship_ranges(P)
    g, fas, ge = (P.sea[0], P.sea[1], P.sea[2]) if getattr(P, "sea", None) else (1., .02, 1.)
    pd = np.zeros((P.NC, NS))
    pd[:, 1] = .95
    pd[:, 2] = (.85 * np.exp(-r / 5.) if radar2 is None else radar2) * g
    pd[:, 3] = .9 if radar2 is not None else np.where(r <= 3, .9, .9 * np.exp(-(r - 3) / 1.5))
    R = np.zeros((P.NC, 3, NS))
    R[:, 0, 0], R[:, 1, 0], R[:, 2, 0] = 1 - fas - .005, fas, .005
    for s, (ps, pa) in zip((1, 2, 3), ((.95, .05), (.95, .05), (.15, .85))):
        R[:, 0, s] = 1 - pd[:, s]; R[:, 1, s] = pd[:, s] * ps; R[:, 2, s] = pd[:, s] * pa
    E = C.eo_lik(P)
    if ge != 1.:
        E[:, 1:, 1:] *= ge
        E[:, 0, 1:] = 1 - E[:, 1:, 1:].sum(1)
    return R, E


def make_truth(world, P, seed):
    if world == "model":
        return PersistentModelTruth(P, seed)
    if world == "ais":
        return AISTruth(P, seed)
    return Truth(P, seed)


def run(method, seed, world="real", n_epochs=60, n_uav=3, p_loss=0., p_down=0., speed_kn=0., sea=None,
        sea_known=True, d50=None, radar2=None, ais2=None, K=None, psi_alpha=None, learn=False, conf_p=0.,
        exec_err=0., pd_scale=1., label_noise=0., psi_truth=None, mu=None, params=None, over=None, log=False):
    """One episode; returns metrics (and per-contact and per-step records with log=True)."""
    cfg = dict(BASE); cfg.update(METHODS[method]); cfg.update(over or {})
    if method == "Ship":
        n_uav = 0
    kw = dict(n_epochs=n_epochs, n_uav=n_uav, conf_p=conf_p)
    if K is not None:              # finer grid at constant footprint, UAV speed, contact dynamics and false-alarm density
        f = 6.0 / K
        kw.update(K=K, fine_m=1500.0 / K, M=K, dt=60.0 / K, fp_r=(5 * K) // 12, mode_switch=.10 * f,
                  pfa=.0015 * f ** 3, t_hor_steps=12.0 / f)
    if mu is not None:
        kw["mu_leave"] = tuple(mu)
    kw.update(params or {})
    P0 = Params(**kw)
    if psi_truth is not None:
        P0.psi_true = np.array(psi_truth)
    if ais2 is not None:
        P0.ais = (P0.ais[0], P0.ais[1], ais2, P0.ais[3])
    truth = make_truth(world, P0, seed)
    Pt = scaled(P0, sea, pd_scale)                       # true sensors
    P = scaled(P0, sea if sea_known else None)           # assumed sensors
    rng, rs, rl, rx = (np.random.default_rng([seed, k]) for k in (2, 1, 3, 4))
    W = fine_transitions(P)
    ship = S.Ship(P, psi_alpha if psi_alpha is not None else 50. * PSI_TRUE + .01)
    if world == "model":
        ship.indep_b = truth.b_occ
    psi = ship.psi()
    mus = np.array(P.mu_leave)
    nb = n_uav if not cfg["mesh"] else 1
    banks = [Bank(P, W, P.mode_switch) for _ in range(max(nb, 1))]
    for b in banks:
        b.start(psi)
    bank_of = (lambda u: banks[u]) if not cfg["mesh"] else (lambda u: banks[0])
    trk = TrackFusion(P, psi, P.mode_switch) if cfg["fusion"] == "track" else None

    def ship_x(e):
        if not speed_kn:
            return P.ship_xy[0]
        L_, s_ = 7500., speed_kn * .514444 * 60 * e + 3750.
        s_ = s_ % (2 * L_)
        return 750. + (s_ if s_ <= L_ else 2 * L_ - s_)

    pos = [ship_fine_pos(P) for _ in range(n_uav)]
    lawn = [S.lawnmower_path(P, n_uav, i, pos[i]) for i in range(n_uav)]; ptr = [0] * n_uav
    tasks = None
    acc = {k: [] for k in ("ll", "llint", "miss_n", "miss_d", "fa_n", "fa_d", "down", "up", "bytes", "t_ship", "t_uav", "catll")}
    ident = {}
    first, last = {}, {}
    near = {"n": 0, "near": 0, "near_id": 0, "far": 0}
    cen = method in SHIP_SIDE
    seen_q = seen_tasks = seen_rho = None
    prev_cells = {}
    for e in range(n_epochs):
        tic = time.perf_counter()
        x = ship_x(e)
        for q_ in (P, Pt):
            q_.ship_xy = (x, 750.)
        R, E = ship_sensors(P, radar2); Rt, Et = ship_sensors(Pt, radar2)
        ship.ais = np.array(P.ais)
        rho = relevance(P) if cfg["rho"] else np.ones(P.NC)
        dist = lambda rc: np.hypot((rc[1] + .5) * P.fine_m - x, (rc[0] + .5) * P.fine_m - 750.) / 1e3
        q_prev = ship.q.copy()
        if e > 0:
            ship.predict()
        omega = np.clip((1 - mus)[None] * q_prev[:, 1:] / np.maximum(ship.q[:, 1:], 1e-300), 0, 1) if e > 0 \
            else np.zeros((P.NC, 3))
        if cfg.get("reset"):
            omega[:] = 0
        t0 = e * P.M
        o_r, o_a, o_e = ship_observe(Pt, truth.coarse_state(t0), Rt, rs, Et)
        L = ship_obs_lik(R, o_r, o_a, E, o_e, ship.ais)
        q = ship.q * L; ship.q = q / q.sum(1, keepdims=True)
        qS = ship.q.copy()                               # broadcast belief (after own sensing)
        tk = cfg["task"]
        if n_uav:
            if tk == "cond": tasks = S.task_cond_greedy(P, qS, psi, rho, pos, tasks)
            elif tk == "assign": tasks = S.task_assign(P, qS, psi, rho, pos, tasks)
            elif tk in ("fine", "exist"): tasks = S.task_distinct(P, qS, psi, pos, tasks, tk)
        acc["t_ship"].append(time.perf_counter() - tic)
        # downlink: one broadcast per epoch, forwarded over the mesh
        if not n_uav:
            got = True
        elif cen:
            got = True
        else:
            got = rl.random() >= p_down
            if got and d50 is not None:
                got = any(rl.random() >= loss_prob(dist(p), d50) for p in pos)
        acc["down"].append(got)
        if got or seen_q is None:
            seen_q, seen_tasks, seen_rho = qS, tasks, rho
        else:
            omega = np.zeros_like(omega)                 # weight unavailable: restart from D
        for b in banks:
            b.new_epoch(omega)
        pq, pt, pr = (qS, tasks, rho) if cen else (seen_q, seen_tasks, seen_rho)
        tu, ts = 0.0, 0.0
        for t in range(t0 + 1, t0 + P.M + 1):
            tic = time.perf_counter()
            for b in banks:
                b.predict()
            if trk is not None:
                trk.step()
            new = []
            if n_uav and cfg["planner"] == "dec":
                new = DM.plan(P, banks[0], pos, pt, pq, psi, pr, cfg, rng)
            else:
                wks = [{} for _ in banks]
                for u in range(n_uav):
                    bk = bank_of(u); wk = wks[u if not cfg["mesh"] else 0]
                    if cfg["obj"] == "lawn":
                        wp = lawn[u][ptr[u] % len(lawn[u])]
                        if tuple(pos[u]) == tuple(wp):
                            ptr[u] += 1; wp = lawn[u][ptr[u] % len(lawn[u])]
                        new.append((pos[u][0] + int(np.sign(wp[0] - pos[u][0])), pos[u][1] + int(np.sign(wp[1] - pos[u][1]))))
                        continue
                    best, bm = -np.inf, (0, 0)
                    task_u = pt[u] if pt is not None else None

                    def val(w_, rc, m):
                        v = 0. if cfg["obj"] == "none" else S._fp_value(P, bk, w_, pq, psi, pr, rc, cfg)
                        dt_ = S.d_task(P, rc, task_u) if (task_u is not None and cfg["kg"]) else 0.
                        return v - cfg["kg"] * dt_ - .004 * S.STEP_E[S.move_kind(m)]
                    ok = lambda rc: 0 <= rc[0] < P.G and 0 <= rc[1] < P.G
                    for m in S.MOVES:
                        rc = (pos[u][0] + m[0], pos[u][1] + m[1])
                        if not ok(rc):
                            continue
                        v = val(wk, rc, m)
                        if cfg.get("lookahead") == 2:
                            w2 = dict(wk); S._commit(P, bk, w2, rc)
                            v += .9 * max(val(w2, (rc[0] + a, rc[1] + b), (a, b)) for a, b in S.MOVES if ok((rc[0] + a, rc[1] + b)))
                        v += 1e-9 * rng.random()
                        if v > best:
                            best, bm = v, m
                    rc = (pos[u][0] + bm[0], pos[u][1] + bm[1])
                    if cen and d50 is not None and rl.random() < loss_prob(dist(pos[u]), d50):
                        rc = pos[u]                      # lost command: the UAV holds its position
                    S._commit(P, bk, wk, rc); new.append(rc)
            dtp = time.perf_counter() - tic
            if cen:
                ts += dtp
            else:
                tu += dtp
            tic = time.perf_counter()
            occ = truth.occupancy(t)
            idmap = {(int(r), int(c)): int(i) for i, r, c, s_, k in truth.steps[t]} if (trk is not None or log) else {}
            for u in range(n_uav):
                pos[u] = new[u]
                sense = pos[u]
                if exec_err and rx.random() < exec_err:
                    opts = [(pos[u][0] + a, pos[u][1] + b) for a, b in S.MOVES[1:]
                            if 0 <= pos[u][0] + a < P.G and 0 <= pos[u][1] + b < P.G]
                    sense = opts[rx.integers(len(opts))]
                fpt = footprint(Pt, *sense)
                obs, conf = uav_observe(Pt, fpt, occ, rng)
                if label_noise:
                    obs = [(1 + int(rx.integers(NK))) if (o > 0 and rx.random() < label_noise) else o for o in obs]
                if log:
                    d_c = min([np.hypot(r - pos[u][0], c - pos[u][1]) * P.fine_m for (r, c) in occ] or [np.inf])
                    near["n"] += 1
                    if d_c <= 500:
                        near["near"] += 1
                        (r_, c_) = min(occ, key=lambda rc: np.hypot(rc[0] - pos[u][0], rc[1] - pos[u][1]))
                        near["near_id"] += idmap.get((r_, c_), -1) in ident
                    near["far"] += dist(pos[u]) > 4.5
                if cen and d50 is not None and rl.random() < loss_prob(dist(pos[u]), d50):
                    continue                             # lost detection record
                fpm = footprint(P, *pos[u])
                bank_of(u).update(fpm, obs, conf)
                for ci in {fine_to_coarse(P, a, b)[0] for a, b, _ in fpm}:
                    bank_of(u).near[ci] = min(bank_of(u).near[ci], dist(pos[u]))
                if trk is not None:
                    for (rr, cc, pd), o in zip(fpt, obs):
                        if o > 0 and (rr, cc) in idmap:
                            trk.detect(idmap[(rr, cc)], fine_to_coarse(P, rr, cc)[0], o, pd)
            dto = time.perf_counter() - tic
            if method in ("HomFI", "CEN", "TRK-A", "TRK"):
                ts += dto                                # the ship also runs the fine model
            if method != "CEN":
                tu += dto
        # ---------------- uplink and fusion ----------------
        tic = time.perf_counter()
        n_up = 0
        if trk is not None:
            for ci, m in trk.messages().items():
                ship.fuse(ci, m - m[0])
                n_up += 1
            if cfg.get("oracle"):
                cur = {}
                for tid, ci, cl in truth.epoch_targets(e):
                    if tid in trk.logz:
                        cur.setdefault(int(ci), []).append(int(tid))
                for tid, ci in list(prev_cells.items()):
                    if not any(tid in v for v in cur.values()) or ci not in cur or tid not in cur[ci]:
                        p_t = trk.posterior(tid, ship.q[ci, 1:])
                        q_ = ship.q[ci].copy(); q_[1:] *= (1 - p_t); ship.q[ci] = q_ / q_.sum()
                prev_cells = {}
                for ci, tids in cur.items():
                    p_t = np.mean([trk.posterior(i, np.array(P.class_prior)) for i in tids], 0)
                    ship.q[ci] = np.r_[0., p_t]
                    for i in tids:
                        prev_cells[i] = ci
            ack = np.zeros(P.NC, bool)
        else:
            ack = np.zeros(P.NC, bool)
            for bi, b in enumerate(banks):
                for ci in np.nonzero(b.touched)[0]:
                    if p_loss and rl.random() < p_loss:
                        lost = True
                    else:
                        lost = (not cen) and d50 is not None and rl.random() < loss_prob(b.near[ci], d50)
                    acc["up"].append(not lost)
                    if lost:
                        continue
                    ack[ci] = True; n_up += 1
                    ll = np.r_[0., b.logc[ci]]
                    if cfg["fusion"] in ("post", "cf", "cfack"):
                        lq = np.log(np.maximum(seen_q[ci], 1e-300)) + ll
                        lq -= logsumexp(lq)                    # coarse posterior of the UAV layer
                        if cfg["fusion"] == "cf":
                            lq = lq - np.log(np.maximum(qS[ci], 1e-300))
                        elif cfg["fusion"] == "cfack":
                            lq = lq - np.log(np.maximum(seen_q[ci], 1e-300))
                        ll = lq
                    ship.fuse(ci, ll)
        for b in banks:
            b.store(ack if cfg["mesh"] else ack & b.touched)
        n_learn = 0                                       # cells whose learning statistic is uplinked (Eq. 26)
        if learn and n_uav:
            n_learn = int((banks[0].det & ack).sum())
            for ci in np.nonzero(banks[0].det)[0]:
                if not ack[ci]:
                    continue
                n = banks[0].expected_counts(ci)
                ship.alpha += ship.q[ci, 1:][None, :] * n
            psi = ship.psi()
            for b in banks:
                b.set_psi(psi)
        acc["t_ship"][-1] += time.perf_counter() - tic + ts
        acc["t_uav"].append(tu / max(n_uav, 1))
        # link traffic of the epoch (bytes)
        n_o = int(sum(b.touched.sum() for b in banks)) if trk is None else n_up
        if not n_uav:
            byt = 0
        elif method == "HomFI":
            byt = P.M * n_o * NK * P.L * F32 + P.M * n_o * (3 * NK * P.L + 1) * F32
        elif cen:
            byt = P.M * n_uav * 2 + P.M * n_uav + 3 * int(sum(b.det.sum() for b in banks))
        else:
            byt = P.NC * 3 * F32 + n_uav + n_o + n_up * (1 + 3 * F32) + n_learn * 3 * NK * F32
        acc["bytes"].append(byt)
        # ---------------- metrics ----------------
        s = truth.coarse_epoch(e); q = ship.q
        nll = -np.log(np.maximum(q[np.arange(P.NC), s], 1e-12)); th = s >= 2
        acc["ll"].append(nll.mean()); acc["llint"].append(nll[th].mean() if th.any() else np.nan)
        flag = q[:, 2] + q[:, 3] >= .5
        acc["miss_n"].append((th & ~flag).sum()); acc["miss_d"].append(th.sum())
        acc["fa_n"].append((~th & flag).sum()); acc["fa_d"].append((~th).sum())
        dets = np.nonzero(banks[0].det)[0] if n_uav and trk is None else []
        for ci in dets:
            if s[ci] in (1, 2):
                acc["catll"].append(-np.log(max(q[ci, s[ci]] / max(1 - q[ci, 0], 1e-12), 1e-12)))
        for tid, ci, cl in truth.epoch_targets(e):
            first.setdefault(int(tid), e); last[int(tid)] = e
            if tid not in ident and s[ci] == cl and q[ci, cl] >= .9:
                ident[int(tid)] = e
    h = slice(10, None); a = {k: np.array(v, float) for k, v in acc.items()}
    toi = [i for i in last if truth.cls[i] >= 2]
    tti = [ident[i] - first[i] + 1 for i in toi if i in ident]
    out = dict(LL=a["ll"][h].mean(), LLint=np.nanmean(a["llint"][h]),
               miss=100 * a["miss_n"][h].sum() / max(a["miss_d"][h].sum(), 1),
               FA=100 * a["fa_n"][h].sum() / a["fa_d"][h].sum(),
               ID=100 * np.mean([i in ident for i in toi]) if toi else np.nan,
               TTI=float(np.mean(tti)) if tti else np.nan,
               bytes=a["bytes"][h].mean(), cpu_ship=1e3 * a["t_ship"][h].mean(), cpu_uav=1e3 * a["t_uav"][h].mean(),
               down=100 * (1 - a["down"].mean()), up=100 * (1 - a["up"].mean()) if len(a["up"]) else 0.,
               catll=float(a["catll"].mean()) if len(a["catll"]) else np.nan)
    if learn or psi_alpha is not None:
        out["alpha"] = ship.alpha.copy()
    if log:
        # Kaplan-Meier records of contacts of interest: (minutes since appearance, identified?)
        out["km"] = [(ident[i] - first[i] + 1, 1) if i in ident else (last[i] - first[i] + 1, 0) for i in toi]
        out["near"] = {k: v / max(near["n"], 1) for k, v in near.items() if k != "n"}
        out["near"]["near_id_given_near"] = near["near_id"] / max(near["near"], 1)
    return out
