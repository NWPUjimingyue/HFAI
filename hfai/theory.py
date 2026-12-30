"""Numerical checks of the theoretical results (Section 5.2, Fig. 3 and Fig. 4b).

Translation checks use one coarse cell of the model-consistent world (Eq. 8): the
coarse state follows the ship's chain, a persisting contact keeps its fine state and
a new contact draws it from D.  The ship observes the cell with its radar, AIS and
EO sensors at 3.75 km, and in each UAV step a footprint covers part of the cell with
probability 0.7 at a random offset.
"""
import itertools
import numpy as np
from scipy.special import logsumexp
from scipy.stats import wilcoxon, spearmanr
from .core import (Params, NK, NS, PSI_TRUE, CONF, fine_transitions, footprint, fine_to_coarse, lik_ratio,
                   ship_observe, ship_obs_lik, uav_observe, Truth)
from . import sim as S
from .runner import ship_sensors


def kl(p, q):
    m = p > 0
    return float((p[m] * (np.log(p[m]) - np.log(np.maximum(q[m], 1e-300)))).sum())


class Cell:
    """One coarse cell: data generator, exact joint filter and HFAI translation."""

    def __init__(self, b=0.06, K=6, p_obs=0.7):
        self.P = P = Params(nc=1, K=K, fine_m=1500.0 / K)
        P.ship_xy = (4500.0, -4500.0)               # the cell lies 6.5 km from the ship
        self.W, self.nu = fine_transitions(P), P.mode_switch
        self.psi, self.mu, self.b, self.pi = PSI_TRUE.copy(), np.array(P.mu_leave), b, np.array(P.class_prior)
        self.D = np.repeat((self.psi.T / P.L)[:, :, None], P.L, axis=2)          # (3, NK, L)
        self.R, self.E = ship_sensors(P)
        self.p_obs = p_obs
        self.q0 = np.r_[.75, .25 * self.pi]

    def bu(self, a):
        tot = a.sum(-2, keepdims=True)
        a = (1 - self.nu) * a + self.nu * self.psi.T[:, :, None] * tot
        return np.einsum("...kl,klm->...km", a, self.W)

    def predict_coarse(self, q):
        new = np.empty(4)
        new[1:] = q[1:] * (1 - self.mu) + q[0] * self.b * self.pi
        new[0] = q[0] * (1 - self.b) + (q[1:] * self.mu).sum()
        return new

    def ratios(self, fp, obs):
        r = np.ones((NK, self.P.L))
        for (rr, cc, pd), o in zip(fp, obs):
            _, l = fine_to_coarse(self.P, rr, cc)
            r[:, l] *= lik_ratio(self.P, o, pd)
        return r

    def plan(self, rng):
        """Random footprints of one epoch (None: the cell is not observed in that step)."""
        P = self.P
        return [footprint(P, rng.integers(-2, P.K + 2), rng.integers(-2, P.K + 2)) if rng.random() < self.p_obs
                else None for _ in range(P.M)]

    def observe(self, s, z, plan, rng):
        """Fine path from z (or none for s=0) and UAV ratios along the plan."""
        P, steps = self.P, []
        for fp in plan:
            if s:
                k, l = z
                if rng.random() < self.nu:
                    k = rng.choice(NK, p=self.psi[:, s - 1])
                z = (k, rng.choice(P.L, p=self.W[k, l]))
            if fp is None:
                steps.append(None); continue
            occ = {divmod(int(z[1]), P.K): (int(z[0]), s)} if s else {}
            obs, _ = uav_observe(P, fp, occ, rng)
            steps.append(self.ratios(fp, obs))
        return z, steps

    def simulate(self, T, rng):
        s = rng.choice(4, p=self.q0)
        z = (rng.choice(NK, p=self.psi[:, s - 1]), rng.integers(self.P.L)) if s else None
        ep = []
        for e in range(T):
            if e > 0:
                if s and rng.random() < self.mu[s - 1]:
                    s, z = 0, None
                elif not s and rng.random() < self.b:
                    s = 1 + rng.choice(3, p=self.pi)
                    z = (rng.choice(NK, p=self.psi[:, s - 1]), rng.integers(self.P.L))
            o_r, o_a, o_e = ship_observe(self.P, np.array([s]), self.R, rng, self.E)
            Ls = ship_obs_lik(self.R, o_r, o_a, self.E, o_e, np.array(self.P.ais))[0]
            z, steps = self.observe(s, z, self.plan(rng), rng)
            ep.append(dict(s=s, Ls=Ls, steps=steps))
        return ep

    def filt(self, a0, steps):
        """Forward recursion (Eq. 12); returns log lambda (3,), the end message and its prediction."""
        a = a0 / a0.sum((1, 2), keepdims=True)
        lc = np.zeros(3)
        p = a.copy()
        for r in steps:
            a, p = self.bu(a), self.bu(p)
            if r is not None:
                a = a * r[None]
                z = a.sum((1, 2)); a = a / z[:, None, None]; lc = lc + np.log(z)
        return lc, a, p

    def joint(self, ep, use):
        """Exact forward filter over (s, k, l); use[e] False drops the UAV data of epoch e."""
        J, j0, out = .25 * self.pi[:, None, None] * self.D, .75, []
        for e, d in enumerate(ep):
            if e > 0:
                leave = (J.sum((1, 2)) * self.mu).sum()
                J = (1 - self.mu)[:, None, None] * J + j0 * self.b * self.pi[:, None, None] * self.D
                j0 = j0 * (1 - self.b) + leave
            J, j0 = J * d["Ls"][1:, None, None], j0 * d["Ls"][0]
            for r in d["steps"]:
                J = self.bu(J)
                if r is not None and use[e]:
                    J = J * r[None]
            z = J.sum() + j0
            J, j0 = J / z, j0 / z
            out.append(np.r_[j0, J.sum((1, 2))])
        return out

    def hfai(self, ep, use, rule="omega", ack=True, record=False):
        """Ship posterior of the translation.  rule: omega, zero (w=0), one (w=1) or a
        function (q_prev, omega) -> w.  use[e] False: the uplink of epoch e is lost."""
        q = self.q0.copy(); phi = self.D.copy(); out, rec = [], []
        for e, d in enumerate(ep):
            if e > 0:
                qm = self.predict_coarse(q)
                om = (1 - self.mu) * q[1:] / np.maximum(qm[1:], 1e-300)
            else:
                qm, om = q, np.zeros(3)
            w = {"omega": om, "zero": np.zeros(3), "one": np.ones(3)}[rule] if isinstance(rule, str) else rule(om)
            if e == 0:
                w = np.zeros(3)
            qs = qm * d["Ls"]; qs = qs / qs.sum()
            lp, ap, pp = self.filt(phi, d["steps"])
            ld, ad, pd_ = self.filt(self.D, d["steps"])
            a0 = w[:, None, None] * phi + (1 - w)[:, None, None] * self.D
            lam, a, p = self.filt(a0, d["steps"])
            if record:
                rec.append(dict(qs=qs, om=om, lp=lp, ld=ld, w=w, phi=phi, s=d["s"], steps=d["steps"]))
            if use[e]:
                lq = np.log(np.maximum(qs, 1e-300)) + np.r_[0., lam]
                q = np.exp(lq - logsumexp(lq))
            else:
                q = qs
            phi = a if (use[e] or not ack) else p
            out.append(q.copy())
        return (out, rec) if record else out


# ---------------------------------------------------------------------------
def fig3a(n_seq=40, T=60, seed=0, p_loss=.4):
    """Deviation from the joint filter (Theorems 1-2) and log-loss with and without tracks."""
    cell = Cell(); rng = np.random.default_rng(seed)
    rows = {k: [] for k in ("omega", "omega_ack", "omega_noack", "w0", "w1")}
    ll = {"omega": [], "w0": []}
    for i in range(n_seq):
        ep = cell.simulate(T, rng)
        allu = [True] * T
        lost = [rng.random() >= p_loss for _ in range(T)]
        J, Jl = cell.joint(ep, allu), cell.joint(ep, lost)
        for key, (use, rule, ack, ref) in {"omega": (allu, "omega", True, J), "omega_ack": (lost, "omega", True, Jl),
                                           "omega_noack": (lost, "omega", False, Jl), "w0": (allu, "zero", True, J),
                                           "w1": (allu, "one", True, J)}.items():
            Q = cell.hfai(ep, use, rule, ack)
            rows[key] += [float(np.abs(a - b).max()) for a, b in zip(Q, ref)]
            if key in ("omega", "w0"):
                ll[key] += [-np.log(max(q[d["s"]], 1e-300)) for q, d in zip(Q, ep)]
    return rows, ll


def fig3b(n_seq=40, T=60, seed=1, fracs=None):
    """Excess log-loss KL[p || p_hat] of perturbed weights against the bound of Corollary 1."""
    fracs = np.r_[np.geomspace(.005, 1, 24)] if fracs is None else fracs
    cell = Cell(); rng = np.random.default_rng(seed)
    pts = {"towards0": [], "towards1": []}
    n_ce = 0
    for i in range(n_seq):
        ep = cell.simulate(T, rng)
        _, rec = cell.hfai(ep, [True] * T, "omega", True, record=True)
        for r in rec[1:]:
            om, qs = r["om"], r["qs"]
            if not np.any(np.abs(r["lp"] - r["ld"]) > 1e-12):
                continue
            n_ce += 1
            lam = np.logaddexp(np.log(np.maximum(om, 1e-300)) + r["lp"], np.log(np.maximum(1 - om, 1e-300)) + r["ld"])
            p = np.log(qs) + np.r_[0., lam]; p = np.exp(p - logsumexp(p))
            for key, tgt in (("towards0", 0.), ("towards1", 1.)):
                for f in fracs:
                    w = om + f * (tgt - om)
                    if np.any(w <= 0) or np.any(w >= 1):
                        continue
                    th = float(np.max(np.abs(w - om) / np.minimum(w, 1 - w)))
                    lw = np.logaddexp(np.log(w) + r["lp"], np.log(1 - w) + r["ld"])
                    ph = np.log(qs) + np.r_[0., lw]; ph = np.exp(ph - logsumexp(ph))
                    pts[key].append((th, kl(p, ph)))
    return {k: np.array(v) for k, v in pts.items()}, n_ce


def product_vs_pooled(n=1000, seed=2, shifts=(5, 4, 3, 2, 1, 0)):
    """Lemma 1: product of two per-UAV messages against the pooled message."""
    cell = Cell(); rng = np.random.default_rng(seed); P = cell.P
    prior = np.r_[.5, .5 * cell.pi]
    out = {}
    for d in shifts:
        lp, lq = [], []
        for _ in range(n):
            s = rng.choice(4, p=prior)                  # the state follows the prior of the posterior
            z = (rng.choice(NK, p=cell.psi[:, s - 1]), rng.integers(P.L)) if s else None
            r1, r2, rp = [], [], []
            for t in range(P.M):
                if s:
                    k, l = z
                    if rng.random() < cell.nu:
                        k = rng.choice(NK, p=cell.psi[:, s - 1])
                    z = (k, rng.choice(P.L, p=cell.W[k, l]))
                occ = {divmod(int(z[1]), P.K): (int(z[0]), s)} if s else {}
                f1, f2 = footprint(P, 2, 2), footprint(P, 2, 2 + d)
                o1, _ = uav_observe(P, f1, occ, rng); o2, _ = uav_observe(P, f2, occ, rng)
                a, b = cell.ratios(f1, o1), cell.ratios(f2, o2)
                r1.append(a); r2.append(b); rp.append(a * b)
            L1, L2, Lp = (cell.filt(cell.D, x)[0] for x in (r1, r2, rp))
            for L, acc in ((Lp, lp), (L1 + L2, lq)):
                lw = np.log(prior) + np.r_[0., L]
                acc.append(-(lw[s] - logsumexp(lw)))
        overlap = (5 - d) / 5 if d <= 5 else 0.
        out[round(overlap, 2)] = (np.array(lp), np.array(lq))
    return out


def total_correlation(n_mc=40000, seed=3, s=2):
    """Lemma 1 by enumeration: 3x3 fine cells, two steps, no false alarms."""
    P = Params(nc=1, K=3, fine_m=500.0, pfa=0.0)
    W, nu, L = fine_transitions(P), P.mode_switch, 9
    psi = PSI_TRUE[:, s - 1]
    pd = .9
    # paths z0 -> z1 -> z2 with observations at steps 1 and 2
    p0 = np.outer(psi, np.full(L, 1 / L)).ravel()                             # (NK*L,)
    T = ((1 - nu) * np.eye(NK) + nu * psi[None, :])                            # k -> k'
    trans = np.zeros((NK * L, NK * L))
    for k in range(NK):
        for l in range(L):
            for k2 in range(NK):
                trans[k * L + l, k2 * L:(k2 + 1) * L] = T[k, k2] * W[k2, l]
    def obs_mat(cells):
        """A[o, z]: o = 0 none, or 1 + i*NK + j for a detection in cells[i] with label j."""
        A = np.zeros((1 + len(cells) * NK, NK * L))
        for k in range(NK):
            for l in range(L):
                if l in cells:
                    i = cells.index(l)
                    A[0, k * L + l] = 1 - pd
                    A[1 + i * NK:1 + (i + 1) * NK, k * L + l] = pd * CONF[k]
                else:
                    A[0, k * L + l] = 1.0
        return A
    out = {}
    rng = np.random.default_rng(seed)
    for ov in range(4):
        c1 = [0, 3, 6]                                                         # column 0
        c2 = [0, 3, 6][:ov] + [1, 4, 7][ov:]                                   # ov shared cells
        A1, A2 = obs_mat(c1), obs_mat(c2)
        # joint over (o1_1, o1_2, o2_1, o2_2): sum over z1, z2
        p1 = p0 @ trans                                                        # z1
        # z1 ~ p1, z2 | z1 ~ trans; observations at z1 and z2
        J = np.einsum("a,ab,xa,ya,ub,vb->xuyv", p1, trans, A1, A2, A1, A2, optimize=True)     # (o1@1, o1@2, o2@1, o2@2)
        P12 = J.reshape(A1.shape[0] ** 2, A2.shape[0] ** 2)
        Pa, Pb = P12.sum(1), P12.sum(0)
        m = P12 > 0
        tc = float((P12[m] * (np.log(P12[m]) - np.log(np.outer(Pa, Pb)[m]))).sum())
        idx = rng.choice(P12.size, size=n_mc, p=(P12 / P12.sum()).ravel())
        i, j = np.unravel_index(idx, P12.shape)
        lr = np.log(Pa[i]) + np.log(Pb[j]) - np.log(P12[i, j])
        out[ov] = dict(tc=tc, mc=float(lr.mean()), ci=1.96 * float(lr.std(ddof=1)) / np.sqrt(n_mc))
    return out


def lemma2(cell, prior, comp_a, comp_b, comp_bhat, eps, plan, rng, n=200):
    """Monte Carlo of Lemma 2 for one plan: excess log-loss and its bound.
    The excess is averaged as the divergence between the two posteriors, which has
    the same expectation as the log-loss difference and a smaller variance.
    comp_*: (3, NK, L) initial messages per category; eps: (3,) weights of component b."""
    def lam(a0, steps):
        return cell.filt(a0, steps)[0]
    exc, bnd = [], 0.
    for _ in range(n):
        s = rng.choice(4, p=prior)
        if s:
            src = comp_b if rng.random() < eps[s - 1] else comp_a
            pz = src[s - 1].ravel(); i = rng.choice(pz.size, p=pz / pz.sum())
            z = divmod(i, cell.P.L)
        else:
            z = None
        _, steps = cell.observe(s, z, plan, rng)
        la, lb, lbh = lam(comp_a, steps), lam(comp_b, steps), lam(comp_bhat, steps)
        e_ = np.clip(eps, 1e-300, 1)
        Lt = np.logaddexp(np.log(np.clip(1 - eps, 1e-300, 1)) + la, np.log(e_) + lb)
        Lh = np.logaddexp(np.log(np.clip(1 - eps, 1e-300, 1)) + la, np.log(e_) + lbh)
        pt = np.log(prior) + np.r_[0., Lt]; ph = np.log(prior) + np.r_[0., Lh]
        exc.append(kl(np.exp(pt - logsumexp(pt)), np.exp(ph - logsumexp(ph))))
    for s in (1, 2, 3):                                                        # KL[L^b_s || L^bhat_s]
        if prior[s] * eps[s - 1] < 1e-12:
            continue
        v = []
        for _ in range(max(n // 4, 20)):
            pz = comp_b[s - 1].ravel(); i = rng.choice(pz.size, p=pz / pz.sum())
            _, steps = cell.observe(s, divmod(i, cell.P.L), plan, rng)
            v.append(lam(comp_b, steps)[s - 1] - lam(comp_bhat, steps)[s - 1])
        bnd += prior[s] * eps[s - 1] * max(float(np.mean(v)), 0.)
    return float(np.mean(exc)), bnd


def exits(eps_list=(.1, .2, .3, .4, .5), n_plans=60, seed=4):
    """Lemma 2 for contacts that leave the cell within an epoch."""
    cell = Cell(); rng = np.random.default_rng(seed); P = cell.P
    prior = np.r_[.5, .5 * cell.pi]
    out = {}
    for eps in eps_list:
        E, B = [], []
        for _ in range(n_plans):
            plan = cell.plan(rng)
            ex, bd = [], 0.
            # exact data likelihood: with probability eps the contact leaves at a uniform step
            def L_stay(steps):
                return cell.filt(cell.D, steps)[0]
            def L_exit(steps):
                a = cell.D / cell.D.sum((1, 2), keepdims=True); lc = np.zeros(3); outs = []
                for t, r in enumerate(steps):
                    outs.append(lc.copy())                 # leaves before step t: no further evidence
                    a = cell.bu(a)
                    if r is not None:
                        a = a * r[None]; z = a.sum((1, 2)); a = a / z[:, None, None]; lc = lc + np.log(z)
                return logsumexp(np.array(outs), axis=0) - np.log(len(steps))
            for _ in range(60):
                s = rng.choice(4, p=prior)
                leave = s and rng.random() < eps
                z = (rng.choice(NK, p=cell.psi[:, s - 1]), rng.integers(P.L)) if s else None
                tl = rng.integers(P.M) if leave else P.M
                steps = []
                for t, fp in enumerate(plan):
                    if s and t < tl:
                        k, l = z
                        if rng.random() < cell.nu:
                            k = rng.choice(NK, p=cell.psi[:, s - 1])
                        z = (k, rng.choice(P.L, p=cell.W[k, l]))
                    if fp is None:
                        steps.append(None); continue
                    occ = {divmod(int(z[1]), P.K): (int(z[0]), s)} if (s and t < tl) else {}
                    obs, _ = uav_observe(P, fp, occ, rng)
                    steps.append(cell.ratios(fp, obs))
                ls, le = L_stay(steps), L_exit(steps)
                Lt = np.logaddexp(np.log(1 - eps) + ls, np.log(eps) + le)
                pt = np.log(prior) + np.r_[0., Lt]; ph = np.log(prior) + np.r_[0., ls]
                ex.append(kl(np.exp(pt - logsumexp(pt)), np.exp(ph - logsumexp(ph))))
            v = []
            for s in (1, 2, 3):
                kk = []
                for _ in range(15):
                    z = (rng.choice(NK, p=cell.psi[:, s - 1]), rng.integers(P.L)); tl = rng.integers(P.M)
                    steps = []
                    for t, fp in enumerate(plan):
                        if t < tl:
                            k, l = z
                            if rng.random() < cell.nu:
                                k = rng.choice(NK, p=cell.psi[:, s - 1])
                            z = (k, rng.choice(P.L, p=cell.W[k, l]))
                        if fp is None:
                            steps.append(None); continue
                        occ = {divmod(int(z[1]), P.K): (int(z[0]), s)} if t < tl else {}
                        obs, _ = uav_observe(P, fp, occ, rng)
                        steps.append(cell.ratios(fp, obs))
                    kk.append(L_exit(steps)[s - 1] - L_stay(steps)[s - 1])
                bd += prior[s] * eps * max(float(np.mean(kk)), 0.)
            E.append(np.mean(ex)); B.append(bd)
        out[eps] = (float(np.mean(E)), float(np.mean(B)))
    return out


def translations_lemma2(n_seq=20, T=60, seed=5, p_loss=.4, n_mc=40):
    """Lemma 2 for the reset translation, the carry-over and the uplink without acknowledgement."""
    cell = Cell(); rng = np.random.default_rng(seed)
    acc = {"reset": [[], []], "carry": [[], []], "noack": [[], []]}
    for i in range(n_seq):
        ep = cell.simulate(T, rng)
        lost = [rng.random() >= p_loss for _ in range(T)]
        _, rec = cell.hfai(ep, [True] * T, "omega", True, record=True)
        _, recl = cell.hfai(ep, lost, "omega", True, record=True)
        _, recn = cell.hfai(ep, lost, "omega", False, record=True)
        for e in range(1, T, 6):
            r = rec[e]; om = r["om"]; plan = cell.plan(rng)
            if om.max() < 1e-6:
                continue
            x, b = lemma2(cell, r["qs"], cell.D, r["phi"], cell.D, om, plan, rng, n_mc)      # reset
            acc["reset"][0].append(x); acc["reset"][1].append(b)
            x, b = lemma2(cell, r["qs"], r["phi"], cell.D, r["phi"], 1 - om, plan, rng, n_mc)  # carry-over
            acc["carry"][0].append(x); acc["carry"][1].append(b)
            if not lost[e - 1]:
                rn, rl = recn[e], recl[e]
                if np.abs(rn["phi"] - rl["phi"]).max() > 1e-9 and rl["om"].max() > 1e-6:
                    x, b = lemma2(cell, rl["qs"], cell.D, rl["phi"], rn["phi"], rl["om"], plan, rng, n_mc)
                    acc["noack"][0].append(x); acc["noack"][1].append(b)
    return {k: (float(np.mean(v[0])), float(np.mean(v[1])), len(v[0])) for k, v in acc.items()}


def closed_form_vs_mc(n_beliefs=60, n_mc=4000, seed=6):
    """Corollary 2 without false alarms against Monte Carlo with false alarms."""
    rng = np.random.default_rng(seed); P = Params(nc=1)
    cf, mc = [], []
    for _ in range(n_beliefs):
        qs = rng.dirichlet(np.ones(4))
        alpha = rng.dirichlet(np.ones(NK * P.L) * .3, size=3).reshape(3, NK, P.L)
        q0, qskl = qs[0], qs[1:, None, None] * alpha
        fp = footprint(P, rng.integers(P.K), rng.integers(P.K))
        ls = [fine_to_coarse(P, rr, cc)[1] for rr, cc, _ in fp]; pds = [pd for _, _, pd in fp]
        cf.append(S.footprint_value(q0, qskl, ls, pds)[0])
        # exact p(o | s) for sampled o with false alarms
        lsum = []
        for _ in range(n_mc):
            s = rng.choice(4, p=qs)
            if s:
                i = rng.choice(NK * P.L, p=alpha[s - 1].ravel()); k, l = divmod(i, P.L)
            obs = []
            for li, pd in zip(ls, pds):
                if s and li == l:
                    obs.append(1 + rng.choice(NK, p=CONF[k]) if rng.random() < pd else 0)
                else:
                    obs.append(1 + rng.integers(NK) if rng.random() < P.pfa else 0)
            r = np.ones((NK, P.L))
            for li, pd, o in zip(ls, pds, obs):
                r[:, li] *= lik_ratio(P, o, pd)
            lr = np.r_[0., np.log(np.einsum("skl,kl->s", alpha, r))]
            lp = lr - logsumexp(np.log(np.maximum(qs, 1e-300)) + lr)
            lsum.append(lp[s])
        mc.append(float(np.mean(lsum)))
    cf, mc = np.array(cf), np.array(mc)
    return cf, mc


def greedy_vs_exhaustive(n=1200, seed=7, beta=0.25, n_ep=20):
    """Lemma 3: greedy tasking against exhaustive search over all assignments."""
    rng = np.random.default_rng(seed)
    from .core import relevance
    P = Params()
    psi = PSI_TRUE
    rho = relevance(P)
    beliefs = []
    k = 0
    while len(beliefs) < n:
        tr = Truth(Params(n_epochs=n_ep), 500 + k); k += 1
        ship = S.Ship(P, 50 * PSI_TRUE + .01)
        R, E = ship_sensors(P)
        rs = np.random.default_rng(k)
        for e in range(n_ep):
            if e:
                ship.predict()
            o = ship_observe(P, tr.coarse_state(e * P.M), R, rs, E)
            L = ship_obs_lik(R, *o[:2], E, o[2], ship.ais)
            q = ship.q * L; ship.q = q / q.sum(1, keepdims=True)
            beliefs.append(ship.q.copy())
    beliefs = beliefs[:n]
    A = np.array(list(itertools.product(range(P.NC), repeat=3)))           # all assignments
    ratio, ratio_b = [], []
    for q in beliefs:
        pos = [(rng.integers(P.G), rng.integers(P.G)) for _ in range(3)]
        pv = np.array([[P.p_vis * S.travel_weight(P, p_, c) for c in range(P.NC)] for p_ in pos])
        V = np.zeros((P.NC, 8))                                              # value of each set of visitors
        for c in range(P.NC):
            for m in range(1, 8):
                V[c, m] = rho[c] * S.mi_visits(P, q[c], psi, [pv[u, c] for u in range(3) if m >> u & 1])
        Jall = np.zeros(len(A))
        for c in range(P.NC):
            mask = ((A == c) * np.array([1, 2, 4])).sum(1)
            Jall += V[c, mask]
        def J(a):
            return sum(V[c, sum(1 << u for u in range(3) if a[u] == c)] for c in set(a))
        best = Jall.max()
        g = S.task_cond_greedy(P, q, psi, rho, pos, None, hyst=0.)
        prev = [int(rng.integers(P.NC)) for _ in range(3)]
        gb = S.task_cond_greedy(P, q, psi, rho, pos, prev, hyst=beta)
        ratio.append(J(g) / best); ratio_b.append(J(gb) / best)
    return np.array(ratio), np.array(ratio_b)


def footprint_values():
    """Fig. 4(b): ship-relevant and nuisance values of every footprint over a 3x3 block."""
    Pm = Params(nc=3)
    qS = np.array([[0.97, 0.02, 0.005, 0.005], [0.02, 0.96, 0.01, 0.01], [0.55, 0.15, 0.20, 0.10],
                   [0.60, 0.10, 0.15, 0.15], [0.05, 0.10, 0.80, 0.05], [0.97, 0.02, 0.005, 0.005],
                   [0.02, 0.03, 0.03, 0.92], [0.85, 0.05, 0.05, 0.05], [0.40, 0.30, 0.25, 0.05]])
    kind = []
    for q in qS:
        if q[0] >= .85:
            kind.append("empty")
        elif q[1:].max() / (1 - q[0]) >= .8:
            kind.append("known")
        else:
            kind.append("uncertain")
    alpha = np.repeat((PSI_TRUE.T / Pm.L)[None, :, :, None], Pm.NC, 0).repeat(Pm.L, 3)
    pts = {"empty": [], "known": [], "uncertain": []}
    for r in range(Pm.G):
        for c in range(Pm.G):
            Is = Iz = 0.
            for ci, (ls, pds) in _groups(Pm, r, c).items():
                q0, qskl = S.joint_belief(qS[ci], alpha[ci], np.zeros(3))
                a, b, _ = S.footprint_value(q0, qskl, ls, pds)
                Is += a; Iz += b
            pts[kind[fine_to_coarse(Pm, r, c)[0]]].append((Is, Iz))
    return {k: np.array(v) for k, v in pts.items()}


def _groups(P, r, c):
    g = {}
    for rr, cc, pd in footprint(P, r, c):
        ci, l = fine_to_coarse(P, rr, cc)
        g.setdefault(ci, ([], []))
        g[ci][0].append(l); g[ci][1].append(pd)
    return g


def world_violations(n=200):
    """How often the realistic world breaks Assumptions 1 and 3."""
    moved, by, multi, mixed, occ = 0, np.zeros((2, 3)), 0, 0, 0
    tot = 0
    for seed in range(n):
        P = Params(); tr = Truth(P, seed)
        for e in range(P.n_epochs):
            cells = {}
            for t in range(e * P.M, (e + 1) * P.M + 1):
                for tid, r, c, s, k in tr.steps[t]:
                    cells.setdefault((int(tid), int(s)), set()).add(int(fine_to_coarse(P, r, c)[0]))
            for (tid, s), cs in cells.items():
                tot += 1; by[1, s - 1] += 1
                if len(cs) > 1:
                    moved += 1; by[0, s - 1] += 1
            a = tr.steps[e * P.M + P.M // 2]
            if len(a):
                ci, _ = fine_to_coarse(P, a[:, 1], a[:, 2])
                for c in np.unique(ci):
                    m = ci == c; occ += 1
                    multi += m.sum() > 1
                    mixed += len(set(a[m, 3])) > 1
    return dict(moved=moved / tot, by_class=by[0] / by[1], multi=multi / occ, mixed=mixed / occ)
