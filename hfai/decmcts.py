"""Decentralised Monte Carlo tree search (Dec-MCTS, Best et al., IJRR 2019) on the
HFAI tasking and reward.

Each UAV searches sequences of `depth` moves with UCT.  The value of a sequence is
the discounted sum of the HFAI step reward (ship-relevant information minus the
guidance and energy costs), with every planned footprint conditioning the planning
belief on no detection, as in the sequential commitment of HFAI.  In each of
`rounds` communication rounds every UAV replans against the best sequences that
the other UAVs announced in the previous round, and it then executes the first
move of its best sequence.
"""
import numpy as np
from . import sim as S


def _seq_value(P, bank, wk0, pos, seq, task, qS, psi, rho, cfg, gamma):
    wk, v, rc = dict(wk0), 0.0, pos
    for h, m in enumerate(seq):
        rc = (rc[0] + m[0], rc[1] + m[1])
        r = S._fp_value(P, bank, wk, qS, psi, rho, rc, cfg)
        r -= cfg["kg"] * S.d_task(P, rc, task) + .004 * S.STEP_E[S.move_kind(m)]
        v += gamma ** h * r
        S._commit(P, bank, wk, rc)
    return v


def _legal(P, rc):
    return [m for m in S.MOVES if 0 <= rc[0] + m[0] < P.G and 0 <= rc[1] + m[1] < P.G]


def plan_uav(P, bank, wk0, pos, task, qS, psi, rho, cfg, rng, depth=3, iters=40, gamma=.9, c_uct=.5):
    """UCT over move sequences; returns the best sequence (list of moves)."""
    N, Q, kids = {(): 0}, {(): 0.0}, {}
    for _ in range(iters):
        node, rc = (), pos
        while len(node) < depth:
            if node not in kids:
                kids[node] = _legal(P, rc)
            untried = [m for m in kids[node] if node + (m,) not in N]
            if untried:
                m = untried[rng.integers(len(untried))]
                node = node + (m,); rc = (rc[0] + m[0], rc[1] + m[1])
                N[node], Q[node] = 0, 0.0
                break
            lnN = np.log(max(N[node], 1))
            m = max(kids[node], key=lambda a: Q[node + (a,)] / max(N[node + (a,)], 1)
                    + c_uct * np.sqrt(lnN / max(N[node + (a,)], 1)))
            node = node + (m,); rc = (rc[0] + m[0], rc[1] + m[1])
        seq = list(node)
        while len(seq) < depth:                      # random rollout to full depth
            opts = _legal(P, rc)
            m = opts[rng.integers(len(opts))]
            seq.append(m); rc = (rc[0] + m[0], rc[1] + m[1])
        v = _seq_value(P, bank, wk0, pos, seq, task, qS, psi, rho, cfg, gamma)
        for i in range(len(node) + 1):
            k = node[:i]
            N[k] += 1; Q[k] += v
    best, bv = None, -np.inf
    for m in kids.get((), []):
        k = (m,)
        if N.get(k, 0) and Q[k] / N[k] > bv:
            bv, best = Q[k] / N[k], k
    node = best if best is not None else (S.MOVES[0],)
    while len(node) < depth and node in kids:          # most visited continuation
        cand = [node + (a,) for a in kids[node] if N.get(node + (a,), 0)]
        if not cand:
            break
        node = max(cand, key=lambda k: N[k])
    seq = list(node)
    rc = pos
    for m in seq:
        rc = (rc[0] + m[0], rc[1] + m[1])
    while len(seq) < depth:
        seq.append((0, 0))
    return seq


def plan(P, bank, positions, tasks, qS, psi, rho, cfg, rng, rounds=2, **kw):
    """Dec-MCTS over all UAVs; returns the next fine position of every UAV."""
    n = len(positions)
    plans = [None] * n
    for _ in range(rounds):
        new = []
        for u in range(n):
            wk = {}
            for v in range(n):
                if v != u and plans[v] is not None:
                    rc = positions[v]
                    for m in plans[v]:
                        rc = (rc[0] + m[0], rc[1] + m[1])
                        S._commit(P, bank, wk, rc)
            new.append(plan_uav(P, bank, wk, positions[u], tasks[u], qS, psi, rho, cfg, rng, **kw))
        plans = new
    return [(positions[u][0] + plans[u][0][0], positions[u][1] + plans[u][0][1]) for u in range(n)]
