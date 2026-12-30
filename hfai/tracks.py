"""Track-level fusion for the references TRK-A and TRK.

Every UAV detection carries the identity of its contact (no association errors,
as for a multiple-hypothesis tracker that never errs).  Each track fuses its labels
with an exact hidden Markov model of one contact over (category, mode), and the
ship receives, once per epoch, the evidence of the new labels for the cell where
the contact was detected.  Non-detections are not used, because a track exists only
for detected contacts.  TRK additionally knows the current cell of every tracked
contact and writes the track's category posterior into that cell.
"""
import numpy as np
from scipy.special import logsumexp
from .core import NK, NS, CONF


class TrackFusion:
    def __init__(self, P, psi, nu):
        self.P, self.nu = P, nu
        self.set_psi(psi)
        self.a = {}        # id -> normalised forward message over (3, NK)
        self.logz = {}     # id -> log evidence of all labels under each category (3,)
        self.mark = {}     # id -> log evidence at the end of the previous epoch
        self.cell = {}     # id -> coarse cell of the latest detection
        self.new = {}      # id -> (cell, sum of log P_D, number of detections) in this epoch

    def set_psi(self, psi):
        self.psi = np.array(psi, float)                                   # (NK, 3)
        self.T = (1 - self.nu) * np.eye(NK)[None] + self.nu * self.psi.T[:, None, :]   # (3, k, k')

    def step(self):
        """Mode dynamics of one UAV step for every track."""
        for i, a in self.a.items():
            self.a[i] = np.einsum("sk,skj->sj", a, self.T)

    def detect(self, tid, ci, label, pd):
        if tid not in self.a:
            self.a[tid] = self.psi.T.copy()
            self.logz[tid] = np.zeros(3)
            self.mark[tid] = np.zeros(3)
        a = self.a[tid] * CONF[:, label - 1][None, :]
        z = a.sum(1)
        self.a[tid] = a / z[:, None]
        self.logz[tid] = self.logz[tid] + np.log(z)
        self.cell[tid] = ci
        c, lp, n = self.new.get(tid, (ci, 0.0, 0))
        self.new[tid] = (ci, lp + np.log(pd), n + 1)

    def messages(self):
        """Per-cell log-likelihood vectors over s in {0,..,3} for the epoch's detections."""
        out = {}
        pfa = self.P.pfa / NK
        for tid, (ci, lp, n) in self.new.items():
            m = np.empty(NS)
            m[0] = n * np.log(pfa)
            m[1:] = lp + self.logz[tid] - self.mark[tid]
            out[ci] = out.get(ci, np.zeros(NS)) + m
            self.mark[tid] = self.logz[tid].copy()
        self.new = {}
        return out

    def posterior(self, tid, prior):
        lw = np.log(np.maximum(prior, 1e-300)) + self.logz[tid]
        return np.exp(lw - logsumexp(lw))
