"""Per-channel conformal p-values with a generalised Pareto tail."""
from __future__ import annotations

import numpy as np

__all__ = ["ConformalCalibrator"]


class ConformalCalibrator:
    """Randomised conformal p-values for several channels at once.

    Each column of the calibration matrix holds the non-conformity scores of one channel (a KPI or
    the global residual-energy channel) observed under normal operation. For a new score ``s`` the
    p-value is ``(#{cal > s} + U (#{cal = s} + 1)) / (n + 1)`` with ``U ~ Uniform(0, 1)``, which is
    exactly uniform when calibration and test scores are exchangeable.

    For channels listed in ``evt_columns`` the upper tail is extrapolated with a generalised Pareto
    distribution fitted by the method of moments to the top ``tail`` fraction of the buffer:

    * ``evt_mode='tail'``: scores above the tail threshold ``u`` receive
      ``(m + 1) / (n + 1) * (1 + xi (s - u) / sigma) ** (-1 / xi)``;
    * ``evt_mode='beyond'``: exact conformal p-values inside the calibration support and the
      Pareto extrapolation only beyond the largest calibration score.

    Parameters
    ----------
    scores : ndarray of shape (n, C)
        Initial calibration scores.
    max_size : int, optional
        Capacity of the FIFO buffer used by :meth:`update` (defaults to ``n``).
    rng : numpy.random.Generator, optional
        Source of the tie-breaking randomisation.
    evt : bool
        Enable the Pareto tail.
    tail : float
        Fraction of the buffer used to fit the tail (at least 10 points).
    evt_mode : {'tail', 'beyond'}
    evt_columns : array of bool of shape (C,), optional
        Channels that use the Pareto tail (all channels when omitted).
    """

    def __init__(self, scores, max_size=None, rng=None, evt=True, tail=0.05, evt_mode='tail', evt_columns=None):
        scores = np.asarray(scores, dtype=np.float64)
        self.max_size = max_size or scores.shape[0]
        self.buffer = scores[-self.max_size:].copy()
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.evt = evt
        self.tail = tail
        self.evt_mode = evt_mode
        self.evt_columns = None if evt_columns is None else np.asarray(evt_columns, bool)
        self._refresh()

    @property
    def n(self) -> int:
        return self.sorted_.shape[0]

    def _refresh(self):
        self.sorted_ = np.sort(self.buffer, axis=0)
        if not self.evt:
            return
        n = self.n
        k = max(int(self.tail * n), 10)
        self.k_ = k
        self.u_ = self.sorted_[n - k - 1]
        exc = self.sorted_[n - k:] - self.u_[None]
        m = exc.mean(0)
        v = exc.var(0)
        ok = (m > 1e-12) & (v > 1e-18)
        xi = np.where(ok, 0.5 * (1 - m ** 2 / np.maximum(v, 1e-18)), 0.0)
        xi = np.clip(xi, 0.0, 0.5)
        sig = np.where(ok, m * (1 - xi), 1.0)
        self.xi_ = xi
        self.sigma_ = np.maximum(sig, 1e-12)
        self.tail_ok_ = ok if self.evt_columns is None else ok & self.evt_columns

    def _survival(self, j, y):
        xi = self.xi_[j]
        return np.exp(-y) if xi < 1e-6 else (1 + xi * y) ** (-1.0 / xi)

    def pvalues(self, S):
        """Conformal p-values for the score matrix ``S`` of shape (T, C)."""
        S = np.asarray(S, dtype=np.float64)
        T, C = S.shape
        n = self.n
        P = np.empty((T, C))
        u = self.rng.random((T, C))
        for j in range(C):
            col = self.sorted_[:, j]
            gt = n - np.searchsorted(col, S[:, j], side='right')
            ge = n - np.searchsorted(col, S[:, j], side='left')
            P[:, j] = (gt + u[:, j] * (ge - gt + 1)) / (n + 1)
            if not (self.evt and self.tail_ok_[j]):
                continue
            if self.evt_mode == 'beyond':
                smax = col[-1]
                ex = S[:, j] > smax
                if ex.any():
                    ref = self._survival(j, (smax - self.u_[j]) / self.sigma_[j])
                    P[ex, j] = (1.0 / (n + 1)) * self._survival(j, (S[ex, j] - self.u_[j]) / self.sigma_[j]) / max(ref, 1e-300)
            else:
                ex = S[:, j] > self.u_[j]
                if ex.any():
                    P[ex, j] = (self.k_ + 1) / (n + 1) * self._survival(j, (S[ex, j] - self.u_[j]) / self.sigma_[j])
        return np.clip(P, 1e-300, 1.0)

    def update(self, S_new):
        """Append new reference scores and keep the most recent ``max_size`` rows."""
        S_new = np.asarray(S_new, dtype=np.float64)
        if S_new.shape[0] == 0:
            return
        self.buffer = np.concatenate([self.buffer, S_new], 0)[-self.max_size:]
        self._refresh()
