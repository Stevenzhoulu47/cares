"""Adaptive alarm thresholds for arbitrary anomaly scores."""
from __future__ import annotations

import numpy as np

__all__ = ["SPOT", "spot_alarms", "ndt_alarms", "quantile_threshold"]


def quantile_threshold(validation_scores, alpha: float) -> float:
    """``1 - alpha`` quantile of scores observed on normal validation data."""
    return float(np.quantile(np.asarray(validation_scores, float), 1 - alpha))


class SPOT:
    """Streaming peaks-over-threshold (Siffer et al., KDD 2017).

    A generalised Pareto tail is fitted to the exceedances of the ``level`` quantile of the initial
    scores and refitted every ``refit_every`` new peaks. A score is an alarm when it exceeds the
    quantile of risk ``q``; alarms are not used to update the tail.
    """

    def __init__(self, q: float = 0.005, level: float = 0.98, refit_every: int = 20):
        self.q, self.level, self.refit_every = q, level, refit_every

    @staticmethod
    def _fit_gpd(peaks):
        pk = np.asarray(peaks)
        m, v = pk.mean(), pk.var()
        if v <= 0 or m <= 0:
            return 0.0, max(m, 1e-12)
        xi = float(np.clip(0.5 * (1 - m * m / v), -0.5, 0.5))
        return xi, max(m * (1 - xi), 1e-12)

    def _quantile(self):
        r = self.q * self.n_ / max(len(self.peaks_), 1)
        if abs(self.xi_) < 1e-6:
            return self.t_ - self.sigma_ * np.log(r)
        return self.t_ + self.sigma_ / self.xi_ * (r ** (-self.xi_) - 1)

    def fit(self, init_scores):
        init = np.asarray(init_scores, float)
        self.t_ = np.quantile(init, self.level)
        self.peaks_ = list(init[init > self.t_] - self.t_)
        self.n_ = len(init)
        self.xi_, self.sigma_ = self._fit_gpd(self.peaks_)
        self.z_ = self._quantile()
        return self

    def update(self, x: float) -> bool:
        """Process one score; returns ``True`` for an alarm."""
        if x > self.z_:
            return True
        self.n_ += 1
        if x > self.t_:
            self.peaks_.append(x - self.t_)
            if len(self.peaks_) % self.refit_every == 0:
                self.xi_, self.sigma_ = self._fit_gpd(self.peaks_)
                self.z_ = self._quantile()
        return False


def spot_alarms(init_scores, stream, q: float = 0.005, level: float = 0.98, refit_every: int = 20):
    """Alarms of :class:`SPOT` initialised on ``init_scores`` and run over ``stream``."""
    det = SPOT(q, level, refit_every).fit(init_scores)
    return np.array([det.update(x) for x in np.asarray(stream, float)], dtype=bool)


def ndt_alarms(smoothed_errors, window: int = 2000, zs=np.arange(2.5, 12.5, 0.5)):
    """Non-parametric dynamic thresholds of Hundman et al. (KDD 2018), applied per window."""
    es = np.asarray(smoothed_errors, float)
    alarms = np.zeros(len(es), bool)
    for st in range(0, len(es), window):
        e = es[st:st + window]
        mu, sd = e.mean(), e.std() + 1e-12
        best, best_eps = -np.inf, None
        for z in zs:
            eps = mu + z * sd
            below = e[e < eps]
            above = e >= eps
            if above.sum() == 0:
                continue
            dmu = (mu - below.mean()) / mu
            dsd = (sd - below.std()) / sd
            nseq = (np.diff(np.concatenate([[0], above.astype(int), [0]])) == 1).sum()
            val = (dmu + dsd) / (above.sum() + nseq ** 2)
            if val > best:
                best, best_eps = val, eps
        if best_eps is not None:
            alarms[st:st + window] = e >= best_eps
    return alarms
