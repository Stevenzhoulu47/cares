"""Volatility-adaptive rolling conformal alarm."""
from __future__ import annotations

import bisect
from collections import deque

import numpy as np
from scipy.signal import lfilter

from ..forecasting import FARX
from .base import BaseDetector

__all__ = ["VACFFDetector"]


class VACFFDetector(BaseDetector):
    """Volatility-adaptive conformal alarm built on the FARX forecaster.

    Transfers the volatility-adaptive conformal calibration of VAC-FF (Chen et al., IEEE Access 2026)
    to alarming. Residual volatility of every KPI is estimated at several scales (rolling root mean
    squares over ``windows`` and an EWMA with decay ``ewma``) and the scales are combined with adaptive
    weights proportional to the inverse of an exponentially averaged QLIKE loss. The normalised
    residuals are aggregated into one non-conformity score per step, which is ranked against a rolling
    window of the ``window_size`` most recent scores. ``pvalues_`` holds the rolling conformal p-values
    after :meth:`score`; :meth:`alarms` thresholds them at ``alpha``.

    The detector uses its own temporal split: the forecaster is fitted on the first ``fit_frac`` of the
    training series and the remainder initialises the rolling window. Scoring always continues from
    the training series, so ``context`` is not used.
    """

    name = "VAC-FF-Alarm"

    def __init__(self, lags=16, factors=8, factor_lags=4, ridge=1.0, fit_frac=0.6, windows=(30, 120, 480),
                 ewma=0.94, loss_decay=0.99, window_size=4000, min_support=20, alpha=0.005):
        self.lags, self.factors, self.factor_lags, self.ridge = lags, factors, factor_lags, ridge
        self.fit_frac, self.windows, self.ewma, self.loss_decay = fit_frac, windows, ewma, loss_decay
        self.window_size, self.min_support, self.alpha = window_size, min_support, alpha

    def fit(self, X, mask=None):
        X = np.asarray(X, float)
        self.n_fit_ = int(len(X) * self.fit_frac)
        self._train, self._mask = X, mask
        mf = None if mask is None else mask[:self.n_fit_]
        self.forecaster_ = FARX(self.lags, self.factors, self.factor_lags, self.ridge).fit(X[:self.n_fit_], mf)
        P0 = self.forecaster_.order_
        Rf = self.forecaster_.residuals(X[:self.n_fit_])[P0:]
        if mask is not None:
            Rf = Rf[mask[P0:self.n_fit_]]
        self.sigma0_ = np.median(np.abs(Rf), 0) * 1.4826 + 1e-3
        Rc = self.forecaster_.residuals(X)[self.n_fit_:]
        n_unique = np.array([len(np.unique(np.round(Rc[:, j], 10))) for j in range(Rc.shape[1])])
        self.active_ = n_unique >= self.min_support
        if not self.active_.any():
            self.active_[:] = True
        return self

    def volatility(self, R):
        """Adaptive multi-scale volatility of the residual matrix ``R`` (causal)."""
        T, D = R.shape
        r2 = R ** 2
        eps = 1e-8
        cs = np.concatenate([np.zeros((1, D)), np.cumsum(r2, 0)], 0)
        idx = np.arange(T)
        ests = []
        for w in self.windows:
            lo = np.maximum(idx - w, 0)
            m = (cs[idx] - cs[lo]) / np.maximum((idx - lo)[:, None], 1)
            m[idx == 0] = self.sigma0_ ** 2
            ests.append(np.sqrt(np.maximum(m, eps)))
        a = self.ewma
        v = lfilter([1 - a], [1, -a], r2, axis=0, zi=(a * self.sigma0_ ** 2)[None])[0]
        v = np.concatenate([self.sigma0_[None] ** 2, v[:-1]], 0)
        ests.append(np.sqrt(np.maximum(v, eps)))
        S = np.stack(ests, 0)
        q = (r2[None] + eps) / (S ** 2 + eps)
        ql = q - np.log(q) - 1
        b = self.loss_decay
        Lb = lfilter([1 - b], [1, -b], ql, axis=1, zi=np.ones((len(ests), 1, D)) * b)[0]
        Lb = np.concatenate([np.ones((len(ests), 1, D)), Lb[:, :-1]], 1)
        W = 1.0 / np.maximum(Lb, 1e-6)
        W /= W.sum(0, keepdims=True)
        return np.maximum((W * S).sum(0), 0.5 * self.sigma0_)

    def score(self, X, context=None):
        X = np.asarray(X, float)
        n_ctx = len(self._train)
        R = self.forecaster_.residuals(np.concatenate([self._train, X], 0))
        R[:self.forecaster_.order_] = 0.0
        Z = R / self.volatility(R)
        s = np.sqrt(np.mean(Z[:, self.active_] ** 2, 1))
        cal = s[self.n_fit_:n_ctx]
        if self._mask is not None:
            cal = cal[self._mask[self.n_fit_:n_ctx]]
        cal = list(cal[-self.window_size:])
        buf, srt = deque(cal), sorted(cal)
        st = s[n_ctx:]
        p = np.empty(len(st))
        for i, v in enumerate(st):
            n = len(srt)
            p[i] = (n - bisect.bisect_left(srt, v) + 1) / (n + 1)
            bisect.insort(srt, v)
            buf.append(v)
            if len(buf) > self.window_size:
                del srt[bisect.bisect_left(srt, buf.popleft())]
        self.pvalues_ = p
        dim = Z[n_ctx:] ** 2
        dim[:, ~self.active_] = 0.0
        self.dim_scores_ = dim
        return st

    def alarms(self, alpha=None):
        """Alarms of the last :meth:`score` call: rolling conformal p-value at most ``alpha``."""
        return self.pvalues_ <= (self.alpha if alpha is None else alpha)
