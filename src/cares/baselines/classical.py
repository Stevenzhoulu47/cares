"""Shallow and forecasting baselines."""
from __future__ import annotations

import numpy as np

from ..forecasting import FARX
from .base import BaseDetector

__all__ = ["IsolationForestDetector", "ECODDetector", "PCADetector", "FARXResidualDetector"]


class IsolationForestDetector(BaseDetector):
    """Isolation Forest (Liu et al., ICDM 2008) on individual time steps."""

    name = "IForest"

    def __init__(self, n_estimators: int = 100, max_samples: int = 2048, random_state: int = 0):
        self.n_estimators, self.max_samples, self.random_state = n_estimators, max_samples, random_state

    def fit(self, X, mask=None):
        from sklearn.ensemble import IsolationForest
        X = np.asarray(X, float)
        X = X if mask is None else X[mask]
        self.model_ = IsolationForest(n_estimators=self.n_estimators, max_samples=min(self.max_samples, len(X)),
                                      random_state=self.random_state).fit(X)
        return self

    def score(self, X, context=None):
        self.dim_scores_ = None
        return -self.model_.score_samples(np.asarray(X, float))


class ECODDetector(BaseDetector):
    """ECOD (Li et al., TKDE 2023); per-KPI scores are empirical two-sided tail log-probabilities.

    Requires ``pyod``.
    """

    name = "ECOD"

    def fit(self, X, mask=None):
        from pyod.models.ecod import ECOD
        X = np.asarray(X, float)
        X = X if mask is None else X[mask]
        self._sorted = np.sort(X, 0)
        self.model_ = ECOD().fit(X)
        return self

    def score(self, X, context=None):
        X = np.asarray(X, float)
        s = self.model_.decision_function(X)
        srt, n = self._sorted, self._sorted.shape[0]
        left = np.stack([np.searchsorted(srt[:, j], X[:, j], side='right') for j in range(X.shape[1])], 1) / (n + 1)
        right = 1 - np.stack([np.searchsorted(srt[:, j], X[:, j], side='left') for j in range(X.shape[1])], 1) / (n + 1)
        self.dim_scores_ = -np.log(np.clip(np.minimum(left, right), 1e-6, 1))
        return s


class PCADetector(BaseDetector):
    """Subspace method (Lakhina et al., SIGCOMM 2004): squared prediction error outside the principal
    subspace that explains ``variance`` of the standardised training data."""

    name = "PCA"

    def __init__(self, variance: float = 0.95):
        self.variance = variance

    def fit(self, X, mask=None):
        X = np.asarray(X, float)
        X = X if mask is None else X[mask]
        self.mean_, self.scale_ = X.mean(0), X.std(0)
        self.scale_[self.scale_ < 1e-8] = 1
        Z = (X - self.mean_) / self.scale_
        _, S, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        ev = S ** 2 / np.sum(S ** 2)
        k = int(np.searchsorted(np.cumsum(ev), self.variance) + 1)
        self.components_ = Vt[:k].T
        return self

    def score(self, X, context=None):
        Z = (np.asarray(X, float) - self.mean_) / self.scale_
        R = Z - (Z @ self.components_) @ self.components_.T
        self.dim_scores_ = R ** 2
        return (R ** 2).sum(1)


class FARXResidualDetector(BaseDetector):
    """FARX forecaster scored by the root mean square of robustly standardised residuals."""

    name = "FARX-L2"

    def __init__(self, **farx_params):
        self.farx_params = farx_params

    def fit(self, X, mask=None):
        X = np.asarray(X, float)
        self.forecaster_ = FARX(**self.farx_params).fit(X, mask)
        P0 = self.forecaster_.order_
        R = self.forecaster_.residuals(X)[P0:]
        if mask is not None:
            R = R[np.asarray(mask, bool)[P0:]]
        self.sigma_ = np.median(np.abs(R), 0) * 1.4826 + 1e-3
        self._store_context(X)
        return self

    def score(self, X, context=None):
        P0 = self.forecaster_.order_
        Xa = np.concatenate([self._context(context)[-P0:], np.asarray(X, float)], 0)
        R = self.forecaster_.residuals(Xa)[P0:] / self.sigma_
        self.dim_scores_ = R ** 2
        return np.sqrt((R ** 2).mean(1))
