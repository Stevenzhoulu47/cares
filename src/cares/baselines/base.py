"""Common interface of baseline detectors."""
from __future__ import annotations

import numpy as np

__all__ = ["BaseDetector", "causal_windows"]


def causal_windows(X, K: int):
    """Windows of length ``K`` ending at every row of ``X``; the first rows are padded by repetition.

    Returns an array of shape (T, K, D).
    """
    Xp = np.concatenate([np.repeat(X[:1], K - 1, 0), X], 0)
    return Xp[np.arange(X.shape[0])[:, None] + np.arange(K)[None]]


class BaseDetector:
    """Detectors return one anomaly score per time step (larger is more anomalous).

    ``fit(X, mask=None)`` trains on normal data; ``mask`` marks usable time steps.
    ``score(X, context=None)`` scores ``X``; ``context`` holds the observations preceding ``X``
    and defaults to the training series. After scoring, ``dim_scores_`` contains per-KPI scores of
    shape (T, D) when the detector provides them (``None`` otherwise).
    """

    name = "base"
    dim_scores_ = None

    def fit(self, X, mask=None):
        raise NotImplementedError

    def score(self, X, context=None):
        raise NotImplementedError

    def _store_context(self, X):
        self._train = np.asarray(X, dtype=np.float64)

    def _context(self, context):
        return self._train if context is None else np.asarray(context, dtype=np.float64)

    def __repr__(self):
        return f"{type(self).__name__}()"
