"""Numerical helpers shared across modules."""
from __future__ import annotations

import numpy as np


def as_2d_float(X, name: str = "X"):
    """Convert an array-like or DataFrame into a finite 2-D float64 array.

    Returns
    -------
    array : ndarray of shape (T, D)
    columns : list of str or None
        Column names when ``X`` is a DataFrame.
    """
    columns = None
    if hasattr(X, "columns") and hasattr(X, "to_numpy"):
        columns = [str(c) for c in X.columns]
        X = X.to_numpy()
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError(f"{name} must be 2-D (time x KPI), got shape {X.shape}")
    if not np.isfinite(X).all():
        raise ValueError(f"{name} contains NaN or infinite values; impute them before fitting or scoring")
    return X, columns


def dilate(mask, q: int):
    """Boolean dilation of ``mask`` by ``q`` steps on both sides (length preserving)."""
    mask = np.asarray(mask, bool)
    if q <= 0 or not mask.any():
        return mask.copy()
    cs = np.concatenate([[0], np.cumsum(mask)])
    n = len(mask)
    lo = np.clip(np.arange(n) - q, 0, n)
    hi = np.clip(np.arange(n) + q + 1, 0, n)
    return (cs[hi] - cs[lo]) > 0


def segments(y):
    """Start (inclusive) and end (exclusive) indices of the runs of ones in a binary vector."""
    y = np.asarray(y).astype(int)
    d = np.diff(np.concatenate([[0], y, [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


class MinMaxScaler:
    """Per-feature min-max scaling fitted on training data (constant features are left unscaled)."""

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.min_ = X.min(0)
        rng = X.max(0) - self.min_
        rng[rng < 1e-9] = 1.0
        self.range_ = rng
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=np.float64) - self.min_) / self.range_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def minmax_scale(train, test):
    """Scale ``train`` and ``test`` with the min-max statistics of ``train``."""
    sc = MinMaxScaler().fit(train)
    return sc.transform(train), sc.transform(test)
