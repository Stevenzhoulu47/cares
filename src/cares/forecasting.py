"""Factor-augmented ridge autoregression (FARX)."""
from __future__ import annotations

import numpy as np

__all__ = ["FARX", "lag_tensor"]


def lag_tensor(X, L: int):
    """Lagged copies of ``X``.

    Returns an array of shape (T - L, D, L) whose entry ``[t, j, l-1]`` is ``X[t + L - l, j]``,
    i.e. lag ``l`` of KPI ``j`` for the target row ``t + L``.
    """
    T, D = X.shape
    out = np.empty((T - L, D, L), dtype=np.float64)
    for l in range(1, L + 1):
        out[:, :, l - 1] = X[L - l:T - l]
    return out


class FARX:
    """One-step forecaster combining KPI-specific lags with a few common factors.

    For every KPI ``j``::

        x[t, j] = sum_l a[j, l] x[t-l, j] + sum_l b[j, l]' f[t-l] + c[j],   f[t] = U_k' x[t]

    where ``U_k`` holds the ``k`` leading principal directions of the standardised training data.
    Every KPI has its own coefficients; all ridge regressions are solved jointly in closed form, so
    training is linear in the number of KPIs.

    Parameters
    ----------
    lags : int
        Number of own lags ``L``.
    factors : int
        Number of principal factors ``k``.
    factor_lags : int
        Number of factor lags ``L_f``.
    ridge : float
        Ridge penalty ``lambda`` (the intercept is not penalised).
    use_factors : bool
        Disable to obtain a purely univariate ridge AR model per KPI.
    """

    def __init__(self, lags: int = 16, factors: int = 8, factor_lags: int = 4, ridge: float = 1.0,
                 use_factors: bool = True):
        self.lags = lags
        self.factors = factors
        self.factor_lags = factor_lags
        self.ridge = ridge
        self.use_factors = use_factors

    @property
    def order_(self) -> int:
        """Number of leading rows needed before the first forecast."""
        return max(self.lags, self.factor_lags)

    def _standardise(self, X):
        return (X - self.mean_) / self.scale_

    def _design(self, Z):
        L, Lf, P = self.lags, self.factor_lags, self.order_
        own = lag_tensor(Z, L)[P - L:]
        n = own.shape[0]
        if self.use_factors:
            F = Z @ self.loadings_
            fac = lag_tensor(F, Lf)[P - Lf:].reshape(n, -1)
            fac = np.concatenate([fac, np.ones((n, 1))], 1)
        else:
            fac = np.ones((n, 1))
        return own, fac

    def fit(self, X, mask=None):
        """Fit on ``X`` of shape (T, D).

        ``mask`` is an optional boolean vector of length T; time steps with ``False`` are not used
        as regression targets (for example known incident periods).
        """
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(0)
        self.scale_ = X.std(0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        Z = self._standardise(X)
        T, D = Z.shape
        L, P = self.lags, self.order_
        if T <= P + 1:
            raise ValueError(f"FARX needs more than {P + 1} training rows, got {T}")
        if self.use_factors:
            k = min(self.factors, D)
            C = np.cov(Z.T) if D > 1 else np.ones((1, 1))
            _, V = np.linalg.eigh(C)
            self.loadings_ = V[:, ::-1][:, :k]
        own, fac = self._design(Z)
        y = Z[P:]
        if mask is not None:
            m = np.asarray(mask, bool)[P:]
            own, y, fac = own[m], y[m], fac[m]
        q = fac.shape[1]
        G = np.zeros((D, L + q, L + q))
        G_of = np.einsum('ndl,nq->dlq', own, fac)
        G[:, :L, :L] = np.einsum('ndl,ndm->dlm', own, own)
        G[:, :L, L:] = G_of
        G[:, L:, :L] = np.transpose(G_of, (0, 2, 1))
        G[:, L:, L:] = (fac.T @ fac)[None]
        reg = self.ridge * np.eye(L + q)
        reg[-1, -1] = 1e-6
        G += reg[None]
        b = np.concatenate([np.einsum('ndl,nd->dl', own, y), y.T @ fac], 1)
        self.coef_ = np.linalg.solve(G, b[..., None])[..., 0]
        return self

    def predict(self, X):
        """One-step forecasts for rows ``order_ .. T-1`` of ``X``, in original units."""
        Z = self._standardise(np.asarray(X, dtype=np.float64))
        own, fac = self._design(Z)
        L = self.lags
        pred = np.einsum('ndl,dl->nd', own, self.coef_[:, :L]) + fac @ self.coef_[:, L:].T
        return pred * self.scale_ + self.mean_

    def residuals(self, X):
        """Standardised one-step residuals aligned with ``X`` (the first ``order_`` rows are zero)."""
        X = np.asarray(X, dtype=np.float64)
        R = np.zeros_like(X)
        R[self.order_:] = (X[self.order_:] - self.predict(X)) / self.scale_
        return R
