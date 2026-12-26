"""The CARES risk scorer."""
from __future__ import annotations

import copy
import pickle
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np
from scipy.stats import norm

from ._utils import as_2d_float, dilate, segments
from .attribution import rank_groups, top_kpis
from .calibration import ConformalCalibrator
from .config import CARESConfig
from .forecasting import FARX
from .fusion import (bonferroni_combine, brown_fisher, cauchy_combine, fisher_combine, hmp_combine,
                     stouffer_combine)
from .temporal import mixture_calibrator, power_calibrator, scan_risk, scan_statistics

__all__ = ["CARES", "RiskResult"]


@dataclass
class RiskResult:
    """Output of :meth:`CARES.score` with ``return_details=True``.

    Attributes
    ----------
    risk : ndarray (T,)
        Risk score; ``-log10`` of the fused p-value for the instantaneous risk.
    alarms : ndarray of bool (T,)
        ``risk >= threshold``.
    pvalue : ndarray (T,)
        Fused p-value before temporal aggregation.
    kpi_evidence : ndarray (T, D)
        Per-KPI evidence ``-log10 p_{t,j}``.
    residuals : ndarray (T, D)
        Standardised one-step forecast residuals.
    threshold : float
        Alarm threshold on ``risk``.
    active : ndarray of bool (D,)
        KPIs with a usable calibration distribution.
    columns : list of str or None
        KPI names.
    """

    risk: np.ndarray
    alarms: np.ndarray
    pvalue: np.ndarray
    kpi_evidence: np.ndarray
    residuals: np.ndarray
    threshold: float
    active: np.ndarray
    columns: Optional[List[str]] = None

    def episodes(self, merge_gap: int = 0):
        """Alarm episodes as ``(start, end)`` index pairs (end exclusive).

        Episodes separated by at most ``merge_gap`` quiet steps are merged into one incident.
        """
        eps = [(int(s), int(e)) for s, e in segments(self.alarms)]
        if merge_gap <= 0 or not eps:
            return eps
        merged = [list(eps[0])]
        for s, e in eps[1:]:
            if s - merged[-1][1] <= merge_gap:
                merged[-1][1] = e
            else:
                merged.append([s, e])
        return [tuple(x) for x in merged]

    def explain(self, start: int, end: Optional[int] = None, top_k: int = 5):
        """KPIs with the largest mean evidence over ``[start, end)``."""
        return top_kpis(self.kpi_evidence, start, end, top_k=top_k, active=self.active, columns=self.columns)

    def localise(self, groups: Sequence, start: int, end: Optional[int] = None):
        """Rank groups of KPIs (for example network devices) by their strongest KPI over ``[start, end)``."""
        return rank_groups(self.kpi_evidence, groups, start, end, active=self.active)

    def to_frame(self, index=None):
        """Risk, fused p-value and alarm flag as a pandas DataFrame."""
        import pandas as pd
        return pd.DataFrame({"risk": self.risk, "pvalue": self.pvalue, "alarm": self.alarms}, index=index)


class CARES:
    """Conformal adaptive risk estimation for multivariate telemetry.

    The detector forecasts every KPI one step ahead, turns the normalised residuals into per-KPI
    conformal p-values (local evidence) and into an extreme-value-extended conformal p-value of the
    residual energy (global evidence), and fuses both with the Cauchy combination rule. The risk
    ``-log10 p`` is compared with a threshold that realises the false-alarm budget ``alpha`` on
    held-out normal data. During scoring, calibration buffers are refreshed with low-risk observations
    that are far from any alarm.

    Parameters
    ----------
    config : CARESConfig, optional
        Hyper-parameters. Keyword arguments override individual fields.

    Examples
    --------
    >>> from cares import CARES
    >>> model = CARES(alpha=0.005).fit(X_train)
    >>> result = model.score(X_test, return_details=True)
    >>> result.episodes()[:3]
    """

    def __init__(self, config: Optional[CARESConfig] = None, **overrides):
        cfg = config if config is not None else CARESConfig()
        if overrides:
            cfg = cfg.replace(**overrides)
        self.config = cfg.validate()
        self.is_fitted_ = False

    def __repr__(self):
        changed = {k: v for k, v in self.config.to_dict().items() if CARESConfig().to_dict()[k] != v}
        args = ", ".join(f"{k}={v!r}" for k, v in changed.items())
        return f"CARES({args})"

    # ------------------------------------------------------------------ internals
    def _scale_path(self, R, state):
        """Winsorised EWMA of absolute residuals; returns per-row scales and the final state."""
        if not self.config.local_scale:
            return np.broadcast_to(self.sigma0_, R.shape), state
        a = self.config.ewma
        sc = np.empty_like(R)
        cur = state.copy()
        absR = np.abs(R)
        for i in range(R.shape[0]):
            sc[i] = cur
            cur = (1 - a) * cur + a * np.minimum(absR[i], 2.0 * cur)
        return np.maximum(sc, 0.5 * self.sigma0_), cur

    def _global_score(self, Z):
        Za = np.clip(Z[:, self.active_], -1e6, 1e6)
        if self.config.global_channel == "mahalanobis":
            return np.sqrt(np.einsum('ti,ij,tj->t', Za, self._precision, Za) / Za.shape[1])
        return np.sqrt(np.mean(Za ** 2, 1))

    def _scores(self, R, state):
        sc, new_state = self._scale_path(R, state)
        S = np.abs(R) / sc
        if self.config.global_channel:
            S = np.concatenate([S, self._global_score(R / sc)[:, None]], 1)
        return S, new_state

    def _pvalues(self, S, cal):
        if self.config.conformal:
            return cal.pvalues(S)
        return np.clip(2 * norm.sf(S), 1e-300, 1.0)

    def _fuse(self, P, fusion):
        cfg = self.config
        if fusion == "cauchy":
            return cauchy_combine(P, self._weights, cfg.p_trunc)[0]
        Pk = P[:, :-1] if cfg.global_channel else P
        if fusion == "omnibus":
            ps, _ = cauchy_combine(P, self._weights, cfg.p_trunc)
            pb = brown_fisher(Pk[:, self.active_], *self._brown)
            return cauchy_combine(np.stack([ps, pb], 1), None, cfg.p_trunc)[0]
        if fusion == "brown":
            return brown_fisher(Pk[:, self.active_], *self._brown)
        Pa = Pk[:, self.active_]
        return {"fisher": fisher_combine, "bonferroni": bonferroni_combine, "hmp": hmp_combine,
                "stouffer": stouffer_combine}[fusion](Pa)

    def _log_e(self, pf):
        if self.config.e_calibrator == "mixture":
            return np.log(mixture_calibrator(pf))
        return np.log(power_calibrator(pf, self.config.kappa))

    def _new_calibrator(self, rng):
        cfg = self.config
        return ConformalCalibrator(self._cal0, max_size=max(cfg.buffer, self._cal0.shape[0]), rng=rng,
                                   evt=cfg.evt, tail=cfg.evt_tail, evt_mode=cfg.evt_mode,
                                   evt_columns=self._evt_columns)

    def _run(self, R, cal, fusion, temporal, adaptive, threshold):
        """Block-wise causal scoring of the residual matrix ``R``."""
        cfg = self.config
        T, D = R.shape
        risk = np.zeros(T)
        pf_all = np.ones(T)
        evidence = np.zeros((T, D), dtype=np.float32)
        state = self._vol_state0.copy()
        cusum = 0.0
        smax = max(cfg.scales)
        for t in range(0, T, cfg.block):
            t1 = min(T, t + cfg.block)
            S, state_new = self._scores(R[t:t1], state)
            Pm = self._pvalues(S, cal)
            pf = self._fuse(Pm, fusion)
            if temporal == "cusum":
                rb = np.empty(len(pf))
                for i, v in enumerate(self._log_e(pf)):
                    cusum = min(max(cusum + v, 0.0), cfg.cusum_cap)
                    rb[i] = cusum
            elif temporal == "scan":
                hist = np.concatenate([pf_all[max(0, t - smax):t], pf]) if t > 0 else pf
                rb = scan_risk(hist, cfg.scales, self._scan_mu, self._scan_sd, cfg.zclip, None, cfg.p_trunc)[len(hist) - len(pf):]
            else:
                rb = -np.log10(pf)
            risk[t:t1] = rb
            pf_all[t:t1] = pf
            evidence[t:t1] = -np.log10(Pm[:, :D])
            state = state_new
            if adaptive and threshold is not None:
                low = rb <= threshold
                accept = low & ~dilate(~low, cfg.quarantine) if cfg.quarantine > 0 else low
                cal.update(S[accept])
        return risk, pf_all, evidence

    # ------------------------------------------------------------------ public API
    def fit(self, X, mask=None):
        """Fit the forecaster, the calibration buffers and the alarm threshold.

        Parameters
        ----------
        X : array-like or DataFrame of shape (T, D)
            Training series recorded under predominantly normal operation.
        mask : array of bool of shape (T,), optional
            ``False`` marks time steps that are known to be abnormal (for example logged incidents);
            they are excluded from the regression targets, the calibration buffers and the threshold.
        """
        X, cols = as_2d_float(X)
        cfg = self.config
        T, D = X.shape
        if mask is not None:
            mask = np.asarray(mask, bool)
            if mask.shape != (T,):
                raise ValueError(f"mask must have shape ({T},), got {mask.shape}")
        n_fit, n_cal = int(T * cfg.fit_frac), int(T * cfg.cal_frac)
        P0 = max(cfg.lags, cfg.factor_lags)
        if n_fit <= 2 * P0 + 10 or n_cal < 50 or T - n_fit - n_cal < 50:
            raise ValueError(f"training series of length {T} is too short for this configuration")
        self.columns_ = cols
        self.n_features_ = D
        mf = None if mask is None else mask[:n_fit]
        self.forecaster_ = FARX(cfg.lags, cfg.factors, cfg.factor_lags, cfg.ridge, cfg.use_factors).fit(X[:n_fit], mf)
        Rf = self.forecaster_.residuals(X[:n_fit])[P0:]
        if mf is not None:
            Rf = Rf[mf[P0:]]
        self.sigma0_ = np.median(np.abs(Rf), 0) * 1.4826 + 1e-3

        Rc = self.forecaster_.residuals(X[n_fit - P0:n_fit + n_cal])[P0:]
        sc, self._vol_state0 = self._scale_path(Rc, self.sigma0_.copy())
        Sc, Zc = np.abs(Rc) / sc, Rc / sc
        if mask is not None:
            Sc, Zc = Sc[mask[n_fit:n_fit + n_cal]], Zc[mask[n_fit:n_fit + n_cal]]
        n_unique = np.array([len(np.unique(np.round(Sc[:, j], 10))) for j in range(D)])
        kpi_w = (n_unique >= cfg.min_support).astype(float)
        if kpi_w.sum() == 0:
            kpi_w[:] = 1.0
        self.active_ = kpi_w > 0
        if cfg.global_channel == "mahalanobis":
            from sklearn.covariance import LedoitWolf
            self._precision = LedoitWolf().fit(np.clip(Zc[:, self.active_], -50, 50)).precision_
        if cfg.global_channel:
            Sc = np.concatenate([Sc, self._global_score(Zc)[:, None]], 1)
            self._evt_columns = np.r_[np.full(D, cfg.kpi_evt), [True]]
            self._weights = np.concatenate([kpi_w * (1 - cfg.global_weight) / kpi_w.sum(), [cfg.global_weight]])
        else:
            self._evt_columns = np.full(D, cfg.kpi_evt)
            self._weights = kpi_w
        self._cal0 = Sc

        rng = np.random.default_rng(cfg.seed)
        cal = self._new_calibrator(rng)
        Rv = self.forecaster_.residuals(X[n_fit + n_cal - P0:])[P0:]
        vmask = None if mask is None else mask[n_fit + n_cal:]
        self._brown = (1.0, 2.0 * int(self.active_.sum()))
        self._scan_mu, self._scan_sd = np.zeros(len(cfg.scales)), np.ones(len(cfg.scales))
        if cfg.fusion in ("omnibus", "brown"):
            _, _, ev = self._run(Rv, cal, "cauchy", None, False, None)
            x2 = 2 * (ev[:, self.active_].astype(np.float64) * np.log(10)).sum(1)
            if vmask is not None:
                x2 = x2[vmask]
            E, V = x2.mean(), x2.var()
            self._brown = (max(V / (2 * E), 1e-3), max(2 * E ** 2 / V, 1.0))
        if cfg.temporal == "scan":
            _, pfv, _ = self._run(Rv, cal, cfg.fusion, None, False, None)
            Zs = scan_statistics(pfv, cfg.scales, cfg.zclip)
            med = np.median(Zs, 0)
            sd = np.maximum(np.median(np.abs(Zs - med), 0) * 1.4826, 1e-3)
            unit = np.array(cfg.scales) == 1
            med[unit], sd[unit] = 0.0, 1.0
            self._scan_mu, self._scan_sd = med, sd
        rv, _, _ = self._run(Rv, cal, cfg.fusion, cfg.temporal, False, None)
        if vmask is not None:
            rv = rv[vmask]
        self.validation_risk_ = rv
        self.threshold_ = float(np.quantile(rv, 1 - cfg.alpha))
        self._rng_state = copy.deepcopy(rng.bit_generator.state)
        self._context = X[-P0:].copy()
        self.is_fitted_ = True
        return self

    def _check_fitted(self):
        if not self.is_fitted_:
            raise RuntimeError("call fit() before scoring")

    def _residuals(self, X, context):
        P0 = self.forecaster_.order_
        if context is None:
            ctx = self._context
        else:
            ctx, _ = as_2d_float(context, "context")
            if len(ctx) < P0:
                raise ValueError(f"context must contain at least {P0} rows")
            ctx = ctx[-P0:]
        return self.forecaster_.residuals(np.concatenate([ctx, X], 0))[P0:]

    def score(self, X, context=None, return_details: bool = False):
        """Causal risk score of every row of ``X``.

        Parameters
        ----------
        X : array-like or DataFrame of shape (T, D)
        context : array-like, optional
            Observations immediately preceding ``X``; only the last ``forecaster_.order_`` rows are
            used. Defaults to the end of the training series.
        return_details : bool
            Return a :class:`RiskResult` instead of the risk vector.

        Scoring is deterministic: repeated calls on the same input give identical results.
        """
        self._check_fitted()
        X, cols = as_2d_float(X)
        if X.shape[1] != self.n_features_:
            raise ValueError(f"expected {self.n_features_} KPIs, got {X.shape[1]}")
        R = self._residuals(X, context)
        rng = np.random.default_rng()
        rng.bit_generator.state = copy.deepcopy(self._rng_state)
        cfg = self.config
        risk, pf, ev = self._run(R, self._new_calibrator(rng), cfg.fusion, cfg.temporal, cfg.adaptive, self.threshold_)
        if not return_details:
            return risk
        return RiskResult(risk=risk, alarms=risk >= self.threshold_, pvalue=pf, kpi_evidence=ev, residuals=R,
                          threshold=self.threshold_, active=self.active_.copy(), columns=cols or self.columns_)

    def predict(self, X, context=None):
        """Boolean alarms for every row of ``X``."""
        return self.score(X, context) >= self.threshold_

    def save(self, path):
        """Serialise the fitted detector with pickle."""
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path) -> "CARES":
        """Load a detector saved with :meth:`save`. Only load files from trusted sources."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"{path} does not contain a {cls.__name__} model")
        return obj
