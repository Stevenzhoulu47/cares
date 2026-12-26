"""Step-by-step scoring for live telemetry."""
from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass

import numpy as np

from ._utils import dilate
from .temporal import scan_risk

__all__ = ["StreamingMonitor", "StepResult"]


@dataclass
class StepResult:
    """Risk of a single time step."""

    t: int
    risk: float
    alarm: bool
    pvalue: float
    kpi_evidence: np.ndarray


class StreamingMonitor:
    """Online counterpart of :meth:`CARES.score`.

    The monitor consumes one observation at a time and returns its risk immediately. Calibration
    buffers are refreshed at the end of every block exactly as in batch scoring, so feeding a series
    row by row reproduces :meth:`CARES.score` on the same series up to floating-point rounding.

    Parameters
    ----------
    model : CARES
        A fitted detector. The monitor does not modify it.
    context : array-like, optional
        Observations preceding the stream (defaults to the end of the training series).

    Examples
    --------
    >>> monitor = StreamingMonitor(model)
    >>> for x in stream:
    ...     step = monitor.update(x)
    ...     if step.alarm:
    ...         print(step.t, step.risk)
    """

    def __init__(self, model, context=None):
        model._check_fitted()
        self.model = model
        P0 = model.forecaster_.order_
        ctx = model._context if context is None else np.asarray(context, dtype=np.float64)[-P0:]
        if ctx.shape != (P0, model.n_features_):
            raise ValueError(f"context must provide at least {P0} rows of {model.n_features_} KPIs")
        self._history = deque(ctx, maxlen=P0)
        rng = np.random.default_rng()
        rng.bit_generator.state = copy.deepcopy(model._rng_state)
        self._cal = model._new_calibrator(rng)
        self._state = model._vol_state0.copy()
        self._cusum = 0.0
        cfg = model.config
        self._pf_hist = deque(maxlen=max(cfg.scales))
        self._block_scores, self._block_risk = [], []
        self.t = 0

    @property
    def threshold(self) -> float:
        return self.model.threshold_

    def update(self, x) -> StepResult:
        """Score one observation ``x`` of shape (D,)."""
        m, cfg = self.model, self.model.config
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        if x.shape[0] != m.n_features_:
            raise ValueError(f"expected {m.n_features_} KPIs, got {x.shape[0]}")
        if not np.isfinite(x).all():
            raise ValueError("observation contains NaN or infinite values")
        window = np.vstack(list(self._history) + [x])
        r = m.forecaster_.residuals(window)[-1:]
        S, self._state = m._scores(r, self._state)
        Pm = m._pvalues(S, self._cal)
        pf = m._fuse(Pm, cfg.fusion)
        if cfg.temporal == "cusum":
            self._cusum = min(max(self._cusum + float(m._log_e(pf)[0]), 0.0), cfg.cusum_cap)
            risk = self._cusum
        elif cfg.temporal == "scan":
            hist = np.concatenate([np.asarray(self._pf_hist, dtype=np.float64), pf])
            risk = float(scan_risk(hist, cfg.scales, m._scan_mu, m._scan_sd, cfg.zclip, None, cfg.p_trunc)[-1])
        else:
            risk = float(-np.log10(pf[0]))
        self._pf_hist.append(float(pf[0]))
        self._history.append(x)
        self._block_scores.append(S[0])
        self._block_risk.append(risk)
        if len(self._block_risk) == cfg.block:
            self._end_block()
        step = StepResult(t=self.t, risk=risk, alarm=risk >= m.threshold_, pvalue=float(pf[0]),
                          kpi_evidence=(-np.log10(Pm[0, :m.n_features_])).astype(np.float32))
        self.t += 1
        return step

    def _end_block(self):
        m, cfg = self.model, self.model.config
        if cfg.adaptive:
            low = np.asarray(self._block_risk) <= m.threshold_
            accept = low & ~dilate(~low, cfg.quarantine) if cfg.quarantine > 0 else low
            self._cal.update(np.asarray(self._block_scores)[accept])
        self._block_scores, self._block_risk = [], []

    def update_many(self, X):
        """Score several observations; returns the risk vector."""
        return np.array([self.update(x).risk for x in np.asarray(X, dtype=np.float64)])
