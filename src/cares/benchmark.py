"""Evaluation protocol shared by the command-line interface and the experiment scripts.

Every detector is evaluated on min-max scaled data with alarm thresholds derived from training data
only, for a common false-alarm budget ``alpha``:

* CARES uses its own fit/calibration/validation split and threshold;
* baselines are trained on the first 80% of the training series and thresholded at the ``1 - alpha``
  quantile of their scores on the remaining 20%;
* detectors with a native rule are additionally (or only) reported with it: FARX-L2 with SPOT,
  LSTM-NDT with dynamic thresholds, TCN-VAE-EVT with SPOT, VAC-FF-Alarm with rolling conformal p-values.
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional

import numpy as np

from ._utils import minmax_scale
from .config import CARESConfig
from .datasets import Dataset
from .detector import CARES
from .metrics import evaluate, group_topk, hitrate
from .thresholds import ndt_alarms, quantile_threshold, spot_alarms

__all__ = ["ALPHA", "BASELINES", "run_cares", "run_baseline", "gaussian_noise", "missing_values", "concept_drift",
           "PERTURBATIONS"]

ALPHA = 0.005
BASELINES = ["IForest", "ECOD", "PCA", "FARX-L2", "VAC-FF-Alarm", "USAD", "LSTM-NDT", "TranAD", "TCN-VAE-EVT"]
_DATASET_PARAMS = {("TranAD", "CISCO-BGP"): dict(max_train=6000), ("TCN-VAE-EVT", "CISCO-BGP"): dict(max_train=12000)}


def _localisation(res, ds: Dataset, dim, active=None):
    if ds.interpretation:
        res.update(hitrate(dim, ds.interpretation, active))
    if ds.events:
        res.update(group_topk(dim, ds.events, ds.groups, ds.event_window, active))


def _prepare(ds: Dataset, perturb: Optional[Callable]):
    tr, te = minmax_scale(ds.train, ds.test)
    if perturb is not None:
        te = perturb(te)
    return tr, te


def run_cares(ds: Dataset, config: Optional[CARESConfig] = None, perturb: Optional[Callable] = None,
              return_scores: bool = False, **overrides):
    """Evaluate CARES on a dataset entity; returns a metrics dict (and the scores when requested)."""
    tr, te = _prepare(ds, perturb)
    t0 = time.time()
    model = CARES(config, **overrides).fit(tr, ds.train_mask)
    out = model.score(te, return_details=True)
    res = evaluate(out.risk, ds.label, model.threshold_, ds.steps_per_day)
    res["runtime"] = time.time() - t0
    res["threshold"] = model.threshold_
    _localisation(res, ds, out.kpi_evidence, out.active)
    if return_scores:
        return res, dict(test=out.risk.astype(np.float32), val=model.validation_risk_.astype(np.float32),
                         threshold=model.threshold_)
    return res


def run_baseline(ds: Dataset, name: str, alpha: float = ALPHA, perturb: Optional[Callable] = None,
                 params: Optional[dict] = None) -> List[tuple]:
    """Evaluate a baseline; returns a list of ``(method_name, metrics, scores)`` (one per alarm rule)."""
    from .baselines import get_detector
    tr, te = _prepare(ds, perturb)
    mask = ds.train_mask
    p = dict(_DATASET_PARAMS.get((name, ds.name), {}))
    p.update(params or {})
    t0 = time.time()
    if name == "VAC-FF-Alarm":
        det = get_detector(name, alpha=alpha, **p).fit(tr, mask)
        st = det.score(te)
        rt = time.time() - t0
        res = evaluate(st, ds.label, None, ds.steps_per_day, alarms=det.alarms(alpha))
        res["runtime"] = rt
        _localisation(res, ds, det.dim_scores_)
        return [(name, res, dict(test=st.astype(np.float32), p=det.pvalues_))]
    n_fit = int(0.8 * len(tr))
    det = get_detector(name, **p).fit(tr[:n_fit], None if mask is None else mask[:n_fit])
    sv = det.score(tr[n_fit:], context=tr[:n_fit])
    if mask is not None:
        sv = sv[mask[n_fit:]]
    st = det.score(te, context=tr)
    rt = time.time() - t0
    thr = quantile_threshold(sv, alpha)
    scores = dict(test=np.asarray(st, np.float32), val=np.asarray(sv, np.float32), threshold=thr)
    out = []
    if name == "TCN-VAE-EVT":
        res = evaluate(st, ds.label, thr, ds.steps_per_day, alarms=spot_alarms(sv, st, q=alpha))
    else:
        res = evaluate(st, ds.label, thr, ds.steps_per_day)
    res.update(runtime=rt, threshold=thr)
    _localisation(res, ds, det.dim_scores_)
    out.append((name, res, scores))
    if name == "FARX-L2":
        r2 = evaluate(st, ds.label, thr, ds.steps_per_day, alarms=spot_alarms(sv, st, q=alpha))
        out.append(("FARX-L2 (SPOT thr.)", dict(r2, runtime=rt), scores))
    if name == "LSTM-NDT":
        r2 = evaluate(st, ds.label, thr, ds.steps_per_day, alarms=ndt_alarms(st))
        out.append(("LSTM-NDT (NDT thr.)", dict(r2, runtime=rt), scores))
    return out


def gaussian_noise(sigma: float, seed: int = 0) -> Callable:
    """Additive Gaussian noise with standard deviation ``sigma`` (in scaled units)."""
    def f(X):
        return X + np.random.default_rng(seed).normal(0, sigma, X.shape)
    return f


def missing_values(fraction: float, seed: int = 0) -> Callable:
    """Remove a random ``fraction`` of the values and forward-fill them, as telemetry collectors do."""
    def f(X):
        import pandas as pd
        X = X.copy()
        X[np.random.default_rng(seed).random(X.shape) < fraction] = np.nan
        return pd.DataFrame(X).ffill().bfill().values
    return f


def concept_drift(gain: float, offset: float, fraction: float = 0.3, seed: int = 0) -> Callable:
    """From the middle of the series, multiply a random ``fraction`` of the KPIs by ``1 + gain`` and add ``offset``."""
    def f(X):
        r = np.random.default_rng(seed)
        X = X.copy()
        T, D = X.shape
        cols = r.choice(D, max(1, int(fraction * D)), replace=False)
        X[T // 2:, cols] = X[T // 2:, cols] * (1 + gain) + offset
        return X
    return f


PERTURBATIONS: Dict[str, Callable] = {
    "noise 0.05": gaussian_noise(0.05),
    "missing 30%": missing_values(0.3),
    "drift mild": concept_drift(0.1, 0.05),
    "drift strong": concept_drift(0.3, 0.1),
}
