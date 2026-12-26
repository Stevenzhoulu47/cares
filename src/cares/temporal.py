"""Optional temporal aggregation of fused evidence."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .fusion import cauchy_combine

__all__ = ["mixture_calibrator", "power_calibrator", "scan_statistics", "scan_risk"]


def mixture_calibrator(p):
    """p-to-e calibrator ``e(p) = (1 - p + p ln p) / (p (ln p)^2)`` (Vovk and Wang, 2021)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1.0)
    lp = np.log(p)
    near_one = p > 0.999
    e = np.empty_like(p)
    pp, ll = p[~near_one], lp[~near_one]
    e[~near_one] = (1 - pp + pp * ll) / (pp * ll ** 2)
    e[near_one] = 0.5
    return e


def power_calibrator(p, kappa: float = 0.1):
    """p-to-e calibrator ``e(p) = kappa p^(kappa - 1)``."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1.0)
    return kappa * p ** (kappa - 1)


def scan_statistics(pfused, scales, zclip: float = 4.0):
    """Causal multi-scale Stouffer statistics of a stream of fused p-values.

    Column ``i`` holds the sum of the clipped normal scores over the last ``scales[i]`` steps divided
    by the square root of the window length (scale 1 uses the unclipped score).
    """
    z = norm.isf(np.clip(pfused, 1e-300, 1 - 1e-12))
    zc = np.clip(z, -zclip, zclip)
    T = len(z)
    idx = np.arange(T)
    cs = np.concatenate([[0.0], np.cumsum(zc)])
    out = []
    for w in scales:
        if w == 1:
            out.append(z)
            continue
        lo = np.maximum(idx + 1 - w, 0)
        n = idx + 1 - lo
        out.append(np.where(n > 0, (cs[idx + 1] - cs[lo]) / np.sqrt(np.maximum(n, 1)), 0.0))
    return np.stack(out, 1)


def scan_risk(pfused, scales, mu, sd, zclip: float = 4.0, weights=None, p_trunc: float = 0.99):
    """Risk ``-log10 p`` of the Cauchy combination of the normalised multi-scale statistics."""
    Zs = scan_statistics(pfused, scales, zclip)
    Ps = np.clip(norm.sf((Zs - mu) / sd), 1e-300, 1.0)
    w = np.ones(len(scales)) if weights is None else np.asarray(weights, float)
    p, _ = cauchy_combine(Ps, w, p_trunc)
    return -np.log10(p)
