"""Rules for combining dependent p-values.

All rules take a matrix ``P`` of shape (T, C) and return the fused p-value per row.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2, norm

__all__ = ["cauchy_combine", "fisher_combine", "stouffer_combine", "bonferroni_combine", "hmp_combine",
           "brown_fisher", "FUSION_RULES"]

_EPS = 1e-12


def cauchy_combine(P, weights=None, p_trunc: float = 0.99):
    """Weighted Cauchy combination (Liu and Xie, 2020).

    ``T = sum_j w_j tan((0.5 - p_j) pi)`` has an approximately standard Cauchy tail under arbitrary
    dependence among the inputs, so ``0.5 - arctan(T) / pi`` is accurate for small p-values.
    p-values above ``p_trunc`` are truncated: a single p-value close to one would otherwise contribute
    a large negative term and cancel the evidence of the remaining channels.

    Returns
    -------
    p : ndarray of shape (T,)
    contributions : ndarray of shape (T, C)
        Weighted Cauchy terms of each channel.
    """
    P = np.minimum(np.asarray(P, dtype=np.float64), p_trunc)
    C = P.shape[1]
    w = np.ones(C) / C if weights is None else np.asarray(weights, float) / np.sum(weights)
    small = P < 1e-15
    contrib = np.where(small, 1.0 / (P * np.pi + _EPS), np.tan((0.5 - P) * np.pi)) * w[None]
    stat = contrib.sum(1)
    p = np.where(stat > 1e15, 1.0 / (stat * np.pi), 0.5 - np.arctan(stat) / np.pi)
    return np.clip(p, 1e-300, 1.0), contrib


def fisher_combine(P):
    """Fisher's method (assumes independent inputs)."""
    stat = -2 * np.log(P).sum(1)
    return np.clip(chi2.sf(stat, 2 * P.shape[1]), 1e-300, 1.0)


def brown_fisher(P, c: float, f: float):
    """Fisher's statistic referred to a scaled chi-square ``c * chi2_f`` (empirical Brown's method)."""
    stat = -2 * np.log(np.clip(P, 1e-300, 1)).sum(1)
    return np.clip(chi2.sf(stat / c, f), 1e-300, 1.0)


def stouffer_combine(P):
    """Stouffer's z-method (assumes independent inputs)."""
    z = norm.isf(np.clip(P, 1e-300, 1 - 1e-16)).sum(1) / np.sqrt(P.shape[1])
    return np.clip(norm.sf(z), 1e-300, 1.0)


def bonferroni_combine(P):
    """Bonferroni-adjusted minimum p-value."""
    return np.clip(P.min(1) * P.shape[1], 1e-300, 1.0)


def hmp_combine(P):
    """Harmonic mean p-value (unadjusted)."""
    return np.clip(1.0 / np.mean(1.0 / P, 1), 1e-300, 1.0)


FUSION_RULES = ("cauchy", "fisher", "stouffer", "bonferroni", "hmp", "brown", "omnibus")
