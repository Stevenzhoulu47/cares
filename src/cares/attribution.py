"""KPI- and group-level attribution of alarms."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = ["top_kpis", "rank_groups"]


def _window(evidence, start, end):
    end = start + 1 if end is None else end
    if not 0 <= start < end <= len(evidence):
        raise IndexError(f"invalid window [{start}, {end}) for a series of length {len(evidence)}")
    return np.asarray(evidence[start:end], dtype=np.float64).mean(0)


def top_kpis(evidence, start: int, end: Optional[int] = None, top_k: int = 5, active=None, columns=None):
    """KPIs with the largest mean evidence ``-log10 p`` over ``[start, end)``.

    Returns a list of ``(name, evidence)`` tuples sorted by decreasing evidence. KPIs that are not
    ``active`` are skipped.
    """
    ev = _window(evidence, start, end)
    idx = np.arange(len(ev)) if active is None else np.flatnonzero(active)
    order = idx[np.argsort(-ev[idx], kind="stable")][:top_k]
    names = columns if columns is not None else [f"kpi_{j}" for j in range(len(ev))]
    return [(names[j], float(ev[j])) for j in order]


def rank_groups(evidence, groups: Sequence, start: int, end: Optional[int] = None, active=None):
    """Rank groups of KPIs by the largest mean evidence of their members over ``[start, end)``.

    ``groups`` assigns a label (for example the network device that exports the KPI) to every KPI.
    Returns a list of ``(group, score)`` tuples sorted by decreasing score.
    """
    ev = _window(evidence, start, end)
    if active is not None:
        ev = np.where(active, ev, 0.0)
    groups = np.asarray(groups)
    if groups.shape != ev.shape:
        raise ValueError("groups must provide one label per KPI")
    labels = np.unique(groups)
    scores = np.array([ev[groups == g].max() for g in labels])
    order = np.argsort(-scores, kind="stable")
    return [(labels[i].item() if hasattr(labels[i], "item") else labels[i], float(scores[i])) for i in order]
