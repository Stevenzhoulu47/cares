"""Evaluation metrics for alarm streams.

All functions take binary labels ``y`` (1 = anomalous time step) and either boolean alarms or a
real-valued score. Point adjustment is never applied.

Affiliation metrics (Huet et al., KDD 2022) require the reference implementation::

    pip install "affiliation @ git+https://github.com/ahstat/affiliation-metrics-py"

When it is not installed, the affiliation entries are omitted.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ._utils import segments

__all__ = ["segments", "event_metrics", "affiliation", "best_fc1", "threshold_free", "operating_characteristics",
           "hitrate", "group_topk", "evaluate", "HAS_AFFILIATION"]

try:
    from affiliation.generics import convert_vector_to_events
    from affiliation.metrics import pr_from_events
    HAS_AFFILIATION = True
except ImportError:
    HAS_AFFILIATION = False


def event_metrics(alarms, y, segs=None) -> dict:
    """Event-aware detection metrics.

    ``Re`` is the fraction of anomaly segments that contain at least one alarm, ``Pt`` the fraction of
    alarmed points that are anomalous and ``Fc1`` their harmonic mean (Garg et al., 2022). ``delay`` is
    the mean number of steps from segment start to the first alarm, ``FA`` the number of alarm
    episodes that do not overlap any segment and ``FAR`` the fraction of normal points that alarm.
    """
    alarms = np.asarray(alarms).astype(bool)
    y = np.asarray(y).astype(int)
    segs = segs if segs is not None else segments(y)
    det, delays, ndelays = 0, [], []
    for s, e in segs:
        w = np.where(alarms[s:e])[0]
        if len(w):
            det += 1
            delays.append(w[0])
            ndelays.append(w[0] / max(1, e - s))
    rec = det / max(1, len(segs))
    prec = (alarms & (y == 1)).sum() / max(1, alarms.sum())
    fc1 = 0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    fa = sum(1 for s, e in segments(alarms.astype(int)) if y[s:e].sum() == 0)
    normal = y == 0
    far = (alarms & normal).sum() / max(1, normal.sum())
    return dict(Pt=prec, Re=rec, Fc1=fc1, delay=np.mean(delays) if delays else np.nan,
                ndelay=np.mean(ndelays) if ndelays else np.nan, FA=fa, FAR=far, n_events=len(segs), detected=det)


def affiliation(alarms, y) -> dict:
    """Affiliation precision, recall and F1. Returns an empty dict if the package is missing."""
    if not HAS_AFFILIATION:
        return {}
    alarms = np.asarray(alarms).astype(int)
    y = np.asarray(y).astype(int)
    if alarms.sum() == 0:
        return dict(AffP=0.0, AffR=0.0, AffF1=0.0)
    r = pr_from_events(convert_vector_to_events(alarms), convert_vector_to_events(y), (0, len(y)))
    p, rc = r['precision'], r['recall']
    return dict(AffP=p, AffR=rc, AffF1=0 if p + rc == 0 else 2 * p * rc / (p + rc))


def best_fc1(score, y, n_thr: int = 400):
    """Best Fc1 over thresholds at the upper half of the score distribution; returns ``(Fc1, threshold)``."""
    score = np.asarray(score, float)
    y = np.asarray(y).astype(int)
    segs = segments(y)
    segmax = np.array([score[s:e].max() for s, e in segs])
    qs = np.unique(np.quantile(score, np.linspace(0.5, 1, n_thr)))
    order = np.sort(score)
    pos = np.sort(score[y == 1])
    best = (0, None)
    for th in qs:
        n_al = len(order) - np.searchsorted(order, th, side='left')
        tp = len(pos) - np.searchsorted(pos, th, side='left')
        p = tp / max(1, n_al)
        r = (segmax >= th).mean() if len(segmax) else 0
        f = 0 if p + r == 0 else 2 * p * r / (p + r)
        if f > best[0]:
            best = (f, th)
    return best


def threshold_free(score, y) -> dict:
    """Point-wise AUC-PR and AUROC, best Fc1 and the affiliation F1 at the best-Fc1 threshold."""
    score = np.nan_to_num(np.asarray(score, float), nan=0.0, posinf=1e12)
    y = np.asarray(y).astype(int)
    out = dict(AUCPR=average_precision_score(y, score), AUROC=roc_auc_score(y, score))
    f, th = best_fc1(score, y)
    out['bestFc1'] = f
    al = score >= th if th is not None else np.zeros_like(y, bool)
    aff = affiliation(al, y)
    if aff:
        out['best_AffF1'] = aff['AffF1']
    return out


def operating_characteristics(score, y, steps_per_day: float, budgets: Iterable[float] = (1, 2, 5, 10),
                              n_thr: int = 300, q0: float = 0.80):
    """Event recall and delay under a budget of false-alarm episodes per day.

    The threshold is swept over the upper quantiles of ``score`` (from ``q0``). For each budget ``b``
    the result holds ``R@b``, the best event recall reachable with at most ``b`` false-alarm episodes
    per day, and ``D@b``, the corresponding mean delay. The full curve is returned as an array with
    columns (false-alarm episodes per day, event recall, mean delay).
    """
    score = np.nan_to_num(np.asarray(score, float), nan=0.0, posinf=1e12)
    y = np.asarray(y).astype(int)
    segs = segments(y)
    days = len(y) / steps_per_day
    cy = np.concatenate([[0], np.cumsum(y)])
    rows = []
    for th in np.unique(np.quantile(score, np.linspace(q0, 1.0, n_thr))):
        al = score >= th
        d = np.diff(np.concatenate([[0], al.astype(int), [0]]))
        st, en = np.where(d == 1)[0], np.where(d == -1)[0]
        fa = int(np.sum((cy[en] - cy[st]) == 0))
        det, dl = 0, []
        for s, e in segs:
            w = np.flatnonzero(al[s:e])
            if len(w):
                det += 1
                dl.append(w[0])
        rows.append((fa / days, det / max(1, len(segs)), np.mean(dl) if dl else np.nan))
    rows = np.array(rows)
    out = {}
    for b in budgets:
        ok = rows[:, 0] <= b
        if ok.any():
            i = np.argmax(np.where(ok, rows[:, 1], -1))
            out[f'R@{b}'], out[f'D@{b}'] = rows[i, 1], rows[i, 2]
        else:
            out[f'R@{b}'], out[f'D@{b}'] = 0.0, np.nan
    return out, rows


def hitrate(dim_scores, interpretation, active=None, levels: Sequence[float] = (1.0, 1.5)) -> dict:
    """HitRate@P% of KPI rankings against interpretation labels (Su et al., KDD 2019).

    ``interpretation`` is a list of ``(start, end, kpi_indices)``; ``dim_scores`` has shape (T, D).
    """
    if dim_scores is None:
        return {}
    dim = np.asarray(dim_scores, float).copy()
    if active is not None:
        dim[:, ~np.asarray(active, bool)] = -np.inf
    hits = {p: [] for p in levels}
    for a, b, G in interpretation:
        G = np.array(G)
        if len(G) == 0:
            continue
        order = np.argsort(-dim[a:b], 1)
        for p in levels:
            top = order[:, :int(np.floor(p * len(G)))]
            hits[p].extend(np.isin(top, G).sum(1) / len(G))
    return {f'HR@{int(p * 100)}': float(np.mean(v)) for p, v in hits.items() if v}


def group_topk(dim_scores, events, groups, window: int, active=None, ks: Sequence[int] = (1, 3)) -> dict:
    """Top-k accuracy of identifying the group (device) where each event originated.

    ``events`` is a list of dicts with keys ``group`` and ``start``. A group is scored by its strongest
    KPI, averaged over ``window`` steps from the event start.
    """
    if dim_scores is None:
        return {}
    dim = np.nan_to_num(np.asarray(dim_scores, float), nan=0.0, posinf=1e12)
    if active is not None:
        dim[:, ~np.asarray(active, bool)] = 0.0
    groups = np.asarray(groups)
    labels = np.unique(groups)
    hits = {k: 0 for k in ks}
    for e in events:
        ev = dim[e['start']:e['start'] + window].mean(0)
        rank = labels[np.argsort(-np.array([ev[groups == g].max() for g in labels]))]
        for k in ks:
            hits[k] += e['group'] in rank[:k]
    n = max(1, len(events))
    return {f'Top{k}': hits[k] / n for k in ks}


def evaluate(score, y, threshold: Optional[float] = None, steps_per_day: float = 1440, alarms=None) -> dict:
    """Full metric set for a score and either a threshold or an explicit alarm vector."""
    al = np.asarray(score) >= threshold if alarms is None else np.asarray(alarms, bool)
    out = event_metrics(al, y)
    out.update(affiliation(al, y))
    out.update(threshold_free(score, y))
    oc, _ = operating_characteristics(score, y, steps_per_day)
    out.update(oc)
    out['FAday'] = out['FA'] / (len(y) / steps_per_day)
    return out
