"""Baseline detectors with a common ``fit`` / ``score`` interface.

>>> from cares.baselines import get_detector
>>> det = get_detector("PCA").fit(X_train)
>>> scores = det.score(X_test)

Deep detectors (USAD, LSTM-NDT, TranAD, TCN-VAE-EVT) need the ``deep`` extra; ECOD needs ``pyod``.
"""
from __future__ import annotations

import importlib

from .base import BaseDetector, causal_windows

__all__ = ["BaseDetector", "causal_windows", "get_detector", "available_detectors"]

_REGISTRY = {
    "IForest": ("classical", "IsolationForestDetector"),
    "ECOD": ("classical", "ECODDetector"),
    "PCA": ("classical", "PCADetector"),
    "FARX-L2": ("classical", "FARXResidualDetector"),
    "VAC-FF-Alarm": ("vacff", "VACFFDetector"),
    "USAD": ("deep", "USADDetector"),
    "LSTM-NDT": ("deep", "LSTMNDTDetector"),
    "TranAD": ("deep", "TranADDetector"),
    "TCN-VAE-EVT": ("deep", "TCNVAEDetector"),
}


def available_detectors():
    """Names accepted by :func:`get_detector`."""
    return list(_REGISTRY)


def get_detector(name: str, **params) -> BaseDetector:
    """Instantiate a baseline detector by name."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown detector {name!r}; available: {', '.join(_REGISTRY)}")
    module, cls = _REGISTRY[name]
    return getattr(importlib.import_module(f"{__name__}.{module}"), cls)(**params)
