"""Synthetic multivariate telemetry with labelled faults, for examples and tests."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["SyntheticTelemetry", "make_telemetry"]


@dataclass
class SyntheticTelemetry:
    train: np.ndarray
    test: np.ndarray
    label: np.ndarray
    groups: np.ndarray
    fault_kpis: list
    fault_groups: list
    kpi_names: list


def make_telemetry(n_train: int = 6000, n_test: int = 4000, n_groups: int = 4, kpis_per_group: int = 6,
                   n_faults: int = 8, fault_len: int = 30, magnitude: float = 6.0, seed: int = 0) -> SyntheticTelemetry:
    """Generate correlated KPIs from devices with shared load, daily seasonality and AR noise.

    Every KPI belongs to a group (device). Faults hit two or three KPIs of a single device with a
    level shift of ``magnitude`` noise standard deviations, optionally spreading a weaker shift to
    the other devices, which mimics a failure that propagates through a network.
    """
    rng = np.random.default_rng(seed)
    T = n_train + n_test
    D = n_groups * kpis_per_group
    groups = np.repeat(np.array([f"dev{g}" for g in range(n_groups)]), kpis_per_group)
    t = np.arange(T)
    load = np.zeros(T)
    for i in range(1, T):
        load[i] = 0.98 * load[i - 1] + rng.normal(0, 0.2)
    season = np.sin(2 * np.pi * t / 1440.0)
    dev_load = np.zeros((T, n_groups))
    for g in range(n_groups):
        e = rng.normal(0, 0.3, T)
        for i in range(1, T):
            dev_load[i, g] = 0.9 * dev_load[i - 1, g] + e[i]
    X = np.zeros((T, D))
    for j in range(D):
        g = j // kpis_per_group
        ar = rng.uniform(0.3, 0.8)
        noise = np.zeros(T)
        eps = rng.normal(0, 1, T)
        for i in range(1, T):
            noise[i] = ar * noise[i - 1] + eps[i]
        X[:, j] = (rng.uniform(0.5, 1.5) * load + rng.uniform(0.5, 1.5) * dev_load[:, g]
                   + rng.uniform(0.0, 2.0) * season + noise + rng.uniform(-5, 5))
    label = np.zeros(n_test, int)
    starts = np.sort(rng.choice(np.arange(200, n_test - fault_len - 50, fault_len * 3), n_faults, replace=False))
    fault_kpis, fault_groups = [], []
    for s in starts:
        g = int(rng.integers(n_groups))
        idx = rng.choice(np.arange(g * kpis_per_group, (g + 1) * kpis_per_group), int(rng.integers(2, 4)), replace=False)
        X[n_train + s:n_train + s + fault_len, idx] += magnitude * rng.choice([-1, 1], len(idx))
        if rng.random() < 0.5:
            X[n_train + s + 2:n_train + s + fault_len, :] += 0.8 * rng.normal(0, 1, D)
        label[s:s + fault_len] = 1
        fault_kpis.append(sorted(int(i) for i in idx))
        fault_groups.append(f"dev{g}")
    names = [f"{groups[j]}/kpi{j % kpis_per_group}" for j in range(D)]
    return SyntheticTelemetry(X[:n_train], X[n_train:], label, groups, fault_kpis, fault_groups, names)
