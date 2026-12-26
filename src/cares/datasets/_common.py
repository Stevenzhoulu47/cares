from __future__ import annotations

import os
import shutil
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

__all__ = ["Dataset", "data_root", "download"]


@dataclass
class Dataset:
    """A monitored entity with a training series, a labelled test series and optional metadata.

    Attributes
    ----------
    name, entity : str
        Dataset and entity identifiers (for example ``'SMD'`` and ``'machine-1-1'``).
    train, test : ndarray of shape (T, D)
    label : ndarray of int (T_test,)
        1 for anomalous test steps.
    steps_per_day : float
        Sampling rate, used to express false-alarm budgets per day.
    train_mask : ndarray of bool, optional
        ``False`` for training steps known to be abnormal.
    kpi_names : list of str, optional
    groups : ndarray, optional
        Group label of every KPI (for example the exporting device).
    interpretation : list, optional
        ``(start, end, kpi_indices)`` triples naming the KPIs involved in each anomaly.
    events : list, optional
        Dicts with keys ``group`` and ``start`` for anomalies with a known origin.
    event_window : int, optional
        Number of steps used to localise an event.
    """

    name: str
    entity: str
    train: np.ndarray
    test: np.ndarray
    label: np.ndarray
    steps_per_day: float
    train_mask: Optional[np.ndarray] = None
    kpi_names: Optional[List[str]] = None
    groups: Optional[np.ndarray] = None
    interpretation: Optional[list] = None
    events: Optional[list] = None
    event_window: Optional[int] = None
    extra: dict = field(default_factory=dict)

    @property
    def n_kpis(self) -> int:
        return self.train.shape[1]

    def __repr__(self):
        return (f"Dataset({self.name}/{self.entity}: train={self.train.shape}, test={self.test.shape}, "
                f"anomaly ratio={self.label.mean():.2%})")


def data_root(root=None) -> Path:
    """Directory for downloaded data: ``root``, else ``$CARES_DATA``, else ``~/.cache/cares``."""
    path = Path(root or os.environ.get("CARES_DATA") or Path.home() / ".cache" / "cares")
    path.mkdir(parents=True, exist_ok=True)
    return path


def download(url: str, dest: Path, quiet: bool = False) -> Path:
    """Download ``url`` to ``dest`` unless the file already exists."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    if not quiet:
        print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dest)
    return dest
