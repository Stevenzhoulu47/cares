"""Pooled Server Metrics dataset (Abdulaal et al., KDD 2021)."""
from __future__ import annotations

import pandas as pd

from ._common import Dataset, data_root, download

__all__ = ["load_psm"]

_URL = "https://raw.githubusercontent.com/eBay/RANSynCoders/main/data"


def load_psm(root=None, download_missing: bool = True) -> Dataset:
    """Load PSM (25 application-server metrics, one sample per minute). Gaps are forward-filled."""
    base = data_root(root) / "PSM"
    paths = {}
    for name in ("train.csv", "test.csv", "test_label.csv"):
        path = base / name
        if not path.exists():
            if not download_missing:
                raise FileNotFoundError(path)
            download(f"{_URL}/{name}", path)
        paths[name] = path
    train_df = pd.read_csv(paths["train.csv"]).iloc[:, 1:]
    train = train_df.ffill().bfill().values
    test = pd.read_csv(paths["test.csv"]).iloc[:, 1:].ffill().bfill().values
    label = pd.read_csv(paths["test_label.csv"]).iloc[:, 1].values.astype(int)
    return Dataset("PSM", "PSM", train, test, label, steps_per_day=1440, kpi_names=list(train_df.columns))
