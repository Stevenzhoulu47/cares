"""Server Machine Dataset (Su et al., KDD 2019)."""
from __future__ import annotations

import numpy as np

from ._common import Dataset, data_root, download

__all__ = ["SMD_MACHINES", "smd_machines", "load_smd"]

_URL = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
SMD_MACHINES = ([f"machine-1-{i}" for i in range(1, 9)] + [f"machine-2-{i}" for i in range(1, 10)]
                + [f"machine-3-{i}" for i in range(1, 12)])


def smd_machines():
    """The 28 SMD servers in canonical order."""
    return list(SMD_MACHINES)


def load_smd(machine: str = "machine-1-1", root=None, download_missing: bool = True) -> Dataset:
    """Load one SMD server (38 KPIs, one sample per minute), with interpretation labels."""
    if machine not in SMD_MACHINES:
        raise ValueError(f"unknown SMD machine {machine!r}")
    base = data_root(root) / "SMD"
    files = {}
    for part in ("train", "test", "test_label", "interpretation_label"):
        path = base / part / f"{machine}.txt"
        if not path.exists():
            if not download_missing:
                raise FileNotFoundError(path)
            download(f"{_URL}/{part}/{machine}.txt", path)
        files[part] = path
    train = np.loadtxt(files["train"], delimiter=",")
    test = np.loadtxt(files["test"], delimiter=",")
    label = np.loadtxt(files["test_label"]).astype(int)
    interp = []
    for line in open(files["interpretation_label"]):
        line = line.strip()
        if not line:
            continue
        span, dims = line.split(":")
        a, b = span.split("-")
        interp.append((int(a), int(b), [int(d) - 1 for d in dims.split(",") if d]))
    return Dataset("SMD", machine, train, test, label, steps_per_day=1440, interpretation=interp)
