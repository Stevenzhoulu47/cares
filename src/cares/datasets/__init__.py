"""Loaders for public telemetry benchmarks.

Files are downloaded on first use into ``$CARES_DATA`` (default ``~/.cache/cares``).
"""
from ._common import Dataset, data_root, download
from .cisco import build_cisco_bgp, load_cisco_bgp
from .psm import load_psm
from .smd import SMD_MACHINES, load_smd, smd_machines

__all__ = ["Dataset", "data_root", "download", "load_smd", "smd_machines", "SMD_MACHINES", "load_psm",
           "load_cisco_bgp", "build_cisco_bgp", "load", "entities"]


def entities(name: str):
    """Entity identifiers of a benchmark (``'smd'``, ``'psm'`` or ``'cisco'``)."""
    name = name.lower()
    if name == "smd":
        return smd_machines()
    if name == "psm":
        return ["PSM"]
    if name in ("cisco", "cisco-bgp"):
        return ["fabric"]
    raise ValueError(f"unknown dataset {name!r}")


def load(name: str, entity=None, root=None) -> Dataset:
    """Load an entity of a benchmark by name."""
    name = name.lower()
    if name == "smd":
        return load_smd(entity or "machine-1-1", root)
    if name == "psm":
        return load_psm(root)
    if name in ("cisco", "cisco-bgp"):
        return load_cisco_bgp(root)
    raise ValueError(f"unknown dataset {name!r}")
