"""Shared helpers for the experiment scripts."""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

DATASETS = ("smd", "psm", "cisco")


def to_json(row: dict) -> str:
    def conv(v):
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        if isinstance(v, np.bool_):
            return bool(v)
        return v
    return json.dumps({k: conv(v) for k, v in row.items()})


class ResultLog:
    """Append-only JSON-lines log that remembers which runs are already done."""

    def __init__(self, path: Path, key=("dataset", "entity", "method", "tag")):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.key = key
        self.done = set()
        if self.path.exists():
            for line in open(self.path):
                r = json.loads(line)
                self.done.add(tuple(r.get(k) for k in key))

    def has(self, **kw) -> bool:
        return tuple(kw.get(k) for k in self.key) in self.done

    def write(self, row: dict):
        with open(self.path, "a") as f:
            f.write(to_json(row) + "\n")
        self.done.add(tuple(row.get(k) for k in self.key))


def read_jsonl(path) -> list:
    path = Path(path)
    return [json.loads(l) for l in open(path)] if path.exists() else []


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--out", default=os.environ.get("CARES_RESULTS", "results"), help="results directory")
    p.add_argument("--data-dir", default=None, help="data directory (default: $CARES_DATA or ~/.cache/cares)")
    return p


def smd_subset():
    """The ten SMD servers used for ablation, sensitivity and robustness studies."""
    from cares.datasets import smd_machines
    return smd_machines()[::3]


def log(msg: str):
    print(msg, flush=True)
    sys.stdout.flush()
