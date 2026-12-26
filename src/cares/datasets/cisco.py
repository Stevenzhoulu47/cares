"""Cisco model-driven telemetry benchmark: BGP clear operations in an emulated data-centre fabric.

Source: dataset 7 (``bgp_clear_72h``) of https://github.com/cisco-ie/telemetry (Putina et al., 2018).
Fifteen IOS-XR routers stream BGP process and routing-table telemetry every 5 s for about 65 h while
BGP clear operations are triggered on varying devices. The ground truth lists the time and the origin
device of every operation.

The raw records are aligned on a 5-s grid, cumulative counters are differenced, constant, duplicated
and sub-second timestamp fields are removed, and every operation is labelled as the 60-s window that
starts at the trigger.
"""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pandas as pd

from ._common import Dataset, data_root, download

__all__ = ["build_cisco_bgp", "load_cisco_bgp"]

_URL = "https://raw.githubusercontent.com/cisco-ie/telemetry/master/7/bgp_clear_72h.zip"
_RIB_COLUMNS = ['backup-routes-count', 'deleted-routes-count', 'paths-count', 'protocol-route-memory', 'routes-counts']
_BIN = 5.0


def _read_process_info(z):
    parts = []
    with z.open('bgp_clear_72h/process-info.csv') as f:
        for chunk in pd.read_csv(f, chunksize=100000, low_memory=False):
            num = chunk.select_dtypes('number').astype('float64')
            num = num.assign(Producer=chunk['Producer'].values)
            parts.append(num)
    return pd.concat(parts, ignore_index=True)


def build_cisco_bgp(root=None, quiet: bool = False):
    """Download the raw archive (44 MB) and build the network-level KPI matrix.

    Writes ``cisco_bgp.npz`` and ``cisco_bgp_events.json`` to the data directory and returns their paths.
    """
    base = data_root(root) / "CISCO"
    out_npz, out_ev = base / "cisco_bgp.npz", base / "cisco_bgp_events.json"
    if out_npz.exists() and out_ev.exists():
        return out_npz, out_ev
    archive = download(_URL, base / "bgp_clear_72h.zip", quiet=quiet)
    z = zipfile.ZipFile(archive)
    gt = [l.split('\t') for l in z.read('bgp_clear_72h/ground_truth.txt').decode().splitlines() if l.strip()]
    events = [(r[0], float(r[2])) for r in gt if len(r) >= 3 and r[2].strip()]
    if not quiet:
        print("parsing process telemetry (about 700k records)")
    proc = _read_process_info(z)
    with z.open('bgp_clear_72h/bgpasinformation.csv') as f:
        rib = pd.read_csv(f)
    rib = rib[['time', 'Producer'] + _RIB_COLUMNS]
    rib.columns = ['time', 'Producer'] + ['rib__' + c for c in _RIB_COLUMNS]
    devices = sorted(proc.Producer.unique())
    t0 = min(proc.time.min(), rib.time.min()) / 1e9
    t1 = max(proc.time.max(), rib.time.max()) / 1e9
    T = int(np.floor((t1 - t0) / _BIN)) + 1

    def to_grid(df, cols):
        b = np.floor((df.time.values / 1e9 - t0) / _BIN).astype(int)
        g = pd.DataFrame(df[cols].values, columns=cols)
        g['b'] = b
        return g.groupby('b').last().reindex(range(T)).ffill().bfill()

    feats, names, devs = [], [], []
    for d in devices:
        pdev = proc[proc.Producer == d].sort_values('time')
        cols = [c for c in pdev.columns if c not in ('time', 'Producer') and pdev[c].nunique() > 1]
        rdev = rib[rib.Producer == d].sort_values('time')
        rcols = [c for c in rdev.columns if c not in ('time', 'Producer') and rdev[c].nunique() > 1]
        g = pd.concat([to_grid(pdev, cols), to_grid(rdev, rcols)], axis=1)
        for c in g.columns:
            v = g[c].values.astype(np.float64)
            dv = np.diff(v, prepend=v[0])
            counter = ((dv >= 0).mean() > 0.995 and v[-1] > v[0]) or 'timestamp' in c or 'age' in c or 'state-time' in c
            x, kind = (dv, 'rate') if counter else (v, 'gauge')
            if np.nanstd(x) < 1e-12:
                continue
            feats.append(x.astype(np.float32))
            names.append(f'{d}::{c}::{kind}')
            devs.append(d)
    X = np.stack(feats, 1)
    np.savez_compressed(out_npz, X=X, times=t0 + np.arange(T) * _BIN, names=np.array(names), devs=np.array(devs))
    ev = [{'device': d, 't': t, 'idx': int(np.floor((t - t0) / _BIN))} for d, t in events]
    with open(out_ev, 'w') as f:
        json.dump(ev, f)
    return out_npz, out_ev


def load_cisco_bgp(root=None, train_frac: float = 0.35, val_frac: float = 0.10, effect: int = 12, guard: int = 24,
                   download_missing: bool = True) -> Dataset:
    """Load the BGP-clear benchmark as one network-level entity with 212 KPIs.

    The first ``train_frac + val_frac`` of the trace form the training series; fault windows plus a
    guard band of ``guard`` steps are masked in ``train_mask``. Each fault is labelled for ``effect``
    steps (60 s). ``groups`` holds the device of every KPI and ``events`` the origin device of every
    test fault.
    """
    base = data_root(root) / "CISCO"
    if not (base / "cisco_bgp.npz").exists():
        if not download_missing:
            raise FileNotFoundError(base / "cisco_bgp.npz")
        build_cisco_bgp(root)
    d = np.load(base / "cisco_bgp.npz", allow_pickle=True)
    with open(base / "cisco_bgp_events.json") as f:
        ev = json.load(f)
    X = d['X'].astype(np.float64)
    names, devs = d['names'], d['devs']
    T = X.shape[0]
    label = np.zeros(T, int)
    normal = np.ones(T, bool)
    for e in ev:
        label[e['idx']:e['idx'] + effect] = 1
        normal[max(0, e['idx'] - 2):e['idx'] + guard] = False
    n_tr = int(T * (train_frac + val_frac))
    Xtr, Xte = X[:n_tr], X[n_tr:]
    keep = (Xtr[normal[:n_tr]].std(0) > 1e-9) & np.array(['nanoseconds' not in n for n in names])
    _, uniq = np.unique(np.round(Xtr[:, keep][:4000], 6), axis=1, return_index=True)
    idx = np.where(keep)[0][np.sort(uniq)]
    events = [dict(group=e['device'], start=e['idx'] - n_tr) for e in ev if e['idx'] >= n_tr + 20 and e['idx'] + effect < T]
    return Dataset("CISCO-BGP", "fabric", Xtr[:, idx], Xte[:, idx], label[n_tr:], steps_per_day=17280,
                   train_mask=normal[:n_tr], kpi_names=[str(n) for n in names[idx]], groups=devs[idx].astype(str),
                   events=events, event_window=effect)
