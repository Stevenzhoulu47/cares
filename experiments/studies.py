"""Ablation, sensitivity, robustness and alarm-budget studies.

    python experiments/studies.py ablation
    python experiments/studies.py sensitivity
    python experiments/studies.py robustness
    python experiments/studies.py calibration

Ablation, sensitivity and robustness use ten SMD servers (every third machine) and the Cisco BGP
fabric; the calibration study sweeps the false-alarm budget on all 28 SMD servers, PSM and Cisco BGP.
"""
from __future__ import annotations

import numpy as np

from common import ResultLog, base_parser, log, smd_subset

from cares import CARES, minmax_scale
from cares.baselines import get_detector
from cares.benchmark import ALPHA, PERTURBATIONS, run_baseline, run_cares
from cares.datasets import entities, load
from cares.metrics import event_metrics
from cares.thresholds import quantile_threshold, spot_alarms

ABLATIONS = {
    "w/o global channel": dict(global_channel=None),
    "w/o KPI channels": dict(global_weight=0.999),
    "Mahalanobis global channel": dict(global_channel="mahalanobis"),
    "+ per-KPI EVT": dict(kpi_evt=True),
    "w/o EVT": dict(evt=False),
    "w/o conformal (Gaussian p)": dict(conformal=False),
    "Fisher fusion (KPI)": dict(fusion="fisher"),
    "Bonferroni fusion (KPI)": dict(fusion="bonferroni"),
    "w/o adaptive recal.": dict(adaptive=False),
    "w/o local scale": dict(local_scale=False),
    "w/o factors": dict(use_factors=False),
    "+ multi-scale scan": dict(temporal="scan"),
    "+ CUSUM e-detector": dict(temporal="cusum", cusum_cap=10.0),
}

SENSITIVITY = ([("alpha", a) for a in (0.001, 0.02)] + [("lags", v) for v in (4, 32)] + [("factors", v) for v in (2, 16)]
               + [("global_weight", v) for v in (0.2, 0.8)] + [("quarantine", v) for v in (0, 128)]
               + [("buffer", v) for v in (1000, 8000)] + [("evt_tail", v) for v in (0.02, 0.10)])

ROBUSTNESS_BASELINES = ["FARX-L2", "PCA", "IForest", "ECOD", "VAC-FF-Alarm", "TCN-VAE-EVT"]
ALPHAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]


def _smd_servers(args):
    return smd_subset()[:2] if args.quick else smd_subset()


def study_entities(args):
    for ent in _smd_servers(args):
        yield "smd", ent, load("smd", ent, args.data_dir)
    if not args.quick:
        yield "cisco", "fabric", load("cisco", None, args.data_dir)


def ablation(args):
    out = ResultLog(f"{args.out}/ablation.jsonl")
    for dname, ent, ds in study_entities(args):
        for tag, cfg in [("CARES (full)", {})] + list(ABLATIONS.items()):
            if not out.has(dataset=dname, entity=ent, method="CARES", tag=tag):
                r = run_cares(ds, **cfg)
                out.write(dict(r, dataset=dname, entity=ent, method="CARES", tag=tag))
        log(f"ablation {dname} {ent} done")


def sensitivity(args):
    out = ResultLog(f"{args.out}/sensitivity.jsonl")
    for dname, ent, ds in study_entities(args):
        for param, value in SENSITIVITY:
            tag = f"{param}={value}"
            if not out.has(dataset=dname, entity=ent, method="CARES", tag=tag):
                r = run_cares(ds, **{param: value})
                out.write(dict(r, dataset=dname, entity=ent, method="CARES", tag=tag, param=param, value=value))
        log(f"sensitivity {dname} {ent} done")


def robustness(args):
    out = ResultLog(f"{args.out}/robustness.jsonl")
    for ent in _smd_servers(args):
        ds = load("smd", ent, args.data_dir)
        for tag, f in PERTURBATIONS.items():
            if not out.has(dataset="smd", entity=ent, method="CARES", tag=tag):
                out.write(dict(run_cares(ds, perturb=f), dataset="smd", entity=ent, method="CARES", tag=tag))
            for name in ROBUSTNESS_BASELINES:
                if out.has(dataset="smd", entity=ent, method=name, tag=tag):
                    continue
                for method, r, _ in run_baseline(ds, name, perturb=f):
                    if method == name:
                        out.write(dict(r, dataset="smd", entity=ent, method=name, tag=tag))
        log(f"robustness {ent} done")


def calibration(args):
    """Realised false-alarm rate, event recall and Fc1 as functions of the budget alpha."""
    out = ResultLog(f"{args.out}/calibration.jsonl", key=("dataset", "entity", "method", "alpha"))
    for dname in (("smd",) if args.quick else ("smd", "psm", "cisco")):
        for ent in (_smd_servers(args) if args.quick else entities(dname)):
            if out.has(dataset=dname, entity=ent, method="TCN-VAE-EVT", alpha=ALPHAS[-1]):
                continue
            ds = load(dname, ent, args.data_dir)
            tr, te = minmax_scale(ds.train, ds.test)
            mask, y = ds.train_mask, ds.label

            def record(method, a, alarms):
                e = event_metrics(alarms, y)
                out.write(dict(dataset=dname, entity=ent, method=method, alpha=a,
                               FAR=e["FAR"], Re=e["Re"], Fc1=e["Fc1"], Pt=e["Pt"]))

            for a in ALPHAS:
                m = CARES(alpha=a).fit(tr, mask)
                record("CARES", a, m.score(te) >= m.threshold_)
            n_fit = int(0.8 * len(tr))
            mfit = None if mask is None else mask[:n_fit]
            farx = get_detector("FARX-L2").fit(tr[:n_fit], mfit)
            sv = farx.score(tr[n_fit:], context=tr[:n_fit])
            sv = sv if mask is None else sv[mask[n_fit:]]
            st = farx.score(te, context=tr)
            vac = get_detector("VAC-FF-Alarm").fit(tr, mask)
            vac.score(te)
            tcn = get_detector("TCN-VAE-EVT", max_train=12000 if dname == "cisco" else 20000).fit(tr[:n_fit], mfit)
            tv = tcn.score(tr[n_fit:], context=tr[:n_fit])
            tv = tv if mask is None else tv[mask[n_fit:]]
            tt = tcn.score(te, context=tr)
            for a in ALPHAS:
                record("FARX-L2", a, st >= quantile_threshold(sv, a))
                record("FARX-L2 (SPOT thr.)", a, spot_alarms(sv, st, q=a))
                record("VAC-FF-Alarm", a, vac.alarms(a))
                record("TCN-VAE-EVT", a, spot_alarms(tv, tt, q=a))
            log(f"calibration {dname} {ent} done")


def main():
    p = base_parser(__doc__)
    p.add_argument("study", choices=["ablation", "sensitivity", "robustness", "calibration"])
    p.add_argument("--quick", action="store_true", help="two SMD servers only (smoke test)")
    args = p.parse_args()
    {"ablation": ablation, "sensitivity": sensitivity, "robustness": robustness, "calibration": calibration}[args.study](args)


if __name__ == "__main__":
    main()
