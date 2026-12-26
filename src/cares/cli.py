"""Command-line interface: ``cares {score,evaluate,download}``."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _read_table(path, index_col):
    import pandas as pd
    if isinstance(index_col, str) and index_col.isdigit():
        index_col = int(index_col)
    if index_col in ("none", "None", ""):
        index_col = None
    df = pd.read_csv(path, index_col=index_col)
    num = df.select_dtypes("number")
    dropped = [c for c in df.columns if c not in num.columns]
    if dropped:
        print(f"ignoring non-numeric columns in {path}: {', '.join(map(str, dropped))}", file=sys.stderr)
    return num.ffill().bfill()


def cmd_score(args):
    import pandas as pd
    from . import CARES, CARESConfig, MinMaxScaler
    train = _read_table(args.train, args.index_col)
    test = _read_table(args.test, args.index_col)
    missing = [c for c in train.columns if c not in test.columns]
    if missing:
        raise SystemExit(f"test file lacks columns: {', '.join(map(str, missing))}")
    test = test[train.columns]
    overrides = json.loads(args.config) if args.config else {}
    cfg = CARESConfig().replace(alpha=args.alpha, **overrides)
    scaler = MinMaxScaler().fit(train.values)
    cols = [str(c) for c in train.columns]
    model = CARES(cfg).fit(pd.DataFrame(scaler.transform(train.values), columns=cols))
    res = model.score(pd.DataFrame(scaler.transform(test.values), columns=cols), return_details=True)
    out = res.to_frame(index=test.index)
    top = np.argmax(np.where(res.active, res.kpi_evidence, -np.inf), 1)
    out["top_kpi"] = [model.columns_[j] for j in top]
    out.to_csv(args.output)
    eps = res.episodes()
    print(f"scored {len(test)} rows, threshold {res.threshold:.3f}, {int(res.alarms.sum())} alarmed rows in {len(eps)} episodes")
    for s, e in eps[:args.show]:
        kpis = ", ".join(f"{k} ({v:.1f})" for k, v in res.explain(s, e, top_k=3))
        print(f"  {test.index[s]} .. {test.index[e - 1]}: {kpis}")
    if args.save_model:
        model.save(args.save_model)
    print(f"wrote {args.output}")


def cmd_evaluate(args):
    from .benchmark import run_baseline, run_cares
    from .datasets import entities, load
    ents = entities(args.dataset) if args.entity == "all" else [args.entity or entities(args.dataset)[0]]
    keys = ["Fc1", "Re", "Pt", "AffF1", "FAR", "AUCPR", "bestFc1", "HR@100", "Top1", "runtime"]
    rows = []
    for ent in ents:
        ds = load(args.dataset, ent, args.data_dir)
        for method in args.methods.split(","):
            if method == "CARES":
                results = [("CARES", run_cares(ds, alpha=args.alpha))]
            else:
                results = [(n, r) for n, r, _ in run_baseline(ds, method, alpha=args.alpha)]
            for name, r in results:
                rows.append((ent, name, r))
                vals = "  ".join(f"{k}={r[k]:.3f}" for k in keys if k in r and r[k] == r[k])
                print(f"{ent:14s} {name:22s} {vals}", flush=True)


def cmd_download(args):
    from .datasets import build_cisco_bgp, load_psm, load_smd, smd_machines
    targets = ["smd", "psm", "cisco"] if args.dataset == "all" else [args.dataset]
    for t in targets:
        if t == "smd":
            for m in smd_machines():
                load_smd(m, args.data_dir)
        elif t == "psm":
            load_psm(args.data_dir)
        elif t == "cisco":
            build_cisco_bgp(args.data_dir)
    print("done")


def main(argv=None):
    p = argparse.ArgumentParser(prog="cares", description="Conformal adaptive risk estimation for multivariate telemetry.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("score", help="fit on a training CSV and score a test CSV")
    s.add_argument("train")
    s.add_argument("test")
    s.add_argument("-o", "--output", default="risk.csv")
    s.add_argument("--alpha", type=float, default=0.005, help="false-alarm budget (default 0.005)")
    s.add_argument("--index-col", default="0", help="index column of the CSV files: position, name or 'none' (default: 0)")
    s.add_argument("--config", help="JSON object with CARES parameters, e.g. '{\"lags\": 8}'")
    s.add_argument("--show", type=int, default=10, help="number of alarm episodes to print")
    s.add_argument("--save-model", help="path to store the fitted model")
    s.set_defaults(func=cmd_score)

    e = sub.add_parser("evaluate", help="evaluate detectors on a public benchmark")
    e.add_argument("dataset", choices=["smd", "psm", "cisco"])
    e.add_argument("--entity", help="entity id or 'all' (default: first entity)")
    e.add_argument("--methods", default="CARES", help="comma-separated list, e.g. CARES,FARX-L2,PCA")
    e.add_argument("--alpha", type=float, default=0.005)
    e.add_argument("--data-dir")
    e.set_defaults(func=cmd_evaluate)

    d = sub.add_parser("download", help="download a public benchmark")
    d.add_argument("dataset", choices=["smd", "psm", "cisco", "all"])
    d.add_argument("--data-dir")
    d.set_defaults(func=cmd_download)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
