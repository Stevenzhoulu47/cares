"""Main comparison of CARES with the baselines on SMD, PSM and the Cisco BGP benchmark.

    python experiments/benchmark.py --dataset smd
    python experiments/benchmark.py --dataset cisco --methods CARES,FARX-L2,PCA

Writes ``<out>/main_<dataset>.jsonl`` (one line per entity and method) and the test scores to
``<out>/scores/<dataset>/<entity>__<method>.npz``. Finished runs are skipped when restarted.
"""
from __future__ import annotations

import os

import numpy as np

from common import DATASETS, ResultLog, base_parser, log

from cares.benchmark import ALPHA, BASELINES, run_baseline, run_cares
from cares.datasets import entities, load


def main():
    p = base_parser(__doc__)
    p.add_argument("--dataset", choices=DATASETS + ("all",), default="all")
    p.add_argument("--methods", default=",".join(["CARES"] + BASELINES))
    p.add_argument("--entities", default=None, help="comma-separated subset of entities")
    p.add_argument("--alpha", type=float, default=ALPHA)
    args = p.parse_args()
    methods = args.methods.split(",")
    for dname in (DATASETS if args.dataset == "all" else (args.dataset,)):
        res_log = ResultLog(f"{args.out}/main_{dname}.jsonl")
        score_dir = f"{args.out}/scores/{dname}"
        os.makedirs(score_dir, exist_ok=True)
        ents = args.entities.split(",") if args.entities else entities(dname)
        for ent in ents:
            ds = load(dname, ent, args.data_dir)
            for method in methods:
                if res_log.has(dataset=dname, entity=ent, method=method, tag=None):
                    continue
                if method == "CARES":
                    r, scores = run_cares(ds, alpha=args.alpha, return_scores=True)
                    outputs = [("CARES", r, scores)]
                else:
                    outputs = run_baseline(ds, method, alpha=args.alpha)
                for name, r, scores in outputs:
                    r.update(dataset=dname, entity=ent, method=name)
                    res_log.write(r)
                    np.savez_compressed(f"{score_dir}/{ent}__{name.replace(' ', '_')}.npz", **scores)
                    log(f"{dname:6s} {ent:12s} {name:22s} Fc1={r['Fc1']:.3f} FAR={r['FAR']:.4f} "
                        f"AUC-PR={r['AUCPR']:.3f} ({r.get('runtime', 0):.1f}s)")


if __name__ == "__main__":
    main()
