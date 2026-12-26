"""Evaluate CARES and two baselines on one server of the Server Machine Dataset (downloaded on first use)."""
from cares.benchmark import run_baseline, run_cares
from cares.datasets import load_smd

ds = load_smd("machine-1-1")
print(ds)

rows = [("CARES", run_cares(ds))]
for name in ("FARX-L2", "PCA"):
    rows += [(method, res) for method, res, _ in run_baseline(ds, name)]

keys = ["Fc1", "Re", "Pt", "FAR", "AUCPR", "HR@100"]
print(f"\n{'method':22s}" + "".join(f"{k:>9s}" for k in keys))
for name, r in rows:
    print(f"{name:22s}" + "".join(f"{r[k]:9.3f}" if k in r else f"{'-':>9s}" for k in keys))
