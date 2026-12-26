"""Tables and figures from the experiment logs.

    python experiments/report.py            # everything that has been computed
    python experiments/report.py --case     # also the Cisco BGP case-study figure

Tables are written to ``<out>/tables`` (CSV and Markdown), figures to ``<out>/figures``.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import base_parser, read_jsonl

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"CARES": "#c0392b", "FARX-L2": "#2c7fb8", "PCA": "#41ab5d", "IForest": "#8c6bb1", "ECOD": "#fd8d3c",
          "USAD": "#7f7f7f", "LSTM-NDT": "#bcbd22", "TranAD": "#17becf", "VAC-FF-Alarm": "#e377c2", "TCN-VAE-EVT": "#8c564b"}
SHORT = {"FARX-L2 (SPOT thr.)": "FARX-L2+SPOT", "LSTM-NDT (NDT thr.)": "LSTM-NDT+NDT"}
ORDER = ["CARES", "VAC-FF-Alarm", "FARX-L2", "FARX-L2 (SPOT thr.)", "PCA", "ECOD", "USAD", "LSTM-NDT",
         "LSTM-NDT (NDT thr.)", "TranAD", "TCN-VAE-EVT", "IForest"]
METRICS = ["Fc1", "Re", "Pt", "AffF1", "FAR", "FAday", "delay", "AUCPR", "AUROC", "bestFc1", "R@5", "HR@100", "HR@150",
           "Top1", "Top3", "runtime"]


def _color(m):
    return COLORS.get(m.split(" (")[0], "#999999")


def _frame(rows, keys):
    df = pd.DataFrame(rows)
    return df.drop_duplicates([k for k in keys if k in df], keep="last") if len(df) else df


def _markdown(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [("–" if v != v else floatfmt.format(v)) if isinstance(v, float) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main_tables(out: Path):
    rows = sum((read_jsonl(out / f"main_{d}.jsonl") for d in ("smd", "psm", "cisco")), [])
    if not rows:
        return None
    df = _frame(rows, ["dataset", "entity", "method"])
    cols = [c for c in METRICS if c in df]
    g = df.groupby(["dataset", "method"])[cols].mean()
    g["entities"] = df.groupby(["dataset", "method"]).size()
    g = g.reset_index()
    g["order"] = g.method.map({m: i for i, m in enumerate(ORDER)}).fillna(99)
    g = g.sort_values(["dataset", "order"]).drop(columns="order")
    g.to_csv(out / "tables" / "main_results.csv", index=False)
    with open(out / "tables" / "main_results.md", "w") as f:
        for dname, sub in g.groupby("dataset", sort=False):
            keep = ["method"] + [c for c in ["Fc1", "Re", "AffF1", "FAR", "AUCPR", "bestFc1", "HR@100", "Top1"]
                                 if c in sub and sub[c].notna().any()]
            f.write(f"### {dname}\n\n" + _markdown(sub[keep]) + "\n")
    smd = df[df.dataset == "smd"]
    if len(smd):
        smd.groupby("method")["FAR"].agg(["median", "std", "max"]).to_csv(out / "tables" / "smd_far_spread.csv")
    return df


def fig_far(out: Path, df):
    smd = df[df.dataset == "smd"] if df is not None else pd.DataFrame()
    calib = _frame(read_jsonl(out / "calibration.jsonl"), ["dataset", "entity", "method", "alpha"])
    if not len(smd) and not len(calib):
        return
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.62, wspace=0.42)
    if len(smd):
        order = [m for m in ORDER if m in set(smd.method) and m != "IForest"]
        ax = fig.add_subplot(gs[0, :])
        bp = ax.boxplot([np.clip(smd[smd.method == m].FAR.values, 1e-4, 1) for m in order], patch_artist=True, widths=0.6,
                        flierprops=dict(markersize=2.5))
        for box, m in zip(bp["boxes"], order):
            box.set_facecolor(_color(m))
            box.set_alpha(0.75)
        ax.axhline(0.005, color="k", ls="--", lw=1)
        ax.set_yscale("log")
        ax.set_ylabel("Empirical FAR")
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels([SHORT.get(o, o) for o in order], rotation=25, ha="right", fontsize=7.5)
        ax.set_title(r"(a) False-alarm rate across the SMD servers at $\alpha$ = 0.005", fontsize=9)
    if len(calib):
        c = calib[calib.dataset == "smd"]
        a_ = np.array(sorted(c.alpha.unique()))
        axs = [fig.add_subplot(gs[1, i]) for i in range(3)]
        for m in ["CARES", "VAC-FF-Alarm", "FARX-L2", "FARX-L2 (SPOT thr.)", "TCN-VAE-EVT"]:
            q = c[c.method == m].groupby("alpha")
            if not len(c[c.method == m]):
                continue
            kw = dict(marker="o", ms=2.5, color=_color(m), ls="--" if "SPOT" in m else "-", lw=1.8 if m == "CARES" else 1.1)
            axs[0].plot(a_, np.maximum(q.FAR.median().reindex(a_).values, 1e-4), label=SHORT.get(m, m), **kw)
            axs[1].plot(a_, np.maximum(q.FAR.max().reindex(a_).values, 1e-4), **kw)
            axs[2].plot(a_, q.Fc1.mean().reindex(a_).values, **kw)
        for k in (0, 1):
            axs[k].plot(a_, a_, color="k", lw=0.8, ls=":")
            axs[k].set_yscale("log")
        for k, (yl, tt) in enumerate([("Median FAR", "(b) Median realised FAR"), ("Worst-case FAR", "(c) Worst server"),
                                      ("Fc1 (mean)", "(d) Fc1")]):
            axs[k].set_xscale("log")
            axs[k].set_xlabel(r"Target budget $\alpha$", fontsize=8)
            axs[k].set_ylabel(yl, fontsize=8)
            axs[k].set_title(tt, fontsize=8.5)
            axs[k].tick_params(labelsize=7)
        axs[2].set_ylim(0, 0.7)
        axs[0].legend(fontsize=5.6, loc="upper left")
        c.groupby(["method", "alpha"])[["FAR", "Re", "Fc1"]].agg(["median", "mean", "max"]).to_csv(out / "tables" / "calibration.csv")
    fig.savefig(out / "figures" / "far_calibration.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig_operating_characteristics(out: Path, data_dir):
    from cares.datasets import entities, load
    from cares.metrics import operating_characteristics
    budgets = {"smd": [0.5, 1, 2, 3, 5, 10, 20], "psm": [0.5, 1, 2, 3, 5, 10, 20], "cisco": [0.25, 0.5, 1, 2, 5, 10]}
    per_hour = {"cisco": 720}
    curves = {}
    for dname in ("smd", "psm", "cisco"):
        sdir = out / "scores" / dname
        if not sdir.is_dir():
            continue
        res = {}
        for m in ["CARES", "VAC-FF-Alarm", "FARX-L2", "PCA", "ECOD", "USAD", "LSTM-NDT", "TranAD", "TCN-VAE-EVT"]:
            rec = []
            for ent in entities(dname):
                fn = sdir / f"{ent}__{m}.npz"
                if not fn.exists():
                    continue
                ds = load(dname, ent)
                spd = per_hour.get(dname, ds.steps_per_day)
                oc, _ = operating_characteristics(np.load(fn)["test"], ds.label, spd, budgets[dname], q0=0.2 if dname == "psm" else 0.8)
                rec.append([oc[f"R@{b}"] for b in budgets[dname]])
            if rec:
                res[m] = np.mean(rec, 0)
        curves[dname] = res
    if not curves:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    rows = []
    for ax, dname in zip(axes, ("smd", "psm", "cisco")):
        for m, r in curves.get(dname, {}).items():
            ax.plot(budgets[dname], r, marker="o", ms=3, lw=1.8 if m == "CARES" else 1.0, color=_color(m), label=m)
            rows += [dict(dataset=dname, method=m, budget=b, recall=v) for b, v in zip(budgets[dname], r)]
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(dname.upper())
        ax.set_xlabel("False-alarm episodes per " + ("hour" if dname == "cisco" else "day"))
    axes[0].set_ylabel("Event recall")
    axes[0].legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "figures" / "operating_characteristics.png", dpi=220)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "tables" / "operating_characteristics.csv", index=False)


def study_tables(out: Path):
    abl = _frame(read_jsonl(out / "ablation.jsonl"), ["dataset", "entity", "tag"])
    if len(abl):
        t = abl.groupby(["dataset", "tag"])[["Fc1", "AUCPR", "bestFc1", "FAR"]].mean().reset_index()
        t.to_csv(out / "tables" / "ablation.csv", index=False)
        with open(out / "tables" / "ablation.md", "w") as f:
            f.write(_markdown(t))
    sens = _frame(read_jsonl(out / "sensitivity.jsonl"), ["dataset", "entity", "tag"])
    if len(sens):
        full = _frame(read_jsonl(out / "ablation.jsonl"), ["dataset", "entity", "tag"])
        t = sens.groupby(["dataset", "param", "value"])[["Fc1", "AUCPR", "FAR"]].mean().reset_index()
        t.to_csv(out / "tables" / "sensitivity.csv", index=False)
        params = list(dict.fromkeys(t.param))
        fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6))
        from cares import CARESConfig
        defaults = CARESConfig().to_dict()
        for ax, prm in zip(axes.ravel(), params):
            for dname, col in (("smd", "#c0392b"), ("cisco", "#2c7fb8")):
                s = t[(t.param == prm) & (t.dataset == dname)]
                if len(full):
                    base = full[(full.dataset == dname) & (full.tag == "CARES (full)")]
                    s = pd.concat([s, pd.DataFrame([dict(value=defaults[prm], Fc1=base.Fc1.mean(), AUCPR=base.AUCPR.mean())])])
                s = s.sort_values("value")
                ax.plot(s.value, s.Fc1, marker="o", ms=3, color=col, label=f"{dname} Fc1")
                ax.plot(s.value, s.AUCPR, marker="s", ms=3, ls="--", color=col, label=f"{dname} AUC-PR")
            ax.axvline(defaults[prm], color="k", lw=0.6, ls=":")
            if prm != "global_weight":
                ax.set_xscale("symlog" if prm == "quarantine" else "log")
            ax.set_title(prm, fontsize=8.5)
            ax.set_ylim(0, 1)
        for ax in axes.ravel()[len(params):]:
            ax.axis("off")
        axes[0, 0].legend(fontsize=5.8, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / "figures" / "sensitivity.png", dpi=220)
        plt.close(fig)
    rob = _frame(read_jsonl(out / "robustness.jsonl"), ["dataset", "entity", "method", "tag"])
    if len(rob):
        main = _frame(read_jsonl(out / "main_smd.jsonl"), ["dataset", "entity", "method"])
        clean = main[main.entity.isin(set(rob.entity)) & main.method.isin(set(rob.method))].assign(tag="clean")
        t = pd.concat([clean, rob]).groupby(["tag", "method"])[["Fc1", "AUCPR", "FAR"]].mean().reset_index()
        t.to_csv(out / "tables" / "robustness.csv", index=False)
        order = ["clean", "noise 0.05", "missing 30%", "drift mild", "drift strong"]
        ms = [m for m in ["CARES", "VAC-FF-Alarm", "TCN-VAE-EVT", "FARX-L2", "PCA", "ECOD"] if m in set(t.method)]
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5))
        w = 0.8 / max(1, len(ms))
        for ax, k in zip(axes, ["Fc1", "FAR"]):
            for i, m in enumerate(ms):
                vals = [t[(t.tag == tg) & (t.method == m)][k].mean() for tg in order]
                ax.bar(np.arange(len(order)) + (i - (len(ms) - 1) / 2) * w, vals, w, color=_color(m), label=m)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels(order, rotation=20, ha="right")
            ax.set_ylabel(k)
            if k == "FAR":
                ax.set_yscale("log")
                ax.axhline(0.005, color="k", ls="--", lw=0.8)
        axes[0].legend(fontsize=6.5, ncol=2)
        fig.tight_layout()
        fig.savefig(out / "figures" / "robustness.png", dpi=220)
        plt.close(fig)


def fig_case(out: Path, data_dir):
    """Two hours of Cisco BGP test telemetry: CARES risk, FARX-L2 energy and per-device evidence."""
    from cares import CARES, minmax_scale
    from cares.baselines import get_detector
    from cares.benchmark import ALPHA
    from cares.datasets import load_cisco_bgp
    ds = load_cisco_bgp(data_dir)
    tr, te = minmax_scale(ds.train, ds.test)
    model = CARES().fit(tr, ds.train_mask)
    res = model.score(te, return_details=True)
    n_fit = int(0.8 * len(tr))
    farx = get_detector("FARX-L2").fit(tr[:n_fit], ds.train_mask[:n_fit])
    fthr = np.quantile(farx.score(tr[n_fit:], context=tr[:n_fit])[ds.train_mask[n_fit:]], 1 - ALPHA)
    fs = farx.score(te, context=tr)
    ev = ds.events
    s0 = ev[10]["start"] - 120
    s1 = s0 + 1440
    tt = (np.arange(s0, s1) - s0) * 5 / 60
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.2), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1.1, 1.6]))
    for ax, series, thr, lab in ((axes[0], res.risk, res.threshold, "CARES risk\n$-\\log_{10} p_t$"),
                                 (axes[1], fs, fthr, "FARX-L2\nresidual energy")):
        ax.plot(tt, series[s0:s1], lw=0.7, color="#c0392b" if ax is axes[0] else "#2c7fb8")
        ax.axhline(thr, color="k", ls="--", lw=0.8)
        for e in ev:
            if s0 <= e["start"] < s1:
                ax.axvspan((e["start"] - s0) * 5 / 60, (e["start"] + ds.event_window - s0) * 5 / 60, color="orange", alpha=0.35)
        ax.set_ylabel(lab, fontsize=8)
    axes[1].set_yscale("log")
    devices = np.unique(ds.groups)
    M = np.stack([np.where(res.active[ds.groups == g], res.kpi_evidence[s0:s1, ds.groups == g], 0).max(1) for g in devices])
    im = axes[2].imshow(np.clip(M, 0, 6), aspect="auto", cmap="magma", extent=[tt[0], tt[-1], len(devices) - 0.5, -0.5])
    axes[2].set_yticks(range(len(devices)))
    axes[2].set_yticklabels(devices, fontsize=6.5)
    for e in ev:
        if s0 <= e["start"] < s1:
            axes[2].plot((e["start"] - s0) * 5 / 60, list(devices).index(e["group"]), marker=">", color="cyan", ms=5)
    axes[2].set_xlabel("Time (minutes)")
    fig.colorbar(im, ax=axes[2], fraction=0.025, pad=0.01).set_label("max KPI $-\\log_{10} p$", fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "figures" / "case_study_cisco.png", dpi=220)
    plt.close(fig)


def main():
    p = base_parser(__doc__)
    p.add_argument("--case", action="store_true", help="also draw the Cisco BGP case study")
    args = p.parse_args()
    out = Path(args.out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    if args.data_dir:
        os.environ["CARES_DATA"] = args.data_dir
    df = main_tables(out)
    fig_far(out, df)
    fig_operating_characteristics(out, args.data_dir)
    study_tables(out)
    if args.case:
        fig_case(out, args.data_dir)
    print(f"tables in {out / 'tables'}, figures in {out / 'figures'}")


if __name__ == "__main__":
    main()
