# Reproducing the experiments

## Setup

```bash
pip install -e ".[all]"
pip install "affiliation @ git+https://github.com/ahstat/affiliation-metrics-py"
export CARES_DATA=/path/to/data        # optional, default ~/.cache/cares
cares download all                     # about 200 MB in total
```

## Protocol

* **Scaling.** Every entity is min-max scaled with the statistics of its training series.
* **CARES.** Fitted on the training series with the default `CARESConfig` (same configuration for all datasets).
  The alarm threshold is the `1 - alpha` quantile of the validation risk.
* **Baselines.** Trained on the first 80% of the training series. The threshold is the `1 - alpha` quantile of their
  scores on the remaining 20%. The native thresholding rules of the original methods are also reported:
  SPOT for FARX-L2, non-parametric dynamic thresholds for LSTM-NDT, SPOT for TCN-VAE-EVT, and rolling conformal
  p-values for VAC-FF-Alarm, which uses its own 60/40 temporal split.
* **Cisco BGP.** All detectors are trained on normal time steps only. Fault windows plus a two-minute guard band
  are masked.
* **Budget.** `alpha = 0.005` unless stated otherwise. Test labels are used only for evaluation.
* **Metrics.** No point adjustment. Event recall, point precision and Fc1; affiliation F1; detection delay;
  empirical false-alarm rate on normal points; false-alarm episodes per day; AUC-PR, AUROC and best Fc1
  (threshold-free); event recall under a budget of false-alarm episodes (operating characteristics); HitRate@100%
  and @150% on SMD interpretation labels; Top-1 and Top-3 accuracy for the origin device of Cisco BGP faults.
* **Study subsets.** Ablation, sensitivity and robustness use every third SMD server (ten servers) and the Cisco
  fabric. The calibration study uses all 28 SMD servers, PSM and the Cisco fabric.

## Commands and run times

Run times were measured on a single CPU core.

| Command | Output | Time |
|---|---|---|
| `python experiments/benchmark.py --dataset smd` | `results/main_smd.jsonl`, scores | about 55 min (deep baselines dominate) |
| `python experiments/benchmark.py --dataset psm` | `results/main_psm.jsonl` | about 3 min |
| `python experiments/benchmark.py --dataset cisco` | `results/main_cisco.jsonl` | about 5 min |
| `python experiments/studies.py ablation` | `results/ablation.jsonl` | about 6 min |
| `python experiments/studies.py sensitivity` | `results/sensitivity.jsonl` | about 6 min |
| `python experiments/studies.py robustness` | `results/robustness.jsonl` | about 35 min |
| `python experiments/studies.py calibration` | `results/calibration.jsonl` | about 25 min |
| `python experiments/report.py --case` | `results/tables/*`, `results/figures/*` | about 2 min |

CARES alone takes about 1.3 s per SMD server, 6.6 s for PSM and 7.6 s for the Cisco fabric. To evaluate only some
detectors, pass `--methods`, for example `--methods CARES,FARX-L2,PCA,VAC-FF-Alarm`.

## Outputs of `report.py`

| File | Content |
|---|---|
| `tables/main_results.csv`, `tables/main_results.md` | mean metrics per dataset and detector |
| `tables/smd_far_spread.csv` | median, standard deviation and maximum false-alarm rate across SMD servers |
| `tables/calibration.csv` | realised false-alarm rate, event recall and Fc1 per budget |
| `tables/operating_characteristics.csv` | event recall per false-alarm episode budget |
| `tables/ablation.csv`, `tables/sensitivity.csv`, `tables/robustness.csv` | study results |
| `figures/far_calibration.png` | false-alarm rate across servers and against the budget |
| `figures/operating_characteristics.png` | event recall versus false-alarm episodes |
| `figures/sensitivity.png`, `figures/robustness.png` | study figures |
| `figures/case_study_cisco.png` | two hours of BGP telemetry with risk and per-device evidence |

## Determinism

CARES and the NumPy and scikit-learn baselines are bit-for-bit reproducible. The calibration randomisation is
seeded, and the generator state is restored at the start of every scoring call. The JAX baselines are seeded
too, but float32 accumulation order on CPUs depends on the number of threads. Their metrics can therefore differ
in the third or fourth decimal between machines.
