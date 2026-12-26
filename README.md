# CARES

**Conformal Adaptive Risk Estimation for multivariate telemetry.**

CARES turns streams of operational metrics (router counters, server KPIs, service health signals) into a
calibrated fault risk. It answers three questions an operations team asks of every alarm: how unusual the
current state is, whether the alarm rate matches the budget the team can handle, and which KPIs and
which devices are responsible.

The method combines a scalable multivariate forecaster with a calibrated evidence layer:

1. **FARX forecaster.** A factor-augmented ridge autoregression predicts every KPI one step ahead from its own lags
   and a few common factors. It is solved in closed form and is linear in the number of KPIs.
2. **Local evidence.** Residuals, normalised by a winsorised volatility estimate, become per-KPI conformal
   p-values. They are scale-free, so KPIs with different units and volatilities are directly comparable.
3. **Global evidence.** The residual energy of the whole KPI vector becomes a conformal p-value whose upper tail
   is extended with a generalised Pareto distribution, so extreme deviations keep their magnitude.
4. **Dependence-robust fusion.** Both kinds of evidence are combined with the Cauchy combination rule, whose tail
   remains accurate under arbitrary correlation among KPIs. The risk is `-log10 p`.
5. **Adaptive calibration.** The alarm threshold realises a false-alarm budget `alpha` on held-out normal data.
   During operation, calibration buffers are refreshed with low-risk observations that are far from any
   alarm, so the reference distribution follows benign drift without absorbing faults.

The package also provides a streaming monitor with output identical to batch scoring, KPI- and
device-level attribution, nine baseline detectors behind a common interface, loaders for three public
benchmarks, evaluation metrics designed for alarm streams, and scripts that reproduce every table and
figure of the accompanying study.

## Installation

```bash
git clone <repository-url> cares && cd cares
pip install -e .                  # core: numpy, scipy, scikit-learn, pandas
pip install -e ".[all]"           # plus deep baselines (JAX), ECOD (pyod), plotting and tests
```

Affiliation metrics use the reference implementation, which is installed separately:

```bash
pip install "affiliation @ git+https://github.com/ahstat/affiliation-metrics-py"
```

Python 3.9 or newer is required.

## Quick start

```python
import pandas as pd
from cares import CARES, minmax_scale
from cares.synthetic import make_telemetry

data = make_telemetry(seed=3)                     # four devices, 24 KPIs, eight injected faults
train, test = minmax_scale(data.train, data.test)
train = pd.DataFrame(train, columns=data.kpi_names)
test = pd.DataFrame(test, columns=data.kpi_names)

model = CARES(alpha=0.005).fit(train)             # false-alarm budget: 0.5% of normal time steps
result = model.score(test, return_details=True)

for start, end in result.episodes(merge_gap=10):
    device, _ = result.localise(data.groups, start, end)[0]
    print(start, end, device, result.explain(start, end, top_k=3))
```

`result` holds the risk, the fused p-value, the alarms, the per-KPI evidence `-log10 p` and the forecast
residuals. `model.score(X)` without `return_details` returns the risk vector, and `model.predict(X)` returns
the alarms. Scoring is deterministic: repeated calls on the same input give identical results.

If parts of the training series are known to be abnormal, pass a boolean `mask` to `fit`; those
steps are excluded from the regression targets, the calibration buffers and the threshold.

### Streaming

```python
from cares import StreamingMonitor

monitor = StreamingMonitor(model)
for x in live_feed:                  # one observation (vector of KPIs) at a time
    step = monitor.update(x)
    if step.alarm:
        handle(step.t, step.risk, step.kpi_evidence)
```

The monitor refreshes its calibration buffers at the same block boundaries as batch scoring, so
feeding a series row by row reproduces `model.score` on that series up to floating-point rounding
(about 0.4 ms per step for 40 KPIs on one CPU core).

### Command line

```bash
cares score train.csv test.csv -o risk.csv --alpha 0.005      # CSV in, risk / p-value / alarm / top KPI out
cares evaluate smd --entity machine-1-1 --methods CARES,FARX-L2,PCA
cares download all                                             # SMD, PSM and the Cisco BGP benchmark
```

`cares score` uses the first CSV column as the index (`--index-col` to change), ignores non-numeric
columns, prints the alarm episodes with their strongest KPIs and can store the fitted model
(`--save-model`). Any parameter can be passed as JSON: `--config '{"lags": 8, "quarantine": 64}'`.

## Configuration

All hyper-parameters live in `cares.CARESConfig` and can be passed as keyword arguments to `CARES`. The
defaults are used unchanged for every dataset in the experiments.

| Parameter | Default | Meaning |
|---|---|---|
| `alpha` | 0.005 | target fraction of normal time steps that raise an alarm |
| `lags`, `factors`, `factor_lags`, `ridge` | 16, 8, 4, 1.0 | FARX forecaster |
| `fit_frac`, `cal_frac` | 0.6, 0.2 | chronological split of the training series (remainder: validation) |
| `local_scale`, `ewma` | True, 0.002 | winsorised EWMA volatility normalisation |
| `global_channel`, `global_weight` | `'l2'`, 0.5 | residual-energy channel (`'l2'`, `'mahalanobis'` or `None`) and its fusion weight |
| `evt`, `evt_tail`, `evt_mode`, `kpi_evt` | True, 0.05, `'tail'`, False | generalised Pareto tail of the global (and optionally per-KPI) p-values |
| `fusion`, `p_trunc` | `'cauchy'`, 0.99 | fusion rule (`cauchy`, `fisher`, `stouffer`, `bonferroni`, `hmp`, `brown`, `omnibus`) |
| `adaptive`, `block`, `buffer`, `quarantine` | True, 256, 4000, 32 | block-wise recalibration with quarantined low-risk observations |
| `min_support` | 20 | minimum number of distinct calibration scores for a KPI to be used |
| `temporal`, `scales`, `cusum_cap` | None, (1, 2, 4, 8, 16, 32), 10 | optional multi-scale scan or CUSUM e-detector |

A trained model is serialised with `model.save(path)` and restored with `CARES.load(path)`.

## Building blocks

The components can be used on their own:

```python
from cares import FARX, ConformalCalibrator, cauchy_combine
from cares.thresholds import SPOT, spot_alarms, ndt_alarms
from cares.metrics import event_metrics, operating_characteristics, hitrate, evaluate
```

* `FARX`: multivariate one-step forecaster with `fit`, `predict` and `residuals`.
* `ConformalCalibrator`: multi-channel conformal p-values with an optional Pareto tail and FIFO updates.
* `cauchy_combine`, `fisher_combine`, `stouffer_combine`, `bonferroni_combine`, `hmp_combine`, `brown_fisher`: p-value fusion.
* `SPOT`, `spot_alarms`, `ndt_alarms`, `quantile_threshold`: thresholds for arbitrary anomaly scores.
* `event_metrics`, `affiliation`, `threshold_free`, `operating_characteristics`, `hitrate`, `group_topk`: metrics
  for alarm streams without point adjustment.

## Baselines

`cares.baselines.get_detector(name)` returns a detector with `fit(X, mask=None)` and `score(X, context=None)`;
after scoring, `dim_scores_` holds per-KPI scores for attribution.

| Name | Family | Notes |
|---|---|---|
| `IForest` | isolation forest | scikit-learn |
| `ECOD` | empirical-CDF outlier detection | requires `pyod` |
| `PCA` | subspace method | squared prediction error outside the 95%-variance subspace |
| `FARX-L2` | forecasting | FARX residual energy; pair with SPOT for adaptive thresholds |
| `VAC-FF-Alarm` | volatility-adaptive conformal | multi-scale volatility and rolling conformal calibration on the FARX backbone |
| `USAD` | adversarial auto-encoders | JAX |
| `LSTM-NDT` | LSTM forecasting | JAX; pair with `ndt_alarms` for dynamic thresholds |
| `TranAD` | transformer | JAX |
| `TCN-VAE-EVT` | dual-channel TCN + VAE | JAX; pair with SPOT |

## Datasets

| Loader | Entities | KPIs | Sampling | Notes |
|---|---|---|---|---|
| `load_smd(machine)` | 28 servers | 38 | 1 min | Server Machine Dataset, with interpretation labels |
| `load_psm()` | 1 | 25 | 1 min | Pooled Server Metrics |
| `load_cisco_bgp()` | 1 fabric of 15 routers | 212 | 5 s | Cisco model-driven telemetry, 130 BGP clear operations with origin device |

Files are downloaded from the original public repositories on first use into `$CARES_DATA`
(default `~/.cache/cares`). The Cisco loader rebuilds the network-level KPI matrix from the raw
archive: it aligns records on a 5-second grid, differences counters, removes constant, duplicated and
sub-second timestamp fields, and labels every operation for 60 seconds. For this dataset each `Dataset`
carries the device of every KPI (`groups`) and the origin device of every fault (`events`).

## Results

Thresholds are derived from training data only, for a common budget `alpha = 0.005`. Fc1 combines
point precision with event recall, and AffF1 is the affiliation F1. The worst-server FAR is the largest
false-alarm rate on normal test points among the 28 SMD servers. Threshold variants are listed beneath
their parent detectors.

| Method | SMD Fc1 | SMD event recall | SMD AffF1 | SMD worst-server FAR | PSM Fc1 | PSM AffF1 | Cisco BGP Fc1 | Cisco BGP event recall |
|---|---|---|---|---|---|---|---|---|
| **CARES** | 0.481 | 0.882 | 0.775 | 0.083 | 0.620 | 0.810 | 0.749 | 1.000 |
| VAC-FF-Alarm | 0.328 | 0.851 | 0.768 | 0.005 | 0.497 | 0.708 | 0.678 | 0.740 |
| FARX-L2 | 0.482 | 0.873 | 0.767 | 0.880 | 0.615 | 0.731 | 0.763 | 1.000 |
| FARX-L2 + SPOT | 0.470 | 0.865 | 0.770 | 0.880 | 0.614 | 0.726 | 0.755 | 1.000 |
| TCN-VAE-EVT | 0.291 | 0.848 | 0.728 | 0.880 | 0.346 | 0.412 | 0.709 | 1.000 |
| TranAD | 0.334 | 0.842 | 0.730 | 0.881 | 0.364 | 0.440 | 0.472 | 0.767 |
| LSTM-NDT | 0.226 | 0.765 | 0.653 | 0.880 | 0.105 | 0.117 | 0.410 | 0.986 |
| LSTM-NDT + NDT | 0.371 | 0.555 | 0.646 | 0.022 | 0.477 | 0.513 | 0.467 | 0.315 |
| USAD | 0.184 | 0.508 | 0.594 | 0.881 | 0.080 | 0.075 | 0.767 | 0.959 |
| PCA | 0.294 | 0.845 | 0.733 | 0.880 | 0.396 | 0.411 | 0.852 | 1.000 |
| ECOD | 0.364 | 0.464 | 0.609 | 0.014 | 0.154 | 0.137 | 0.347 | 0.986 |
| IForest | 0.351 | 0.797 | 0.717 | 0.647 | 0.080 | 0.065 | 0.329 | 0.986 |

On the Cisco fabric, CARES ranks the router where the BGP clear was issued first for every test fault
(Top-1 = 1.000), with a mean detection delay of about 15 seconds. Across budgets from 0.001 to 0.05, its
worst-server false-alarm rate on SMD stays at or below 0.131. Training and scoring take 1.3 s per SMD
server and 7.6 s for the 212-KPI fabric on one CPU core. [`docs/reproducing.md`](docs/reproducing.md)
lists the full set of tables.

## Reproducing the experiments

```bash
pip install -e ".[all]"
pip install "affiliation @ git+https://github.com/ahstat/affiliation-metrics-py"

python experiments/benchmark.py --dataset all        # main comparison (all detectors, all datasets)
python experiments/studies.py ablation               # component ablation
python experiments/studies.py sensitivity            # hyper-parameter sensitivity
python experiments/studies.py robustness             # noise, missing values and drift
python experiments/studies.py calibration            # realised vs. target false-alarm rate
python experiments/report.py --case                  # tables (CSV, Markdown) and figures
```

Every script appends to JSON-lines logs in `results/` and skips finished runs when restarted. Add
`--quick` to a study to run it on two servers as a smoke test. See
[`docs/reproducing.md`](docs/reproducing.md) for run times and details of the protocol.

## Repository layout

```
src/cares/
    detector.py         CARES detector and RiskResult
    streaming.py        StreamingMonitor
    config.py           CARESConfig
    forecasting.py      FARX forecaster
    calibration.py      conformal p-values with a Pareto tail
    fusion.py           p-value combination rules
    temporal.py         scan statistics and e-value calibrators
    attribution.py      KPI and group ranking
    thresholds.py       SPOT, dynamic and quantile thresholds
    metrics.py          event, affiliation, threshold-free and operating-characteristic metrics
    benchmark.py        evaluation protocol
    baselines/          baseline detectors
    datasets/           SMD, PSM and Cisco BGP loaders
    synthetic.py        synthetic telemetry with labelled faults
    cli.py              command-line interface
experiments/            scripts that reproduce the study
examples/               quick start, streaming and benchmark examples
docs/                   method description and reproduction notes
tests/                  unit and integration tests
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The suite covers calibration of the conformal p-values and of the Cauchy combination under dependence,
the forecaster, detection and attribution on synthetic faults, batch–streaming equivalence, persistence,
the baselines, the metrics and the command-line interface. It runs in about one minute.

## License

MIT, see [LICENSE](LICENSE).
