import importlib.util

import numpy as np
import pandas as pd
import pytest

from cares.baselines import available_detectors, get_detector
from cares.metrics import event_metrics


@pytest.mark.parametrize("name", ["IForest", "PCA", "FARX-L2", "VAC-FF-Alarm"])
def test_numpy_baselines(telemetry, name):
    d, tr, te = telemetry
    det = get_detector(name).fit(tr.to_numpy())
    s = det.score(te.to_numpy())
    assert s.shape == (len(te),) and np.all(np.isfinite(s))
    if name != "IForest":
        assert det.dim_scores_.shape == te.shape


def test_vacff_alarm_rate(telemetry):
    d, tr, te = telemetry
    det = get_detector("VAC-FF-Alarm").fit(tr.to_numpy())
    det.score(te.to_numpy())
    assert event_metrics(det.alarms(0.005), d.label)["FAR"] < 0.02


@pytest.mark.skipif(importlib.util.find_spec("pyod") is None, reason="pyod not installed")
def test_ecod(telemetry):
    _, tr, te = telemetry
    det = get_detector("ECOD").fit(tr.to_numpy())
    assert det.score(te.to_numpy()).shape == (len(te),)


@pytest.mark.skipif(importlib.util.find_spec("jax") is None, reason="jax not installed")
@pytest.mark.parametrize("name,params", [("USAD", dict(epochs=1)), ("LSTM-NDT", dict(epochs=1, max_train=500)),
                                         ("TranAD", dict(epochs=1, max_train=500)),
                                         ("TCN-VAE-EVT", dict(epochs=1, max_train=500))])
def test_deep_baselines(telemetry, name, params):
    _, tr, te = telemetry
    det = get_detector(name, **params).fit(tr.to_numpy()[:2000])
    s = det.score(te.to_numpy()[:300], context=tr.to_numpy())
    assert s.shape == (300,) and np.all(np.isfinite(s))


def test_registry():
    assert "CARES" not in available_detectors() and "TCN-VAE-EVT" in available_detectors()
    with pytest.raises(KeyError):
        get_detector("nope")


def test_cli_score(tmp_path, telemetry):
    from cares.cli import main
    d, tr, te = telemetry
    idx_tr = pd.date_range("2024-01-01", periods=len(tr), freq="min")
    idx_te = pd.date_range(idx_tr[-1] + pd.Timedelta("1min"), periods=len(te), freq="min")
    pd.DataFrame(tr.values, index=idx_tr, columns=tr.columns).to_csv(tmp_path / "train.csv")
    pd.DataFrame(te.values, index=idx_te, columns=te.columns).to_csv(tmp_path / "test.csv")
    out = tmp_path / "risk.csv"
    main(["score", str(tmp_path / "train.csv"), str(tmp_path / "test.csv"), "-o", str(out), "--show", "2"])
    df = pd.read_csv(out, index_col=0)
    assert list(df.columns) == ["risk", "pvalue", "alarm", "top_kpi"] and len(df) == len(te)
