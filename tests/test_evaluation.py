import numpy as np
import pytest

from cares.metrics import event_metrics, group_topk, hitrate, operating_characteristics, threshold_free
from cares.thresholds import SPOT, ndt_alarms, quantile_threshold, spot_alarms


def test_event_metrics_on_toy_example():
    y = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0])
    a = np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 1], bool)
    e = event_metrics(a, y)
    assert e["Re"] == 0.5
    assert e["Pt"] == pytest.approx(2 / 4)
    assert e["FA"] == 2
    assert e["delay"] == 1
    assert e["FAR"] == pytest.approx(2 / 7)


def test_threshold_free_and_operating_characteristics():
    rng = np.random.default_rng(0)
    y = np.zeros(3000, int)
    for s in range(200, 3000, 400):
        y[s:s + 20] = 1
    score = rng.normal(size=3000) + 3 * y
    tf = threshold_free(score, y)
    assert tf["AUROC"] > 0.9 and tf["bestFc1"] > 0.5
    oc, curve = operating_characteristics(score, y, steps_per_day=1440, budgets=(1, 10))
    assert 0 <= oc["R@1"] <= oc["R@10"] <= 1
    assert curve.shape[1] == 3


def test_hitrate_and_group_topk():
    dim = np.zeros((10, 4))
    dim[2:5, 1] = 5
    assert hitrate(dim, [(2, 5, [1])])["HR@100"] == 1.0
    groups = np.array(["a", "a", "b", "b"])
    assert group_topk(dim, [dict(group="a", start=2)], groups, window=3)["Top1"] == 1.0


def test_spot_false_alarm_rate_close_to_target():
    rng = np.random.default_rng(0)
    init, stream = rng.exponential(size=20000), rng.exponential(size=50000)
    rate = spot_alarms(init, stream, q=0.005).mean()
    assert 0.002 < rate < 0.01
    det = SPOT(q=0.01).fit(init)
    assert isinstance(det.update(100.0), bool) and det.update(100.0)


def test_quantile_and_ndt():
    x = np.arange(1000, dtype=float)
    assert quantile_threshold(x, 0.01) == pytest.approx(np.quantile(x, 0.99))
    e = np.r_[np.random.default_rng(0).uniform(0, 1, 3000), np.full(30, 20.0)]
    al = ndt_alarms(e)
    assert al.dtype == bool and al[-30:].all()
