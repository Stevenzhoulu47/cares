import numpy as np
import pytest

from cares import CARES, CARESConfig, StreamingMonitor
from cares.metrics import event_metrics

from conftest import fault_starts


def test_detects_faults_with_low_false_alarm_rate(telemetry, fitted):
    d, _, te = telemetry
    res = fitted.score(te, return_details=True)
    e = event_metrics(res.alarms, d.label)
    assert e["Re"] >= 0.8
    assert e["FAR"] < 0.03
    assert res.risk.shape == (len(te),) and res.kpi_evidence.shape == te.shape


def test_scoring_is_deterministic(telemetry, fitted):
    _, _, te = telemetry
    np.testing.assert_array_equal(fitted.score(te), fitted.score(te))


def test_predict_matches_threshold(telemetry, fitted):
    _, _, te = telemetry
    np.testing.assert_array_equal(fitted.predict(te), fitted.score(te) >= fitted.threshold_)


def test_attribution_points_to_injected_kpis_and_devices(telemetry, fitted):
    d, _, te = telemetry
    res = fitted.score(te, return_details=True)
    hits, loc = [], []
    for s, kpis, g in zip(fault_starts(d.label), d.fault_kpis, d.fault_groups):
        top = {name for name, _ in res.explain(s, s + 10, top_k=3)}
        hits.append(bool(top & {d.kpi_names[j] for j in kpis}))
        loc.append(res.localise(d.groups, s, s + 10)[0][0] == g)
    assert np.mean(hits) >= 0.8 and np.mean(loc) >= 0.8


def test_streaming_matches_batch(telemetry, fitted):
    _, _, te = telemetry
    X = te.to_numpy()[:1500]
    batch = fitted.score(X)
    stream = StreamingMonitor(fitted).update_many(X)
    np.testing.assert_allclose(stream, batch, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("temporal", ["scan", "cusum"])
def test_streaming_matches_batch_with_temporal_aggregation(telemetry, temporal):
    _, tr, te = telemetry
    m = CARES(temporal=temporal).fit(tr)
    X = te.to_numpy()[:800]
    np.testing.assert_allclose(StreamingMonitor(m).update_many(X), m.score(X), rtol=1e-7, atol=1e-7)


def test_save_and_load_roundtrip(tmp_path, telemetry, fitted):
    _, _, te = telemetry
    path = tmp_path / "model.pkl"
    fitted.save(path)
    np.testing.assert_array_equal(CARES.load(path).score(te), fitted.score(te))


def test_training_mask_is_respected(telemetry):
    d, tr, _ = telemetry
    mask = np.ones(len(tr), bool)
    mask[1000:1100] = False
    m = CARES().fit(tr, mask)
    assert m.is_fitted_ and np.isfinite(m.threshold_)


@pytest.mark.parametrize("overrides", [
    dict(fusion="fisher"), dict(fusion="stouffer"), dict(fusion="bonferroni"), dict(fusion="hmp"),
    dict(fusion="brown"), dict(fusion="omnibus"), dict(global_channel=None), dict(global_channel="mahalanobis"),
    dict(kpi_evt=True), dict(evt=False), dict(evt_mode="beyond"), dict(conformal=False), dict(adaptive=False),
    dict(local_scale=False), dict(use_factors=False), dict(temporal="scan", scales=(1, 4, 16)), dict(temporal="cusum"),
])
def test_all_configurations_run(telemetry, overrides):
    _, tr, te = telemetry
    r = CARES(**overrides).fit(tr).score(te.iloc[:600])
    assert r.shape == (600,) and np.all(np.isfinite(r))


def test_config_validation():
    with pytest.raises(TypeError):
        CARESConfig().replace(unknown=1)
    with pytest.raises(ValueError):
        CARES(alpha=0.7)
    with pytest.raises(ValueError):
        CARES(fusion="max")
    cfg = CARESConfig.from_dict(CARESConfig(lags=8).to_dict())
    assert cfg.lags == 8


def test_input_validation(telemetry, fitted):
    _, tr, te = telemetry
    with pytest.raises(ValueError):
        fitted.score(te.to_numpy()[:, :5])
    bad = te.to_numpy().copy()
    bad[3, 2] = np.nan
    with pytest.raises(ValueError):
        fitted.score(bad)
    with pytest.raises(RuntimeError):
        CARES().score(te)
    with pytest.raises(ValueError):
        CARES().fit(tr.iloc[:100])


def test_episode_merging(telemetry, fitted):
    _, _, te = telemetry
    res = fitted.score(te, return_details=True)
    raw, merged = res.episodes(), res.episodes(merge_gap=10)
    assert len(merged) <= len(raw)
    assert sum(e - s for s, e in merged) >= sum(e - s for s, e in raw)
    assert all(s2 - e1 > 10 for (_, e1), (s2, _) in zip(merged, merged[1:]))
