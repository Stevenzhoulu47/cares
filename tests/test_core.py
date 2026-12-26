import numpy as np
import pytest
from scipy.stats import kstest

from cares import FARX, ConformalCalibrator, cauchy_combine, fisher_combine, stouffer_combine, bonferroni_combine


# ------------------------------------------------------------------ forecaster
def test_farx_recovers_ar_coefficient():
    rng = np.random.default_rng(0)
    x = np.zeros(20000)
    for t in range(1, len(x)):
        x[t] = 0.7 * x[t - 1] + rng.normal()
    m = FARX(lags=1, factor_lags=1, use_factors=False, ridge=1e-3).fit(x[:, None])
    assert m.coef_[0, 0] == pytest.approx(0.7, abs=0.02)


def test_farx_shapes_and_alignment():
    X = np.random.default_rng(1).normal(size=(500, 6))
    m = FARX(lags=8, factors=3, factor_lags=2).fit(X)
    assert m.order_ == 8
    assert m.predict(X).shape == (500 - 8, 6)
    R = m.residuals(X)
    assert R.shape == X.shape and np.all(R[:8] == 0)


def test_farx_factors_reduce_error_on_common_dynamics():
    rng = np.random.default_rng(2)
    T, D = 4000, 10
    f = np.zeros(T)
    for t in range(1, T):
        f[t] = 0.95 * f[t - 1] + rng.normal()
    X = f[:, None] * rng.uniform(0.5, 1.5, D) + rng.normal(0, 0.3, (T, D))
    X[1:] += 0.8 * f[:-1, None]
    with_f = np.mean(FARX(lags=1, factor_lags=1).fit(X[:3000]).residuals(X)[3000:] ** 2)
    without = np.mean(FARX(lags=1, factor_lags=1, use_factors=False).fit(X[:3000]).residuals(X)[3000:] ** 2)
    assert with_f < without


def test_farx_full_mask_equals_no_mask():
    X = np.random.default_rng(3).normal(size=(800, 4))
    a = FARX(lags=4).fit(X).coef_
    b = FARX(lags=4).fit(X, np.ones(800, bool)).coef_
    np.testing.assert_allclose(a, b)


# ------------------------------------------------------------------ calibrator
def test_conformal_pvalues_are_uniform_under_exchangeability():
    rng = np.random.default_rng(0)
    cal = np.abs(rng.normal(size=(2000, 3)))
    test = np.abs(rng.normal(size=(5000, 3)))
    P = ConformalCalibrator(cal, evt=False, rng=np.random.default_rng(1)).pvalues(test)
    for j in range(3):
        assert kstest(P[:, j], "uniform").pvalue > 0.01


def test_evt_tail_extends_resolution_monotonically():
    rng = np.random.default_rng(0)
    cal = np.abs(rng.normal(size=(1000, 1)))
    c = ConformalCalibrator(cal, evt=True, tail=0.05, evt_mode="beyond")
    s = np.linspace(cal.max() + 0.1, cal.max() + 3, 20)[:, None]
    p = c.pvalues(s)[:, 0]
    assert np.all(np.diff(p) < 0)
    assert p[-1] < 1.0 / (len(cal) + 1)


def test_calibrator_fifo_buffer():
    c = ConformalCalibrator(np.zeros((100, 2)), max_size=150)
    c.update(np.ones((80, 2)))
    assert c.buffer.shape == (150, 2) and c.buffer[-1, 0] == 1


# ------------------------------------------------------------------ fusion
def test_cauchy_combination_is_calibrated_under_dependence():
    rng = np.random.default_rng(0)
    n, d, rho = 40000, 20, 0.7
    z = np.sqrt(rho) * rng.normal(size=(n, 1)) + np.sqrt(1 - rho) * rng.normal(size=(n, d))
    from scipy.stats import norm
    P = 2 * norm.sf(np.abs(z))
    p, _ = cauchy_combine(P, p_trunc=1.0)
    for a in (0.01, 0.001):
        assert (p < a).mean() == pytest.approx(a, rel=0.35)


def test_fisher_is_anticonservative_under_dependence():
    rng = np.random.default_rng(1)
    z = np.sqrt(0.7) * rng.normal(size=(20000, 1)) + np.sqrt(0.3) * rng.normal(size=(20000, 20))
    from scipy.stats import norm
    P = 2 * norm.sf(np.abs(z))
    assert (fisher_combine(P) < 0.01).mean() > 0.03


def test_cauchy_sparse_signal_and_truncation():
    P = np.full((1, 30), 0.5)
    P[0, 3] = 1e-8
    p, contrib = cauchy_combine(P)
    assert p[0] < 1e-5 and contrib.shape == (1, 30)
    P2 = P.copy()
    P2[0, 4] = 1.0
    assert cauchy_combine(P2, p_trunc=0.99)[0][0] < 1e-5


def test_simple_rules_bounds():
    P = np.random.default_rng(0).uniform(size=(100, 5))
    for f in (fisher_combine, stouffer_combine, bonferroni_combine):
        p = f(P)
        assert p.shape == (100,) and np.all((p > 0) & (p <= 1))
