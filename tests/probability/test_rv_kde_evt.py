"""Tests for the Gaussian KDE and generalized Pareto distribution."""

import numpy as np
import pytest
import scipy.stats

import sdr


@pytest.fixture(scope="module")
def model():
    x = np.random.default_rng(42).exponential(size=10000)
    return sdr.rv_kde_evt(x, threshold=2.0)


def test_threshold():
    x = np.array([-3, -2, -1, 0, 1, 2, 4, 8, 16, 32])
    rv = sdr.rv_kde_evt(x, threshold=0, bw_method=0.5)
    kde = scipy.stats.gaussian_kde(x[:4], bw_method=0.5)
    weight = 0.4 / kde.integrate_box_1d(-np.inf, 0)
    np.testing.assert_allclose(rv.pdf([-2, -1, 0]), weight * kde([-2, -1, 0]))
    np.testing.assert_allclose(rv.cdf([-1e-10, 0, 1e-10]), 0.4)
    np.testing.assert_allclose(rv.sf(0), 0.6)
    np.testing.assert_allclose(rv.ppf(0.4), 0, atol=1e-12)


def test_exponential(model):
    np.testing.assert_allclose(model.sf([2, 3, 5]), np.exp([-2, -3, -5]), rtol=0.15)
    x = np.array([[-1, 0, 1], [2, 3, 4]])
    np.testing.assert_allclose(model.cdf(x) + model.sf(x), 1)
    assert np.all(np.diff(model.cdf(x).ravel()) >= 0)
    assert model.cdf(-np.inf) == 0
    assert model.cdf(np.inf) == 1


def test_quantiles(model):
    q = np.array([0.01, 0.5, 0.9, 0.99])
    np.testing.assert_allclose(model.cdf(model.ppf(q)), q)
    np.testing.assert_allclose(model.sf(model.isf(q)), q)
    samples = model.rvs(size=(2, 3), random_state=1)
    assert samples.shape == (2, 3)
    assert np.all(np.isfinite(samples))


def test_small_tail_probability():
    x = np.random.default_rng(0).pareto(2, size=2000)
    rv = sdr.rv_kde_evt(x, threshold=1)
    np.testing.assert_allclose(rv.sf(rv.isf(1e-20)), 1e-20)


@pytest.mark.parametrize("samples", [[], [0, 1, 2], [-1, 0, 1], [0, 0, 1, 2], [-1, 0, 1, 1], [-1, 0, 1, 2, np.nan]])
def test_invalid_samples(samples):
    with pytest.raises(ValueError):
        sdr.rv_kde_evt(samples, threshold=0)


def test_invalid_threshold():
    with pytest.raises(ValueError):
        sdr.rv_kde_evt([-1, 0, 1, 2], threshold=np.inf)


def test_freeze_and_boundary():
    rv = sdr.rv_kde_evt(np.arange(10), threshold=6, bw_method=0.4)
    np.testing.assert_allclose(rv.ppf(0.7), 6)
    np.testing.assert_allclose(rv.isf(0.3), 6)
    np.testing.assert_allclose(rv(loc=2, scale=3).cdf(14), rv.cdf(4))
    x = rv.rvs(size=10000, random_state=42)
    np.testing.assert_allclose(np.mean(x > 6), 0.3, atol=0.02)
    assert np.isfinite(rv.rvs(random_state=1))


def test_density_normalization():
    rv = sdr.rv_kde_evt(np.arange(10), threshold=6)
    from scipy.integrate import quad

    mass = quad(rv.pdf, -np.inf, 6)[0] + quad(rv.pdf, 6, rv.support()[1])[0]
    np.testing.assert_allclose(mass, 1, atol=1e-7)


def test_small_noise_power_quantiles():
    samples = np.random.default_rng(42).exponential(size=1000) * 1e-18
    rv = sdr.rv_kde_evt(samples, threshold=2e-18)
    q = np.array([0.1, 0.5, 0.75])
    np.testing.assert_allclose(rv.cdf(rv.ppf(q)), q)
    np.testing.assert_allclose(rv.sf(rv.isf(1 - q)), 1 - q)
