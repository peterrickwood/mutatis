"""The NumPy convergence diagnostics give BlackJAX's values, on draws of every kind the sampler meets."""

import blackjax.diagnostics as bd
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.infer.convergence import bulk_ess, counted_diagnostics, counted_ess, effective_sample_size, split_rhat, tail_ess


def _cases():
    rng = np.random.default_rng(0)
    yield "independent", rng.normal(size=(4, 501, 3))
    ar = np.zeros((4, 400, 3))
    for t in range(1, 400):
        ar[:, t] = 0.9 * ar[:, t - 1] + rng.normal(size=(4, 3))
    yield "autocorrelated", ar
    walk = np.cumsum(rng.normal(size=(2, 40, 2)), axis=1)          # every autocorrelation pair stays positive
    yield "random walk, short", walk
    yield "ties", rng.integers(0, 3, size=(4, 300, 2)).astype(float)
    stuck = rng.normal(size=(4, 300, 2))
    stuck[3] += 4.0
    yield "one chain elsewhere", stuck
    constant = rng.normal(size=(4, 200, 2))
    constant[:, :, 1] = 1.5
    yield "a constant unknown", constant
    yield "eight chains", rng.standard_t(3, size=(8, 1000, 5))


@pytest.mark.parametrize("name, draws", list(_cases()))
def test_matches_blackjax(name, draws):
    x = jnp.asarray(draws)
    expected = {
        "rhat": np.asarray(jax.vmap(bd.rhat, in_axes=2)(x)),
        "bulk": np.asarray(jax.vmap(bd.ess_bulk, in_axes=2)(x)),
        "tail": np.asarray(jax.vmap(bd.ess_tail, in_axes=2)(x)),
        "plain": np.asarray(jax.vmap(bd.effective_sample_size, in_axes=2)(x)),
    }
    got = {"rhat": split_rhat(draws), "bulk": bulk_ess(draws), "tail": tail_ess(draws), "plain": effective_sample_size(draws)}
    for key in expected:
        np.testing.assert_allclose(got[key], expected[key], rtol=1e-9, atol=1e-12, err_msg=f"{name}: {key}")


@pytest.mark.parametrize("name, draws", list(_cases()))
def test_with_every_draw_counted_the_counted_diagnostics_are_the_plain_ones(name, draws):
    rhat, bulk, tail = counted_diagnostics(draws, np.ones(draws.shape[:2], dtype=bool))
    for got, expected, what in ((rhat, split_rhat(draws), "rhat"), (bulk, bulk_ess(draws), "bulk"), (tail, tail_ess(draws), "tail")):
        np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12, err_msg=f"{name}: {what}")


def test_the_counted_effective_sample_size_is_the_variance_of_the_counted_mean():
    """Autocorrelated chains, counted where the first unknown is above 0.3 (so counting depends on where the chain is). Over
    2,000 simulated sets of chains, the variance of the counted mean of each unknown must be the variance among the counted
    draws divided by the effective sample size reported. An empirical variance from K sets has relative standard error
    sqrt(2 / (K - 1)), 3.2% here; the test allows 5 of them."""
    rng = np.random.default_rng(0)
    sets, chains, n, rho = 2000, 4, 1000, 0.7
    x = np.zeros((sets, chains, n, 2))
    x[:, :, 0] = rng.normal(size=(sets, chains, 2))
    shocks = rng.normal(size=(sets, chains, n, 2)) * np.sqrt(1 - rho**2)
    for t in range(1, n):
        x[:, :, t] = rho * x[:, :, t - 1] + shocks[:, :, t]
    counted = x[..., 0] > 0.3
    means = np.array([s[c].mean(axis=0) for s, c in zip(x, counted)])
    reported = np.array([counted_ess(s, c) for s, c in zip(x, counted)])
    variance_among_counted = x[counted].var(axis=0)
    ratio = means.var(axis=0, ddof=1) / (variance_among_counted / reported.mean(axis=0))
    assert np.all(np.abs(ratio - 1.0) < 5 * np.sqrt(2 / (sets - 1))), ratio
