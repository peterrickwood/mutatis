"""The NumPy convergence diagnostics give BlackJAX's values, on draws of every kind the sampler meets."""

import blackjax.diagnostics as bd
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.infer.convergence import bulk_ess, counted_diagnostics, counted_ess, effective_sample_size, split_rhat, spread_error, tail_ess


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


def _autocorrelated(shocks: np.ndarray, rho: float) -> np.ndarray:
    """Chains (sets, chains, draws, unknowns) with the shocks' own distribution in the first draw and autocorrelation rho."""
    x = np.zeros_like(shocks)
    x[:, :, 0] = shocks[:, :, 0]
    for t in range(1, shocks.shape[2]):
        x[:, :, t] = rho * x[:, :, t - 1] + np.sqrt(1.0 - rho**2) * shocks[:, :, t]
    return x


def _spread_cases():
    rng = np.random.default_rng(0)
    shape = (1000, 4, 1000, 2)
    yield "independent normal", rng.normal(size=shape) * np.array([1.0, 30.0]) + np.array([0.0, 500.0]), None
    yield "autocorrelated normal", _autocorrelated(rng.normal(size=shape), 0.7), None
    yield "independent, heavy-tailed (t with 10 degrees of freedom)", rng.standard_t(10, size=shape), None
    yield "autocorrelated and skewed (squares of normals)", _autocorrelated(rng.normal(size=shape), 0.7) ** 2, None
    counted = _autocorrelated(rng.normal(size=shape), 0.7)
    yield "counted where the first unknown is above 0.3", counted, counted[..., 0] > 0.3


@pytest.mark.parametrize("name, sets, counted", list(_spread_cases()))
def test_the_spread_error_is_how_much_the_standard_deviation_varies_from_one_set_of_chains_to_the_next(name, sets, counted):
    """Over 1,000 simulated sets of chains, the standard deviation of the sets' standard deviations, as a share of their
    mean, must be the error reported (averaged over the sets). An empirical standard deviation from K sets has relative
    standard error sqrt(1 / (2 (K - 1))), 2.2% here; the test allows 5 of them."""
    if counted is None:
        spreads, reported = sets.reshape(len(sets), -1, sets.shape[-1]).std(axis=1), np.array([spread_error(s) for s in sets])
    else:
        spreads, reported = np.array([s[c].std(axis=0) for s, c in zip(sets, counted)]), np.array([spread_error(s, c) for s, c in zip(sets, counted)])
    ratio = spreads.std(axis=0, ddof=1) / spreads.mean(axis=0) / reported.mean(axis=0)
    assert np.all(np.abs(ratio - 1.0) < 5 * np.sqrt(1 / (2 * (len(sets) - 1)))), (name, ratio)


def test_the_spread_error_of_independent_normal_draws_is_one_over_the_root_of_twice_their_number():
    """And it does not depend on where the draws are or how widely they are spread. The reported error rests on the draws'
    fourth moment and their effective sample size; with 40,000 draws it is within 5% of the formula."""
    draws = np.random.default_rng(1).normal(size=(4, 10_000, 3)) * np.array([1.0, 1e-3, 1e4]) + np.array([0.0, 7.0, -3e5])
    np.testing.assert_allclose(spread_error(draws), 1.0 / np.sqrt(2 * 40_000), rtol=0.05)


def test_the_spread_error_with_every_draw_counted_is_the_plain_one_and_is_infinite_where_there_is_no_spread_to_know():
    rng = np.random.default_rng(2)
    draws = rng.standard_t(6, size=(4, 400, 3))
    np.testing.assert_allclose(spread_error(draws, np.ones(draws.shape[:2], dtype=bool)), spread_error(draws), rtol=1e-12)
    draws[:, :, 1] = 1.5
    draws[2, 17, 2] = np.nan
    error = spread_error(draws)
    assert np.isfinite(error[0]) and error[1] == np.inf and error[2] == np.inf
