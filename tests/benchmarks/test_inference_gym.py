"""The Inference Gym targets, as wrapped for the benchmark (benchmarks/samplers/inference_gym.py). Needs the benchmarks extra."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.stats import norm

pytest.importorskip("inference_gym", reason="the Inference Gym targets need the benchmarks extra")

from benchmarks.samplers.inference_gym import (REPLACED, STOCHASTIC_VOLATILITY_SMALL, GymDensity, _brownian_motion_exact, brownian_motion_given_scales,  # noqa: E402
                                               brownian_motion_observations, stochastic_volatility_given_log_volatilities, stochastic_volatility_hyperparameters)
from benchmarks.samplers.targets import GYM, build  # noqa: E402  (through the registry, as the benchmark builds them)

# Built once per test session: the larger ones take minutes to build.
FAST = [name for name in GYM if name != "gym_stochastic_volatility"]
FLOAT32_RELATIVE = 1e-6   # the models evaluate in 32-bit floats (relative rounding 6e-8), summed over a few terms


@pytest.fixture(scope="module", params=FAST)
def target(request):
    return build(request.param)


def test_prior_and_likelihood_add_up_to_the_models_own_density(target):
    """At draws from the prior: the log prior is finite; the log likelihood is finite or minus infinity (32-bit overflow at
    extreme prior draws), never NaN; and log prior + log likelihood equals the model's own log density in the unconstrained
    unknowns, to 32-bit rounding."""
    z = jax.vmap(target.draw_prior)(jax.random.split(jax.random.key(0), 16))
    assert np.all(np.isfinite(np.asarray(z)))
    log_prior, log_likelihood = np.asarray(jax.vmap(target.log_prior)(z)), np.asarray(jax.vmap(target.log_likelihood)(z))
    assert np.all(np.isfinite(log_prior)) and not np.any(np.isnan(log_likelihood))
    x, log_jacobian = jax.vmap(target._x)(z)
    joint = np.asarray(jax.vmap(target.flat.unnormalized_log_prob)(x) + log_jacobian, dtype=float)
    ok = np.isfinite(log_likelihood)
    assert ok.sum() >= 8, "most prior draws should give a finite likelihood"
    np.testing.assert_allclose(log_prior[ok] + log_likelihood[ok], joint[ok], rtol=FLOAT32_RELATIVE, atol=1e-4)


def test_gradients_are_finite_where_the_density_is(target):
    z = jax.vmap(target.draw_prior)(jax.random.split(jax.random.key(1), 8))
    value_and_grad = jax.vmap(jax.value_and_grad(lambda u: target.log_prior(u) + target.log_likelihood(u)))
    value, grad = value_and_grad(z)
    finite = np.isfinite(np.asarray(value))
    assert np.all(np.isfinite(np.asarray(grad)[finite]))


def test_ground_truth_is_precise_enough_for_the_accuracy_test(target):
    """The benchmark calls a mean accurate within 0.1 sd. The ground truth's own Monte Carlo error must be well below that:
    at most 0.02 sd, a fifth of the threshold (exact ground truths have no error)."""
    ref = target.reference
    assert ref.mean.shape == ref.sd.shape == (target.size,) and np.all(ref.sd > 0)
    if target.truth_mean_se is not None:
        assert np.max(target.truth_mean_se / ref.sd) <= 0.02
    assert target.quantities(np.zeros((3, target.size))).shape == (3, target.size)


def _joined(parts, names) -> np.ndarray:
    """Parts joined in the order of `names` (a dict, or a tuple with field names), or with no names in their own order."""
    if names is not None:
        parts = parts._asdict() if hasattr(parts, "_asdict") else parts
        parts = [parts[name] for name in names]
    return np.concatenate([np.ravel(np.asarray(p, dtype=float)) for p in jax.tree_util.tree_leaves(parts)])


def test_each_quantity_is_compared_with_the_ground_truth_of_the_same_model_value(target):
    """The ground truth describes the Inference Gym's "identity" transformation of a draw. Where the ground truth names its
    parts, join the parts of a draw and of the ground truth in the same order of names, using the model itself rather than
    the wrapper; position i must then be the same model value on both sides. (Keeping the unknowns' own order compared
    Brownian motion's last location with its observation scale.)"""
    identity = target.model.sample_transformations["identity"]
    truth = identity.ground_truth_mean
    names = sorted(truth) if isinstance(truth, dict) else None
    z = jax.random.normal(jax.random.key(3), (2, target.size))
    draws = np.stack([_joined(identity(target.flat.vector_event_to_structured(target._x(u)[0])), names) for u in z])
    np.testing.assert_array_equal(target.quantities(z), draws)
    if target.name in REPLACED:   # the reference is computed here, wholly or in part, not the Gym's ground truth: it is checked on its own below
        return
    # the flattened model keeps the ground truth at the model's precision (32 bits for all but the Cox process)
    np.testing.assert_array_equal(target.reference.mean, _joined(truth, names).astype(target.dtype))


# --- the target whose reference is computed here: Brownian motion with unknown scales ---


def _brownian_motion_joint(observed):
    """The model's density written out directly from its definition, at 64 bits: of the two scales (each lognormal(0, 2)),
    the locations (the first normal(0, innovation), each step normal(0, innovation)) and the observations (normal around the
    locations they see, with the observation scale)."""
    seen = np.isfinite(observed)
    y = jnp.asarray(observed[seen])

    def log_density(innovation, locations, observation):
        prior = norm.logpdf(jnp.log(innovation), 0.0, 2.0) - jnp.log(innovation) + norm.logpdf(jnp.log(observation), 0.0, 2.0) - jnp.log(observation)
        path = norm.logpdf(locations[0], 0.0, innovation) + jnp.sum(norm.logpdf(jnp.diff(locations), 0.0, innovation))
        return prior + path + jnp.sum(norm.logpdf(y, locations[seen], observation))

    return log_density


def test_brownian_motion_written_out_directly_is_the_gyms_own_density():
    """Ties the direct formula, which the next test integrates, to the Gym's model: equal at prior draws, to 32-bit rounding."""
    target = build("gym_brownian_motion_unknown_scales")
    direct = _brownian_motion_joint(brownian_motion_observations(target))
    z = jax.vmap(target.draw_prior)(jax.random.split(jax.random.key(1), 16))
    own = np.asarray(jax.vmap(lambda u: target.flat.unnormalized_log_prob(target._x(u)[0]))(z), dtype=float)
    values = target.quantities(z)   # in the ground truth's order: innovation scale, locations, observation scale
    ours = np.array([float(direct(v[0], jnp.asarray(v[1:-1]), v[-1])) for v in values])
    ok = np.isfinite(own)
    assert ok.sum() >= 8
    np.testing.assert_allclose(ours[ok], own[ok], rtol=FLOAT32_RELATIVE, atol=1e-4)


@pytest.mark.parametrize("log_scales", [(-2.2, -2.2), (0.0, 0.0), (-3.5, -1.0), (0.7, -4.0)])
def test_brownian_motion_locations_are_integrated_out_exactly(log_scales):
    """Given the scales the density is a quadratic in the locations, so its integral over them is exact from its highest
    point and its curvature there: the value at the top times sqrt(det(2 pi covariance)), the covariance being minus the
    inverse of the second derivatives, and the top being the mean. The formula used for the reference must give the same
    density of the two log scales (the direct one times each scale, for the change to logarithms) and the same means and
    variances of the locations. Computed at 64 bits from the direct formula, by automatic derivatives."""
    target = build("gym_brownian_motion_unknown_scales")
    observed = brownian_motion_observations(target)
    direct, (log_posterior, locations) = _brownian_motion_joint(observed), brownian_motion_given_scales(observed)
    z = jnp.asarray(log_scales)
    of_locations = lambda x: direct(jnp.exp(z[0]), x, jnp.exp(z[1]))
    n = len(observed)
    covariance = np.linalg.inv(-np.asarray(jax.hessian(of_locations)(jnp.zeros(n))))
    top = covariance @ np.asarray(jax.grad(of_locations)(jnp.zeros(n)))
    integral = float(of_locations(jnp.asarray(top))) + 0.5 * np.linalg.slogdet(2.0 * np.pi * covariance)[1]
    mean, variance = locations(z)
    np.testing.assert_allclose(float(log_posterior(z)), integral + log_scales[0] + log_scales[1], rtol=1e-10)
    np.testing.assert_allclose(np.asarray(mean), top, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(np.asarray(variance), np.diag(covariance), rtol=1e-8)


@pytest.mark.medium
def test_brownian_motion_reference_has_converged():
    """Half the grid's points along each axis gives the same reference, to the limits the model targets' grids are held to."""
    target = build("gym_brownian_motion_unknown_scales")
    fine, rough = target.reference, _brownian_motion_exact(target, 201)
    assert np.all(np.abs(fine.mean - rough.mean) < 1e-3 * fine.sd)
    np.testing.assert_allclose(fine.sd, rough.sd, rtol=1e-3)
    for j in (0, target.size - 1):
        x = fine.mean[j] + np.linspace(-3, 3, 25) * fine.sd[j]
        assert np.max(np.abs(fine.cdfs[j](x) - rough.cdfs[j](x))) < 5e-3


# --- the target whose hyperparameters' reference is computed here: the small stochastic volatility model ---


def _stochastic_volatility_prior(log_volatilities):
    """The model's prior density written out directly from its definition, at 64 bits: of the persistence phi ((phi + 1) / 2
    is Beta(20, 1.5)), the mean log volatility mu (Cauchy(0, 5)), the shock scale sigma (half-Cauchy(0, 2)) and the log
    volatilities h (a stationary first-order autoregression around mu)."""
    from jax.scipy.stats import beta, cauchy

    h = jnp.asarray(log_volatilities, dtype=float)

    def log_density(phi, mu, sigma):
        prior = beta.logpdf((phi + 1.0) / 2.0, 20.0, 1.5) - jnp.log(2.0) + cauchy.logpdf(mu, 0.0, 5.0) + jnp.log(2.0) + cauchy.logpdf(sigma, 0.0, 2.0)
        path = norm.logpdf(h[0], mu, sigma / jnp.sqrt(1.0 - phi**2)) + jnp.sum(norm.logpdf(h[1:], mu + phi * (h[:-1] - mu), sigma))
        return prior + path

    return log_density


def _log_volatilities(seed: int, mean: float = 8.0, persistence: float = 0.9, scale: float = 0.5, n: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h = [mean + scale / np.sqrt(1.0 - persistence**2) * rng.normal()]
    for _ in range(n - 1):
        h.append(mean + persistence * (h[-1] - mean) + scale * rng.normal())
    return np.array(h)


def test_stochastic_volatility_prior_written_out_directly_is_the_gyms_own():
    """So the formulas for the hyperparameters given the log volatilities, tested against the direct density below, are
    formulas for the Gym's model."""
    target = build("gym_stochastic_volatility_small")
    for seed, (z_phi, mu, z_sigma) in enumerate([(1.5, 7.0, -0.5), (3.0, -2.0, 0.3), (0.5, 0.3, 1.0)]):
        z = jnp.asarray(np.concatenate([[z_phi, mu, z_sigma], _log_volatilities(seed, mean=mu)]))
        x, log_jacobian = target._x(z)
        x = np.asarray(x, dtype=float)
        direct = float(_stochastic_volatility_prior(x[3:])(x[0], x[1], x[2]))
        np.testing.assert_allclose(float(target.log_prior(z)) - float(log_jacobian), direct, rtol=FLOAT32_RELATIVE, atol=1e-4)


@pytest.mark.parametrize("phi, sigma", [(0.5, 1.5), (0.93, 0.5), (0.99, 0.2)])
def test_stochastic_volatility_mean_is_integrated_out_exactly(phi, sigma):
    """The density of the persistence, the shock scale and the log volatilities with the mean integrated out (the formula,
    integrated over the scale that mixes normals into the mean's Cauchy prior) is the direct density integrated over the
    mean numerically; and the mean's first two moments given the rest agree too."""
    from scipy.special import logsumexp

    h = _log_volatilities(3)
    log_density, mean_log_volatility = stochastic_volatility_given_log_volatilities(h)
    u0, u1 = np.log((1.0 - phi) / (1.0 + phi)), np.log(sigma)
    mixing = np.linspace(-14.0, 3.0, 8001)                                     # log of the mixing scale: the integrand is nothing at both ends
    us = jnp.asarray(np.column_stack([np.full_like(mixing, u0), np.full_like(mixing, u1), mixing]))
    values = np.asarray(jax.vmap(log_density)(us)) + np.log(mixing[1] - mixing[0])
    means, variances = (np.asarray(part)[:, 0] for part in jax.vmap(mean_log_volatility)(us))
    weights = np.exp(values - logsumexp(values))

    mus = np.linspace(h.mean() - 80.0, h.mean() + 80.0, 400_001)              # the mean given the rest has a spread of at most 3 here
    direct = np.asarray(jax.vmap(lambda mu: _stochastic_volatility_prior(h)(phi, mu, sigma))(jnp.asarray(mus))) + np.log(mus[1] - mus[0])
    jacobian = np.log((1.0 - phi**2) / 2.0) + np.log(sigma)                    # |d phi / d u0| and d sigma / d u1
    np.testing.assert_allclose(logsumexp(values), logsumexp(direct) + jacobian, rtol=1e-9)
    direct_weights = np.exp(direct - logsumexp(direct))
    np.testing.assert_allclose(np.sum(weights * means), np.sum(direct_weights * mus), rtol=1e-8)
    np.testing.assert_allclose(np.sum(weights * (variances + means**2)), np.sum(direct_weights * mus**2), rtol=1e-8)


def test_stochastic_volatility_hyperparameters_average_over_the_draws_of_the_log_volatilities():
    """Over several draws of the log volatilities: the mean is the mean of each draw's means, and the variance the mean of
    each draw's variances plus the variance of its means (each draw's own, from the same draw given twice)."""
    a, b = _log_volatilities(1), _log_volatilities(2, mean=6.0, persistence=0.97, scale=0.3)
    (mean_a, sd_a, se_a, _), (mean_b, sd_b, _, _) = stochastic_volatility_hyperparameters(np.stack([a, a])), stochastic_volatility_hyperparameters(np.stack([b, b]))
    mean, sd, mean_se, sd_se = stochastic_volatility_hyperparameters(np.stack([a, b]))
    np.testing.assert_allclose(se_a, 0.0, atol=1e-12)
    assert abs(mean_a[0] - 8.0) < 3 * sd_a[0] and abs(mean_b[0] - 6.0) < 3 * sd_b[0]       # the mean log volatility is near each path's own
    np.testing.assert_allclose(mean, (mean_a + mean_b) / 2.0, rtol=1e-12)
    np.testing.assert_allclose(sd**2, (sd_a**2 + mean_a**2 + sd_b**2 + mean_b**2) / 2.0 - mean**2, rtol=1e-10)
    np.testing.assert_allclose(mean_se, np.abs(mean_a - mean_b) / 2.0, rtol=1e-10)         # of two values: half their distance
    assert np.all(sd_se > 0)


@pytest.mark.medium
def test_stochastic_volatility_hyperparameters_have_converged_on_the_grid():
    """Twice the grid's points along each axis gives the same means and spreads."""
    rows = np.stack([_log_volatilities(1), _log_volatilities(2, mean=6.0, persistence=0.97, scale=0.3)])
    fine, rough = stochastic_volatility_hyperparameters(rows, 121), stochastic_volatility_hyperparameters(rows)
    for a, b in zip(fine[:2], rough[:2]):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_small_stochastic_volatility_reference_is_the_gyms_but_for_the_mean_log_volatility():
    """102 quantities keep the Gym's ground truth; the mean log volatility takes the mean and spread computed here, at the
    position where the compared quantity is that hyperparameter. And what the replacement rests on: the Gym's mean and
    spread of it are many of the computed ones' standard errors away, while its values for the other two hyperparameters
    are within 3 of theirs."""
    target = build("gym_stochastic_volatility_small")
    identity = target.model.sample_transformations["identity"]
    names = sorted(identity.ground_truth_mean)
    gym_mean, gym_sd = (_joined(part, names).astype(target.dtype) for part in (identity.ground_truth_mean, identity.ground_truth_standard_deviation))
    at = [100, 101, 102]
    z = np.asarray(target.draw_prior(jax.random.key(4)))[None]
    parts = identity(target.flat.vector_event_to_structured(target._x(z[0])[0]))
    parts = parts._asdict() if hasattr(parts, "_asdict") else parts
    np.testing.assert_array_equal(target.quantities(z)[0, at], [float(parts[name]) for name in STOCHASTIC_VOLATILITY_SMALL["names"]])
    ref, computed = target.reference, {k: np.asarray(v) for k, v in STOCHASTIC_VOLATILITY_SMALL.items() if k != "names"}
    np.testing.assert_array_equal(np.delete(ref.mean, 100), np.delete(gym_mean, 100))
    np.testing.assert_array_equal(np.delete(ref.sd, 100), np.delete(gym_sd, 100))
    assert (ref.mean[100], ref.sd[100], target.truth_mean_se[100]) == (computed["mean"][0], computed["sd"][0], computed["mean_se"][0])
    mean_off, sd_off = np.abs(gym_mean[at] - computed["mean"]) / computed["mean_se"], np.abs(gym_sd[at] - computed["sd"]) / computed["sd_se"]
    assert mean_off[0] > 5 and sd_off[0] > 20 and gym_sd[100] / computed["sd"][0] < 0.85
    assert np.all(mean_off[1:] < 3) and np.all(sd_off[1:] < 3)


def test_banana_density_is_normalised():
    """Its reference says log evidence 0, which holds only if the density integrates to one: check on a grid wide enough
    for the curved tail (x1 sd 10, x2 bent by 0.03 x1^2)."""
    target = build("gym_banana")
    a, b = np.linspace(-80, 80, 1601), np.linspace(-220, 40, 2601)
    grid = np.stack(np.meshgrid(a, b, indexing="ij"), -1).reshape(-1, 2)
    density = np.exp(np.asarray(jax.vmap(target.log_density)(jnp.asarray(grid))))
    assert abs(density.sum() * (a[1] - a[0]) * (b[1] - b[0]) - 1.0) < 1e-3


def test_funnel_density_is_neals_normalised_formula():
    """v ~ N(0, 3^2) and each x_i ~ N(0, exp(v / 2)^2): a product of normal densities, so normalised (log evidence 0)."""
    target = build("gym_neals_funnel")
    z = jax.random.normal(jax.random.key(2), (20, target.size)) * jnp.array([3.0] + [1.0] * (target.size - 1))
    formula = jax.vmap(lambda u: norm.logpdf(u[0], 0.0, 3.0) + jnp.sum(norm.logpdf(u[1:], 0.0, jnp.exp(u[0] / 2))))(z)
    np.testing.assert_allclose(np.asarray(jax.vmap(target.log_density)(z)), np.asarray(formula), rtol=FLOAT32_RELATIVE, atol=1e-4)


def test_ill_conditioned_gaussian_is_a_normalised_normal():
    """For a normal density, the Hessian H of the log density is constant, the peak is x + H^-1 grad at any x, and the log
    density at the peak is 0.5 log det(-H) - (d/2) log(2 pi) exactly when the density is normalised."""
    target = build("gym_ill_conditioned_gaussian")
    f = lambda u: target.log_density(u)
    x = jnp.zeros(target.size) + 0.1
    hessian = np.asarray(jax.hessian(f)(x), dtype=float)
    peak = np.asarray(x) - np.linalg.solve(hessian, np.asarray(jax.grad(f)(x)))
    sign, log_det = np.linalg.slogdet(-hessian)
    assert sign > 0
    expected = 0.5 * log_det - 0.5 * target.size * np.log(2 * np.pi)
    assert abs(float(f(jnp.asarray(peak))) - expected) < 1e-3 * max(1.0, abs(expected))


def test_density_targets_say_log_evidence_zero_and_bayesian_ones_unknown(target):
    if isinstance(target, GymDensity):
        assert target.reference.log_evidence == 0.0
    else:
        assert np.isnan(target.reference.log_evidence)
