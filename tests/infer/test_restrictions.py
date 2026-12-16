"""Restrictions truncate the prior, for every sampler: the second consumer of stage 1's restrictions on quantities, on the
forward-looking toy (a different family from the VAR they were built for). A sampler's draws are kept where the restrictions
hold (decision 105)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.compile.system import compile_model
from mutatis.infer.estimate import choose_method, estimate, takes
from mutatis.infer.posterior import SettingError
from mutatis.infer.regression import NotApplicable
from mutatis.infer.problem import build_problem
from mutatis.measure.data import arrange
from mutatis.quantities.simulate import simulate_data
from mutatis.spec import edits as e
from mutatis.spec.model import Restriction
from mutatis.spec.yaml_io import load_model
from mutatis.versions.pipeline import solver
from tests.infer.targets import PLAIN_CHAINS
from tests.infer.test_regression import FLAT, flat_var
from tests.infer.test_routes import setup
from tests.spec.fixtures import toy

# The price's response on impact to a demand shock of one unit is 1 / (1 - a rho) (p = x / (1 - a rho)).
LIMIT = 1.7


def _problems(limit: float = LIMIT):
    """The forward-looking toy's posterior problem, and the same with the price's impact response restricted to at least `limit`."""
    model = toy("forward_looking")
    _, system, _, solve, data = setup("forward_looking", n_periods=60)
    restriction = e.AddRestriction("price_responds_strongly", Restriction("response(p, e, horizons=0)", f">= {limit}"))
    restricted_system = compile_model(restriction.apply(model))
    return build_problem(system, solve, data), build_problem(restricted_system, solver(restricted_system), data)


def _impact(problem, z):
    params = problem.parameters(z)
    return 1.0 / (1.0 - params["price.a"] * params["demand.rho"])


def test_restrictions_make_the_log_prior_minus_infinity_exactly_where_they_fail():
    plain, restricted = _problems()
    z = jax.vmap(plain.draw_prior)(jax.random.split(jax.random.key(0), 400))
    holds = np.asarray(jax.vmap(lambda u: _impact(plain, u))(z)) >= LIMIT
    assert 0.2 < holds.mean() < 0.8, "the restriction should cut the prior, not keep or drop nearly all of it"
    plain_prior, restricted_prior = (np.asarray(jax.vmap(p.log_prior)(z)) for p in (plain, restricted))
    np.testing.assert_array_equal(restricted_prior[holds], plain_prior[holds])
    assert np.all(np.isneginf(restricted_prior[~holds]))
    np.testing.assert_array_equal(np.asarray(jax.vmap(restricted.log_likelihood)(z)), np.asarray(jax.vmap(plain.log_likelihood)(z)))


def test_prior_draws_satisfy_the_restrictions_and_follow_the_truncated_prior():
    plain, restricted = _problems()
    drawn = jax.vmap(restricted.draw_prior)(jax.random.split(jax.random.key(1), 2000))
    impact = np.asarray(jax.vmap(lambda u: _impact(restricted, u))(drawn))
    assert np.all(impact >= LIMIT)
    # Against the plain prior's draws kept where the restriction holds: the same distribution, so the same mean within 5 standard errors.
    reference = np.asarray(jax.vmap(lambda u: _impact(plain, u))(jax.vmap(plain.draw_prior)(jax.random.split(jax.random.key(2), 8000))))
    reference = reference[reference >= LIMIT]
    se = np.sqrt(impact.var() / len(impact) + reference.var() / len(reference))
    assert abs(impact.mean() - reference.mean()) < 5 * se, (impact.mean(), reference.mean(), se)


def test_exact_regression_drops_the_draws_that_break_a_restriction_on_the_coefficients():
    """A VAR without a rotation: the restriction involves only estimated coefficients, so the formula keeps exactly the draws
    where it holds. The response of y[a] to its own error one period on is B[a, a]."""
    rule = e.AddRestriction("persistent", Restriction("response(y[a], u[a], horizons=1)", ">= 0.5"))
    plain, _ = flat_var()
    restricted, _ = flat_var(edits=[*FLAT, rule])
    posterior = estimate(restricted, jax.random.key(0), n_draws=1000)
    B = np.asarray(jax.vmap(restricted.parameters)(jnp.asarray(posterior.particles))["dynamics.B"])
    assert np.all(B[:, 0, 0] >= 0.5)
    unrestricted = estimate(plain, jax.random.key(0), n_draws=1000)
    share = np.mean(np.asarray(jax.vmap(plain.parameters)(jnp.asarray(unrestricted.particles))["dynamics.B"])[:, 0, 0] >= 0.5)
    assert abs(posterior.diagnostics["plausibility"] - share) < 5 * np.sqrt(share * (1 - share) / 1000) + 1e-9


def test_a_sampler_s_draws_are_kept_where_the_restrictions_hold():
    """With the peak method (quick, and the same draws for the same key): the restricted problem's draws are exactly the plain
    problem's draws that meet the restriction, and the share kept is reported. The peak is that of the problem without the
    restriction, so it is reported only when it meets the restriction (here it does not: 5% of the posterior does)."""
    plain, restricted = _problems()
    free = estimate(plain, jax.random.key(4), method="peak")
    kept = estimate(restricted, jax.random.key(4), method="peak")
    holds = np.asarray(jax.vmap(lambda u: _impact(plain, u))(jnp.asarray(free.particles))) >= LIMIT
    assert 0 < holds.sum() < len(holds)
    np.testing.assert_array_equal(kept.particles, free.particles[holds])
    np.testing.assert_array_equal(kept.weights, np.full(holds.sum(), 1.0 / holds.sum()))
    d = kept.diagnostics
    assert d["plausibility"] == holds.mean() and d["draws_sampled"] == len(holds)
    assert _impact(plain, jnp.asarray(free.diagnostics["peak"])) < LIMIT and "peak" not in d and "peak_log_density" not in d
    assert f"{holds.sum()} of {len(holds)} draws meet the restrictions" in d["status"] and "no peak is reported" in d["status"]
    _, loose = _problems(limit=1.0)   # a restriction the peak meets: the peak is the restricted posterior's too
    assert estimate(loose, jax.random.key(4), method="peak").diagnostics["peak"] == free.diagnostics["peak"]


@pytest.mark.medium
def test_a_restricted_posterior_from_chains_matches_importance_sampling_from_the_prior():
    """Plain chains on the restricted problem (which are run without the restriction, their draws kept where it holds, until
    the kept draws pass the convergence tests) against a reference that uses no chain: 400,000 prior draws weighted by the
    likelihood, those meeting the restriction kept. The restriction leaves 5% of the posterior. The mean of the impact
    response and of each parameter must agree within 5 standard errors of the difference: the chains' from the effective
    sample size of the kept draws, the reference's from its weights (for a weighted mean m of x, sqrt(sum w^2 (x - m)^2))."""
    plain, restricted = _problems()
    posterior = estimate(restricted, jax.random.key(3), method="mcmc", **PLAIN_CHAINS, replicas=4, processes=1)
    d = posterior.diagnostics
    assert d["converged"] and d["counted"] == len(posterior.particles) and d["min_ess"] >= 400, d["status"]
    # With the peak search, a first answer is handed over before the later climbs: like the result, the draws that meet the restriction
    handed = []
    searched = estimate(restricted, jax.random.key(3), method="mcmc", replicas=4, processes=1, first_answer=handed.append)
    assert len(handed) == 1 and "plausibility" in handed[0].diagnostics and "a first answer" in handed[0].diagnostics["status"]
    assert np.array_equal(handed[0].particles, searched.particles) and len(handed[0].particles) < handed[0].diagnostics["draws_sampled"]
    assert np.all(np.asarray(jax.vmap(lambda u: _impact(plain, u))(jnp.asarray(handed[0].particles))) >= LIMIT)
    assert d["plausibility"] == len(posterior.particles) / d["draws_sampled"]

    def quantities(z):
        params = plain.parameters(z)
        return jnp.stack([_impact(plain, z), *(params[name] for name in sorted(params))])

    ours = np.asarray(jax.vmap(quantities)(jnp.asarray(posterior.particles)))
    assert np.all(ours[:, 0] >= LIMIT)
    z = jax.lax.map(plain.draw_prior, jax.random.split(jax.random.key(11), 400_000), batch_size=20_000)
    reference = np.asarray(jax.lax.map(quantities, z, batch_size=20_000))
    log_likelihood = np.asarray(jax.lax.map(plain.log_likelihood, z, batch_size=20_000))
    w = np.exp(log_likelihood - log_likelihood.max()) * (reference[:, 0] >= LIMIT)
    w = w / w.sum()
    assert 1.0 / np.sum(w**2) > 1000, "the reference should rest on at least 1,000 effective draws"
    mean = w @ reference
    se = np.hypot(np.sqrt(w**2 @ (reference - mean) ** 2), ours.std(axis=0) / np.sqrt(d["min_ess"]))
    assert np.all(np.abs(ours.mean(axis=0) - mean) < 5 * se), (ours.mean(axis=0), mean, se)


TWO_SHOCK_TRUTH = {"demand.rho": 0.6, "demand.S": [[1.0, 0.3], [0.3, 0.5]], "demand.Q": np.eye(2), "price.a": 0.5}


def _on_simulated_data(model, true: dict, periods: int = 80):
    """The posterior problem of `model` on data simulated from it at the parameter values `true`."""
    system = compile_model(model)
    solve = solver(system)
    dataset = simulate_data(system, solve({k: jnp.asarray(v, dtype=float) for k, v in true.items()}), jax.random.key(4), periods)
    return build_problem(system, solve, arrange(system, dataset, model.data))


def test_ranges_with_a_sampler_on_a_forward_looking_model():
    """Ranges outside the regression formula (stage 1's bounds, second consumer): a forward-looking model whose two shocks are
    mixed by a rotation with no prior. The price's response to the first shock at horizon h is rho^h / (1 - a rho) times the
    first entry of chol(S) q1, and the restriction asks that entry to be at least 0; so over allowed rotations the response runs
    from 0 to rho^h sqrt(S[d1, d1]) / (1 - a rho), for every posterior draw."""
    problem = _on_simulated_data(e.SetPrior("demand.Q", prior="none").apply(toy("two_shock_forward_looking")), TWO_SHOCK_TRUTH)
    report = ("response(p, e[s1], horizons=0..3)",)
    posterior = estimate(problem, jax.random.key(5), method="mcmc", **PLAIN_CHAINS, replicas=4, n_draws=40, report=report, processes=1)
    assert posterior.method == "mcmc (nuts, 1 rung) + ranges" and posterior.diagnostics["plausibility"] == 1.0
    lower, upper = posterior.diagnostics["bounds"][report[0]]
    params = jax.vmap(problem.parameters)(jnp.asarray(posterior.particles))
    rho, a, S11 = (np.asarray(params[k]) for k in ("demand.rho", "price.a", "demand.S"))
    expected = rho[:, None] ** np.arange(4) * np.sqrt(S11[:, 0, 0])[:, None] / (1 - a * rho)[:, None]
    np.testing.assert_allclose(upper, expected, rtol=1e-9)
    np.testing.assert_allclose(lower, 0.0, atol=1e-9)



# A two-variable VAR whose forecast errors are split into two shocks by a rotation, with proper priors on everything: the
# coefficients are not flat, so the exact regression formula does not apply, and no sampler can move the rotation.
ROTATED = """
model: rotated
time: quarterly
sets:
  series: [a, b]
  shocks: [s1, s2]
blocks:
  dynamics:
    outputs: ["y[series]"]
    parameters:
      c:     {shape: [series], prior: "normal(0, 10)"}
      B:     {shape: [series, series], prior: "normal(0, 1)"}
      Sigma: {shape: [series, series], domain: positive_definite, prior: "inverse_wishart(df=4, scale=identity)"}
      Q:     {shape: [series, shocks], domain: orthogonal, prior: uniform}
    shocks:
      "eps[shocks]": "normal(0, 1)"
    equations:
      - "y = c + B @ y(-1) + chol(Sigma) @ Q @ eps"
data:
  a: {observes: "y[a]"}
  b: {observes: "y[b]"}
restrictions:
  first_rises: {quantity: "response(y[a], eps[s1], horizons=0)", require: ">= 0"}
"""
ROTATED_TRUTH = {"dynamics.c": [0.0, 0.0], "dynamics.B": [[0.5, 0.1], [0.0, 0.4]], "dynamics.Sigma": [[1.0, 0.3], [0.3, 0.5]], "dynamics.Q": np.eye(2)}


WITH_ROTATION = {"two_shock_forward_looking": (lambda: toy("two_shock_forward_looking"), TWO_SHOCK_TRUTH, "demand.Q", "response(p, e[s1], horizons=0)"),
                 "rotated": (lambda: load_model(ROTATED), ROTATED_TRUTH, "dynamics.Q", "response(y[a], eps[s1], horizons=0)")}


@pytest.mark.parametrize("name", list(WITH_ROTATION))
def test_a_rotation_with_a_prior_is_drawn_apart_from_the_sampler(name):
    """A rotation with an even prior, proper priors on everything else, in a model the exact formula does not cover (decision
    116): on a forward-looking model with hidden states and on a VAR with proper priors on its coefficients. No sampler can
    move a rotation, so the sampler (here the peak method, which is quick) draws the rest with the rotation held fixed, and
    each draw then gets a rotation from its prior at which the restriction holds. In both models the restriction is that the
    first entry of chol(.) q1 is at least 0, which for a lower-triangular factor is Q[0, 0] >= 0: under the even prior q1 is
    (cos t, sin t) with t uniform on (-pi/2, pi/2), so Q[0, 0] has mean 2/pi and variance 1/2 - 4/pi^2."""
    model, true, q, _ = WITH_ROTATION[name]
    problem = _on_simulated_data(model(), true)
    assert problem.proper and not problem.gradient_ready
    posterior = estimate(problem, jax.random.key(5), method="peak", n_draws=200)
    d = posterior.diagnostics
    assert posterior.method == "peak (normal approximation) + a rotation from its prior" and d["plausibility"] == 1.0 and "bounds" not in d
    assert d["status"].endswith(f"{q} apart (a rotation from its prior): 200 of 200 draws have a rotation that meets the restrictions") and d["peak_search"].startswith("searched")
    values = jax.vmap(problem.parameters)(jnp.asarray(posterior.particles))
    Q = np.asarray(values[q])
    np.testing.assert_allclose(np.einsum("nij,nik->njk", Q, Q), np.broadcast_to(np.eye(2), (200, 2, 2)), atol=1e-12)
    assert np.all(np.asarray(jax.vmap(problem.restriction_values)(values)) >= 0) and Q[:, 0, 0].min() >= 0
    assert abs(Q[:, 0, 0].mean() - 2 / np.pi) < 5 * np.sqrt((0.5 - 4 / np.pi**2) / 200), Q[:, 0, 0].mean()
    assert 0.3 < np.mean(Q[:, 1, 0] > 0) < 0.7                                        # and nothing fixes the sign of the other entry
    with pytest.raises(NotApplicable, match="^the exact regression formula does not apply here: "):   # named, with proper priors: no word of improper ones
        estimate(problem, jax.random.key(5), method="exact_regression")


def test_the_automatic_choice_for_a_rotation_with_no_prior_is_the_formula_only_where_it_applies():
    """No prior on the rotation makes the priors improper, where the automatic choice is the exact formula. A model the
    formula does not cover (the forward-looking toy) goes to the general sampler, which gives ranges with the rotation apart;
    regressions with flat priors stay with the formula. Ranges are of the reported quantities, so with none reported the
    refusal says so."""
    model, true, q, quantity = WITH_ROTATION["two_shock_forward_looking"]
    without_prior = _on_simulated_data(e.SetPrior(q, prior="none").apply(model()), true)
    assert not without_prior.proper and choose_method(without_prior) == "mcmc" and "report" in takes(without_prior, "mcmc")[0]
    flat = load_model(ROTATED)
    for edit in (e.SetPrior("dynamics.c", prior="flat"), e.SetPrior("dynamics.B", prior="flat"), e.SetPrior("dynamics.Sigma", prior="jeffreys"), e.SetPrior("dynamics.Q", prior="none")):
        flat = edit.apply(flat)
    regressions = _on_simulated_data(flat, ROTATED_TRUTH)
    assert choose_method(regressions) == "exact_regression" and "report" in takes(regressions, "exact_regression")[0]
    for problem, method in ((without_prior, "peak"), (regressions, "auto")):
        with pytest.raises(SettingError, match="has no prior, so the results are ranges of the reported quantities: report at least one"):
            estimate(problem, jax.random.key(5), method=method, n_draws=20)
    ranges = estimate(regressions, jax.random.key(5), n_draws=20, report=("response(y[a], eps[s1], horizons=0)",))
    lower, upper = ranges.diagnostics["bounds"]["response(y[a], eps[s1], horizons=0)"]
    assert ranges.method == "exact_regression" and np.all(lower >= -1e-9) and np.all(upper > lower)


@pytest.mark.medium
@pytest.mark.parametrize("name", list(WITH_ROTATION))
def test_chains_with_the_rotation_drawn_apart_give_the_rest_as_the_ranges_route_does(name):
    """The automatic choice for such a model is the general sampler, which now has a route. Everything but the rotation is, draw
    for draw, what the same sampler gives with the rotation left without a prior (the ranges route, checked against a formula
    above); the rotation is a draw at which the restriction holds."""
    model, true, q, quantity = WITH_ROTATION[name]
    problem, without_prior = _on_simulated_data(model(), true), _on_simulated_data(e.SetPrior(q, prior="none").apply(model()), true)
    run = lambda p, method: estimate(p, jax.random.key(5), method=method, **PLAIN_CHAINS, replicas=4, n_draws=200, report=(quantity,), processes=1)
    posterior, ranges = run(problem, "auto"), run(without_prior, "mcmc")   # ranges need a quantity to give ranges of
    d = posterior.diagnostics
    assert posterior.method == "mcmc (nuts, 1 rung) + a rotation from its prior" and d["plausibility"] == 1.0 and d["converged"] and d["min_ess"] >= 400, d["status"]
    ours, theirs = (jax.vmap(p.parameters)(jnp.asarray(draws.particles)) for p, draws in ((problem, posterior), (without_prior, ranges)))
    for parameter in ours:
        if parameter != q:
            np.testing.assert_array_equal(ours[parameter], theirs[parameter])
    assert np.all(np.asarray(jax.vmap(problem.restriction_values)(ours)) >= 0)
