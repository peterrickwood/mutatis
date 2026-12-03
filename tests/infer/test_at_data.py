"""The likelihood computed block by block at the data (decision 87): equal to the joint likelihood when no blocks depend on each
other's current values in a circle, different by exactly the missing term when some do; equations that are not straight lines
in their variables; each block's own sample; identities; and what it refuses."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as ss

from mutatis.compile.system import compile_model
from mutatis.infer.at_data import NotReadable, block_shocks, identity_gaps, log_likelihood_by_block
from mutatis.infer.problem import ProblemError, build_problem
from mutatis.measure.data import Dataset, arrange, quarters
from mutatis.quantities.simulate import simulate_data
from mutatis.spec.yaml_io import load_model
from mutatis.versions.pipeline import prepare, solver
from tests.infer.test_regression import CHAIN, CHAIN_PARAMS, SURVEY, SURVEY_PARAMS, _two_blocks
from tests.infer.test_routes import setup


@pytest.mark.parametrize("name", ["two_variable", "error_correction"])
def test_equals_reading_the_shocks_off_the_whole_model(name):
    _, system, params, solve, data = setup(name, n_periods=60)
    joint, by_block = (build_problem(system, solve, data, route=route) for route in ("read_off", "by_block"))
    z = joint.layout.unconstrain(params)
    np.testing.assert_allclose(by_block.log_likelihood(z), joint.log_likelihood(z), rtol=1e-10)
    np.testing.assert_allclose(by_block.log_prior(z), joint.log_prior(z), rtol=1e-12)
    np.testing.assert_allclose(jax.grad(by_block.log_likelihood)(z), jax.grad(joint.log_likelihood)(z), rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("text, params, series, block", [(SURVEY, SURVEY_PARAMS, "Z", "survey"), (CHAIN, CHAIN_PARAMS, "SPEND", "spending")])
def test_blocks_with_missing_values_use_their_own_periods_and_the_product_is_the_joint_likelihood(text, params, series, block):
    missing = np.zeros(160, dtype=bool)
    missing[50:90] = True
    system, solve, values, data = _two_blocks(text, params, series, missing)
    kalman, by_block = (build_problem(system, solve, data, route=route, start="data") for route in ("kalman", "by_block"))
    assert {b.block: len(b.periods) for b in by_block.at_data.blocks}[block] == 159 - 40
    z = kalman.layout.unconstrain(values)
    np.testing.assert_allclose(by_block.log_likelihood(z), kalman.log_likelihood(z), rtol=1e-8)


CIRCLE = """
model: circle
time: quarterly
blocks:
  first:
    inputs: [y]
    outputs: [x]
    parameters: {p: {prior: "normal(0, 1)"}, s: {prior: "half_normal(scale=1)"}}
    shocks: {e: "normal(0, s)"}
    equations: ["x = p * y + 0.5 * x(-1) + e"]
  second:
    inputs: [x]
    outputs: [y]
    parameters: {q: {prior: "normal(0, 1)"}, s: {prior: "half_normal(scale=1)"}}
    shocks: {f: "normal(0, s)"}
    equations: ["y = q * x + f"]
data:
  X: {observes: x}
  Y: {observes: y}
"""


def test_blocks_in_a_circle_differ_from_the_joint_likelihood_by_the_term_for_how_they_determine_each_other():
    """x depends on this period's y and y on this period's x. The joint density of (x, y) has the factor |1 - p q| a period, the
    change of variables from both shocks to both outputs; block by block, each output is taken as given in the other's equation."""
    model = load_model(CIRCLE)
    system = compile_model(model)
    params = {k: jnp.asarray(v) for k, v in {"first.p": 0.4, "first.s": 0.5, "second.q": -0.7, "second.s": 0.3}.items()}
    dataset = simulate_data(system, solver(system)(params), jax.random.key(0), 80, start_state=np.zeros(system.n_variables))
    data = arrange(system, dataset, model.data)
    joint, by_block = (build_problem(system, solver(system), data, route=route) for route in ("read_off", "by_block"))
    z = joint.layout.unconstrain(params)
    periods = 79
    np.testing.assert_allclose(joint.log_likelihood(z) - by_block.log_likelihood(z), periods * np.log(abs(1 - 0.4 * -0.7)), rtol=1e-9)


GROWTH = """
model: spending-in-logs
time: quarterly
blocks:
  spending:
    inputs: [Y]
    outputs: [C]
    sample: {first: 2001Q1, last: 2010Q4}
    parameters:
      a: {prior: "normal(0, 1)"}
      g: {prior: "normal(0, 1)"}
      b: {prior: "normal(1, 0.5)"}
      s: {prior: "half_normal(scale=1)"}
    shocks: {e: "normal(0, s)"}
    equations:
      - "d(log(C)) = a + g * (log(C(-1)) - b * log(Y(-1))) + e"
  total:
    inputs: [C, G]
    outputs: [D]
    equations: ["D = C + G"]
data:
  C: {observes: C}
  D: {observes: D}
  Y: {feeds: Y}
  G: {feeds: G}
"""


def _growth_data(n=60):
    rng = np.random.default_rng(0)
    a, g, b, s = 0.02, -0.3, 0.9, 0.01
    Y = np.exp(np.cumsum(0.01 + 0.02 * rng.normal(size=n)) + 5)
    G = np.exp(rng.normal(size=n))
    e = s * rng.normal(size=n)
    C = np.empty(n)
    C[0] = np.exp(0.9 * np.log(Y[0]))
    for t in range(1, n):
        C[t] = C[t - 1] * np.exp(a + g * (np.log(C[t - 1]) - b * np.log(Y[t - 1])) + e[t])
    params = {"spending.a": a, "spending.g": g, "spending.b": b, "spending.s": s}
    return Dataset(quarters("1999Q1", n), {"C": C, "Y": Y, "G": G, "D": C + G}), {k: jnp.asarray(v) for k, v in params.items()}, e, s


def test_an_equation_in_logs_over_its_own_sample():
    """Not a straight line in its variables, so nothing is solved: the shock is the equation's remainder at the data, and the
    density of C given the past is the shock's density divided by C (the change of variables from the shock to C)."""
    dataset, params, e, s = _growth_data()
    problem = prepare(load_model(GROWTH), dataset, route="by_block")
    at = problem.at_data
    spending = next(b for b in at.blocks if b.block == "spending")
    used = np.array([dataset.dates.index(at.dates[t]) for t in spending.periods])
    assert at.dates[spending.periods[0]] == "2001Q1" and at.dates[spending.periods[-1]] == "2010Q4" and len(used) == 40
    shocks, _ = block_shocks(problem.system, at, spending, params)
    np.testing.assert_allclose(np.ravel(shocks), e[used], atol=1e-12)
    expected = ss.norm(0, s).logpdf(e[used]).sum() - np.log(dataset.series["C"][used]).sum()
    z = problem.layout.unconstrain(params)
    np.testing.assert_allclose(problem.log_likelihood(z), expected, rtol=1e-12)
    assert list(log_likelihood_by_block(problem.system, at, params)) == ["spending"]           # the identity adds nothing
    assert np.all(np.isfinite(jax.grad(problem.log_posterior)(z)))


def test_a_sample_with_gaps_uses_only_the_quarters_inside_its_spans():
    """Decision 95. The same hand calculation as above, over two spans with three quarters left out between them; and the
    likelihood is the sum of the likelihoods of the two spans taken one at a time."""
    dataset, params, e, s = _growth_data()
    spans = "[{first: 2001Q1, last: 2004Q2}, {first: 2005Q2, last: 2010Q4}]"

    def problem_with(sample):
        return prepare(load_model(GROWTH.replace("{first: 2001Q1, last: 2010Q4}", sample)), dataset, route="by_block")

    problem = problem_with(spans)
    at = problem.at_data
    spending = next(b for b in at.blocks if b.block == "spending")
    dates = [at.dates[t] for t in spending.periods]
    assert len(dates) == 37 and dates[0] == "2001Q1" and dates[-1] == "2010Q4" and not {"2004Q3", "2004Q4", "2005Q1"} & set(dates)
    assert dates[13:15] == ["2004Q2", "2005Q2"]
    used = np.array([dataset.dates.index(d) for d in dates])
    shocks, _ = block_shocks(problem.system, at, spending, params)
    np.testing.assert_allclose(np.ravel(shocks), e[used], atol=1e-12)
    z = problem.layout.unconstrain(params)
    np.testing.assert_allclose(problem.log_likelihood(z), ss.norm(0, s).logpdf(e[used]).sum() - np.log(dataset.series["C"][used]).sum(), rtol=1e-12)
    parts = [problem_with(one).log_likelihood(z) for one in ("{first: 2001Q1, last: 2004Q2}", "{first: 2005Q2, last: 2010Q4}")]
    np.testing.assert_allclose(problem.log_likelihood(z), parts[0] + parts[1], rtol=1e-12)
    with pytest.raises(NotReadable, match="not among the periods"):
        problem_with("[{first: 2001Q1, last: 2004Q2}, {first: 2005Q2, last: 2030Q4}]")


def test_how_far_identities_are_from_holding_at_the_data_is_reported_not_refused():
    dataset, params, _, _ = _growth_data()
    problem = prepare(load_model(GROWTH), dataset, route="by_block")
    assert identity_gaps(problem.system, problem.at_data, params)["total"] < 1e-12
    dataset.series["D"][30] += 0.25
    moved = prepare(load_model(GROWTH), dataset, route="by_block")
    np.testing.assert_allclose(identity_gaps(moved.system, moved.at_data, params)["total"], 0.25, rtol=1e-9)
    z = problem.layout.unconstrain(params)
    assert float(moved.log_likelihood(z)) == float(problem.log_likelihood(z))                  # the spending block does not use D


def test_what_it_refuses():
    dataset, _, _, _ = _growth_data()
    with pytest.raises(ProblemError, match="only when the likelihood is computed block by block"):   # a block's sample, on another route
        prepare(load_model(GROWTH), dataset, route="kalman")
    with pytest.raises(NotReadable, match="not among the periods"):
        prepare(load_model(GROWTH.replace("2010Q4", "2030Q4")), dataset, route="by_block")
    for name, message in (("forward_looking", "expectations"), ("hidden_level", "every variable must be read from the data")):
        _, system, _, solve, data = setup(name)
        with pytest.raises(NotReadable, match=message):
            build_problem(system, solve, data, route="by_block")
    shared = CIRCLE.replace('shocks: {f: "normal(0, s)"}\n    equations: ["y = q * x + f"]', 'equations: ["y = q * x"]')
    two_shocks = CIRCLE.replace('equations: ["x = p * y + 0.5 * x(-1) + e"]', 'equations: ["x = p * y + 0.5 * x(-1) + e * e"]')
    model = load_model(two_shocks)
    system = compile_model(model)
    data = arrange(system, Dataset(quarters("2000Q1", 5), {"X": np.ones(5), "Y": np.ones(5)}), model.data)
    with pytest.raises(NotReadable, match="straight line"):
        build_problem(system, solver(system), data, route="by_block")
    identity = compile_model(load_model(shared))
    assert "second" in {b.block for b in build_problem(identity, solver(identity), data, route="by_block").at_data.blocks}


def test_the_peak_under_flat_priors_is_the_least_squares_estimate(tmp_path):
    """An equation that is not linear in its coefficients (g multiplies b), so the exact regression formula does not apply: the
    peak method, with flat priors, gives the nonlinear least-squares estimate computed separately here; and a run stores the
    peak beside each parameter's draws."""
    import scipy.optimize as so

    from mutatis.infer.estimate import estimate
    from mutatis.infer.regression import NotApplicable
    from mutatis.versions import run as runs

    dataset, _, _, _ = _growth_data(n=80)
    flat = GROWTH
    for name in ("a", "g"):
        flat = flat.replace(f'{name}: {{prior: "normal(0, 1)"}}', f"{name}: {{prior: flat}}")
    flat = flat.replace('b: {prior: "normal(1, 0.5)"}', "b: {prior: flat}").replace('s: {prior: "half_normal(scale=1)"}', "s: {prior: flat, domain: positive}")
    model = load_model(flat)
    problem = prepare(model, dataset, route="by_block")
    assert not problem.proper
    with pytest.raises(NotApplicable, match="peak and mcmc"):
        estimate(problem, jax.random.key(0))

    C, Y, i = dataset.series["C"], dataset.series["Y"], np.arange(dataset.dates.index("2001Q1"), dataset.dates.index("2010Q4") + 1)
    remainder = lambda c: np.log(C[i]) - np.log(C[i - 1]) - c[0] - c[1] * (np.log(C[i - 1]) - c[2] * np.log(Y[i - 1]))
    least_squares = so.least_squares(remainder, [0.0, -0.1, 1.0], xtol=1e-15, ftol=1e-15, gtol=1e-15).x

    result = runs.run(model, dataset, store=tmp_path, route="by_block", method="peak")
    found = result.summary["parameters"]
    np.testing.assert_allclose([found[f"spending.{k}"]["peak"] for k in "agb"], least_squares, rtol=1e-6)
    assert result.run["method"] == "peak (normal approximation)" and "1 certified peak" in result.summary["status"]


TWO_EQUATIONS = GROWTH.replace("""  total:
    inputs: [C, G]
    outputs: [D]
    equations: ["D = C + G"]
""", """  total:
    inputs: [C, G]
    outputs: [D]
    parameters:
      k: {prior: "normal(0, 5)"}
      h: {prior: "normal(0, 5)"}
      s: {prior: "half_normal(scale=5)"}
    shocks: {e: "normal(0, s)"}
    equations: ["D = k + h * (C + G) + e"]
""")


def test_blocks_that_share_no_unknowns_are_estimated_separately_and_put_together(tmp_path):
    """Two estimated blocks with their own parameters: the problem falls into two parts, and estimating each alone gives the
    same peak as estimating both at once. A parameter both blocks use, or a prior that names another block's parameter,
    ties them into one part."""
    from mutatis.infer.estimate import estimate
    from mutatis.infer.mcmc import peak

    dataset, _, _, _ = _growth_data(n=80)
    dataset.series["D"][:] = 0.3 + 1.1 * (dataset.series["C"] + dataset.series["G"]) + 0.05 * np.random.default_rng(1).normal(size=80)
    problem = prepare(load_model(TWO_EQUATIONS), dataset, route="by_block")
    parts = problem.components()
    assert [[u.name for u in part.layout.unknowns] for part in parts] == [[f"spending.{k}" for k in "agbs"], [f"total.{k}" for k in "khs"]]
    assert [[b.block for b in part.at_data.stochastic] for part in parts] == [["spending"], ["total"]]
    z = jnp.asarray(np.random.default_rng(2).normal(size=problem.size))
    np.testing.assert_allclose(parts[0].log_posterior(z[:4]) + parts[1].log_posterior(z[4:]), problem.log_posterior(z), rtol=1e-12)

    separately = estimate(problem, jax.random.key(0), method="peak")
    at_once = peak(problem, jax.random.key(0))
    assert "2 parts estimated separately" in separately.diagnostics["status"] and separately.particles.shape == (2000, 7)
    np.testing.assert_allclose(separately.diagnostics["peak"], at_once.diagnostics["peak"], rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(separately.particles.std(axis=0), at_once.particles.std(axis=0), rtol=0.15)

    # a model-level parameter in one block's equation and in the prior of another block's parameter ties the two into one part
    level = TWO_EQUATIONS.replace("blocks:\n", 'parameters:\n  w: {prior: "normal(0, 1)"}\nblocks:\n', 1)
    in_one = level.replace("b * log(Y(-1))) + e", "b * log(Y(-1))) + w + e")
    tied = in_one.replace('k: {prior: "normal(0, 5)"}', 'k: {prior: "normal(w, 5)"}')
    names = lambda text: [[u.name for u in part.layout.unknowns] for part in prepare(load_model(text), dataset, route="by_block").components()]
    assert names(in_one) == [["w"] + [f"spending.{k}" for k in "agbs"], [f"total.{k}" for k in "khs"]]
    assert len(names(tied)) == 1 and len(names(tied)[0]) == 8
