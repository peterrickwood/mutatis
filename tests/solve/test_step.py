"""A model stepped by solving its equations in every period (`mutatis.solve.step`): equal to the linear solve where the
equations are straight lines, right on equations that are not, and a period that cannot be solved is not a number."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.compile.system import compile_model
from mutatis.solve.linear import SolveError, solve_linear
from mutatis.solve.step import step_solver
from mutatis.spec.yaml_io import load_model
from mutatis.versions.pipeline import solver
from tests.infer.test_routes import PARAMS
from tests.spec.fixtures import toy


@pytest.mark.parametrize("name", ["two_variable", "error_correction", "hidden_level_outside", "sectors"])
def test_on_straight_line_equations_a_step_is_the_linear_solves(name):
    system = compile_model(toy(name))
    params = {**system.fixed_parameters(), **{k: jnp.asarray(v, dtype=float) for k, v in PARAMS[name].items()}}
    linear, stepped = solve_linear(system, params), step_solver(system)(params)
    rng = np.random.default_rng(0)
    for _ in range(3):
        state, shocks, outside = (jnp.asarray(rng.normal(size=n)) for n in (system.n_variables, len(system.shock_labels), len(system.outside_labels)))
        np.testing.assert_allclose(stepped.step(state, shocks, outside), linear.step(state, shocks, outside), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(stepped.observe(state), linear.observe(state), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(jax.jacfwd(stepped.step)(state, shocks, outside), jax.jacfwd(linear.step)(state, shocks, outside), rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(stepped.shock_log_prob(shocks), linear.shock_log_prob(shocks), rtol=1e-12)
    assert stepped.linear_form() is None and stepped.initial_gaussian() is None
    assert not system.stepped_exactly                                   # so the pipeline still solves these once


LOGS = """
model: spending-in-logs
time: quarterly
blocks:
  spending:
    inputs: [Y]
    outputs: [C]
    parameters: {a: {fixed: 0.02}, g: {prior: "normal(0, 1)"}, b: {fixed: 0.9}, s: {fixed: 0.01}}
    shocks: {e: "normal(0, s)"}
    equations:
      - "d(log(C)) = a + g * (log(C(-1)) - b * log(Y(-1))) + e"
  total:
    inputs: [C, G]
    outputs: [D]
    equations: ["D * D = (C + G) * (C + G)"]
data:
  C: {observes: C}
  D: {observes: D}
  Y: {feeds: Y}
  G: {feeds: G}
"""


def test_equations_that_are_not_straight_lines():
    """Spending grows by an equation in logs, and total demand solves a quadratic within the period (written so on purpose)."""
    system = compile_model(load_model(LOGS))
    assert system.stepped_exactly
    solve = solver(system)
    labels = system.variable_labels
    state = jnp.zeros(system.n_variables).at[jnp.array([labels.index(v) for v in ("C", "D", "Y@now")])].set(jnp.array([50.0, 60.0, 120.0]))
    outside = jnp.zeros(len(system.outside_labels)).at[jnp.array([system.outside_labels.index(v) for v in ("Y", "G")])].set(jnp.array([125.0, 7.0]))

    def spending(g, e=0.003):
        return solve({**system.fixed_parameters(), "spending.g": g}).step(state, jnp.array([e]), outside)[labels.index("C")]

    expected = lambda g: 50.0 * jnp.exp(0.02 + g * (jnp.log(50.0) - 0.9 * jnp.log(120.0)) + 0.003)
    np.testing.assert_allclose(spending(jnp.asarray(-0.3)), expected(-0.3), rtol=1e-12)
    np.testing.assert_allclose(jax.grad(spending)(jnp.asarray(-0.3)), jax.grad(expected)(-0.3), rtol=1e-9)   # through the solve
    after = solve({**system.fixed_parameters(), "spending.g": jnp.asarray(-0.3)}).step(state, jnp.array([0.003]), outside)
    np.testing.assert_allclose(after[labels.index("D")], after[labels.index("C")] + 7.0, rtol=1e-10)
    np.testing.assert_allclose(after[labels.index("Y@now")], 125.0)                                         # the copy kept for next period's lag


def test_a_period_that_cannot_be_solved_is_not_a_number_and_expectations_are_refused():
    unsolvable = compile_model(load_model(LOGS.replace('equations: ["D * D = (C + G) * (C + G)"]', 'equations: ["D * D = -1 - C * C"]')))
    after = solver(unsolvable)({**unsolvable.fixed_parameters(), "spending.g": jnp.asarray(-0.3)}).step(jnp.ones(unsolvable.n_variables), jnp.zeros(1), jnp.ones(2))
    assert np.all(np.isnan(np.asarray(after)))
    with pytest.raises(SolveError, match="expectations"):
        step_solver(compile_model(toy("forward_looking")))


INCOME = """
model: income
time: quarterly
blocks:
  other:
    inputs: [N, K]
    outputs: [X]
    parameters: {a: {fixed: -0.28}, g: {fixed: -0.26}, s: {fixed: 0.05}}
    shocks: {e: "normal(0, s)"}
    equations: ["d(log(X)) = a + g * (log(X(-1)) - log(N(-1) - K(-1))) + e"]
  sums:
    inputs: [X, K, P, B]
    outputs: [S, R, V, W]
    equations:
      - "S = K + X"
      - "R = S / P"
      - "V = S - B - K / 7"
      - "W = V / (S - K / 7)"
data:
  X: {observes: X}
  S: {observes: S}
  R: {observes: R}
  V: {observes: V}
  W: {observes: W}
  N: {feeds: N}
  K: {feeds: K}
  P: {feeds: P}
  B: {feeds: B}
"""


def test_levels_in_the_hundreds_of_thousands_are_solved():
    """An equation in logs beside identities among levels in the hundreds of thousands (the shape of a national-accounts
    model). Rounding leaves the identities a remainder near 1e-11, which a fixed tolerance on the remainders never accepts:
    the plain root search reports failure at these values, with the answer in hand. The step measures each equation against
    the size of its own terms and solves it."""
    from mutatis.numerics.rootfind import find_root
    from mutatis.numerics.status import Status

    system = compile_model(load_model(INCOME))
    labels, fed = system.variable_labels, system.outside_labels
    X0, K, N, P, B = 153020.44618221774, 353459.8706687796, 778273.4524427993, 154.3624991465423, 503118.83018481976
    values = {"X": X0, "S": X0 + K, "R": (X0 + K) / P, "V": X0 + K - B - K / 7, "W": 0.1, "N@now": N, "K@now": K}
    state = jnp.zeros(system.n_variables).at[jnp.array([labels.index(v) for v in values])].set(jnp.array(list(values.values())))
    outside = jnp.zeros(len(fed)).at[jnp.array([fed.index(v) for v in ("N", "K", "P", "B")])].set(jnp.array([N * 1.01, K * 1.01, P * 1.002, B * 1.01]))
    solved = solver(system)(system.fixed_parameters())
    assert find_root(solved.period, state, (state, jnp.zeros(1), outside, solved.params))[1] != Status.OK
    after = dict(zip(labels, np.asarray(solved.step(state, jnp.zeros(1), outside))))
    x = X0 * np.exp(-0.28 - 0.26 * (np.log(X0) - np.log(N - K)))
    s_ = K * 1.01 + x
    expected = {"X": x, "S": s_, "R": s_ / (P * 1.002), "V": s_ - B * 1.01 - K * 1.01 / 7, "W": (s_ - B * 1.01 - K * 1.01 / 7) / (s_ - K * 1.01 / 7)}
    for name, value in expected.items():
        np.testing.assert_allclose(after[name], value, rtol=1e-12, err_msg=name)
