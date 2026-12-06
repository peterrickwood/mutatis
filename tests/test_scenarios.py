"""Scenarios (decision 91): a variable held on a path, the shock that adjusts, and the baseline; one definition through the step
of any solved model. Checked on a VAR and a forward-looking model against formulas, on a model that is not linear from a date
in the data, and through a stored run, where every posterior draw gives a path."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.compile.system import compile_model
from mutatis.quantities.expressions import Context, QuantityError, evaluate_quantity
from mutatis.quantities.scenario import ScenarioError
from mutatis.spec import edits as e
from mutatis.spec.diff import diff
from mutatis.spec.model import Hold, Scenario
from mutatis.spec.yaml_io import SpecError, dump_model, load_model
from mutatis.versions import run as runs
from mutatis.versions.pipeline import prepare, solver
from tests.infer.test_at_data import GROWTH, _growth_data
from tests.infer.test_routes import PARAMS
from tests.spec.fixtures import toy


def _context(name, scenarios):
    system = compile_model(replace(toy(name), scenarios=scenarios))
    params = {**system.fixed_parameters(), **{k: jnp.asarray(v, dtype=float) for k, v in PARAMS[name].items()}}
    return Context(system, solver(system)(params), jnp.zeros((0, len(system.observations))), jnp.zeros((0, len(system.outside_labels))), None, {}), params


def test_a_var_held_on_a_path_and_then_released():
    """y = c + B y(-1) + u. Holding y[a] one above baseline for three quarters with u[a] adjusting: the gap to baseline d(t)
    is B d(t-1) plus whatever u[a] must add to bring its first element to 1, and B d(t-1) once released. Held for one quarter
    only, it is the response to a unit shock, which is an existing quantity."""
    scenarios = {"three": Scenario(8, hold=(Hold("y[a]", "u[a]", add=1.0, periods=3),)), "one": Scenario(8, hold=(Hold("y[a]", "u[a]", add=1.0, periods=1),))}
    ctx, params = _context("two_variable", scenarios)
    B = np.asarray(params["dynamics.B"])
    gap = np.stack([np.asarray(evaluate_quantity(f"scenario(three, y[{v}]) - baseline(three, y[{v}])", ctx)) for v in "ab"], axis=1)
    expected, d = [], np.zeros(2)
    for t in range(8):
        d = B @ d
        if t < 3:
            d[0] = 1.0
        expected.append(d.copy())
    np.testing.assert_allclose(gap, expected, atol=1e-12)
    for v in "ab":
        np.testing.assert_allclose(evaluate_quantity(f"scenario(one, y[{v}]) - baseline(one, y[{v}])", ctx), evaluate_quantity(f"response(y[{v}], u[a], horizons=0..7)", ctx), atol=1e-12)


def test_a_forward_looking_model_does_not_anticipate_what_is_held_later():
    """Demand x follows x = rho x(-1) + e and the price is p = x + a E p(+1) = x / (1 - a rho). With x held one above baseline
    for two quarters, the price each quarter is what that quarter's x alone implies: people expect x to decay from where it
    is, not to be held again."""
    ctx, params = _context("forward_looking", {"held": Scenario(6, hold=(Hold("x", "e", add=1.0, periods=2),))})
    rho, a = float(params["demand.rho"]), float(params["price.a"])
    x = np.array([1.0, 1.0, rho, rho**2, rho**3, rho**4])
    np.testing.assert_allclose(evaluate_quantity("scenario(held, x) - baseline(held, x)", ctx), x, atol=1e-12)
    np.testing.assert_allclose(evaluate_quantity("scenario(held, p) - baseline(held, p)", ctx), x / (1 - a * rho), atol=1e-12)


SCENARIO = """
scenarios:
  spending_up:
    start: 2012Q1
    periods: 6
    hold:
      - {variable: C, adjusting: spending.e, scale: 1.01, periods: 2}
"""


def test_a_model_that_is_not_linear_starts_from_a_date_in_the_data():
    """Spending in logs: the baseline runs from the data's state before 2012Q1 with income and G from the data and no shocks;
    in the scenario spending is 1% above baseline for two quarters, then follows its equation from there."""
    dataset, params, _, _ = _growth_data(n=80)
    problem = prepare(load_model(GROWTH + SCENARIO), dataset, route="by_block")
    ctx = problem.context({**problem.layout.fixed, **params})
    C, Y, G, t0 = dataset.series["C"], dataset.series["Y"], dataset.series["G"], dataset.dates.index("2012Q1")
    a, g, b = (float(params[f"spending.{k}"]) for k in "agb")
    grow = lambda c, t: c * np.exp(a + g * (np.log(c) - b * np.log(Y[t - 1])))
    baseline, scenario, c0, c1 = [], [], C[t0 - 1], C[t0 - 1]
    for h in range(6):
        c0 = grow(c0, t0 + h)
        c1 = 1.01 * c0 if h < 2 else grow(c1, t0 + h)
        baseline.append(c0), scenario.append(c1)
    np.testing.assert_allclose(evaluate_quantity("baseline(spending_up, C)", ctx), baseline, rtol=1e-10)
    np.testing.assert_allclose(evaluate_quantity("scenario(spending_up, C)", ctx), scenario, rtol=1e-10)
    np.testing.assert_allclose(evaluate_quantity("scenario(spending_up, D) - scenario(spending_up, C)", ctx), G[t0:t0 + 6], rtol=1e-9)   # the identity, within each quarter
    assert float(evaluate_quantity("scenario(spending_up, C) / baseline(spending_up, C)", ctx)[3]) < 1.01                                     # error correction pulls it back


def test_what_a_scenario_needs():
    dataset, params, _, _ = _growth_data(n=80)
    values = lambda problem: {**problem.layout.fixed, **params}
    for change, message in ((("2012Q1", "2030Q1"), "not in the data"), (("periods: 6", "periods: 60"), "every outside variable"), (("spending.e", "nothing.e"), "matches 0 shocks")):
        problem = prepare(load_model(GROWTH + SCENARIO.replace(*change)), dataset, route="by_block")
        with pytest.raises((ScenarioError, QuantityError), match=message):
            evaluate_quantity("scenario(spending_up, C)", problem.context(values(problem)))
    problem = prepare(load_model(GROWTH + SCENARIO), dataset, route="by_block")
    with pytest.raises(QuantityError, match="no scenario"):
        evaluate_quantity("scenario(other, C)", problem.context(values(problem)))
    for wrong in ("periods: 0", "start: 2012", "periods: 6\n    extra: 1"):
        with pytest.raises(SpecError):
            load_model(GROWTH + SCENARIO.replace("periods: 6", wrong, 1) if wrong.startswith("periods") else GROWTH + SCENARIO.replace("start: 2012Q1", wrong))
    with pytest.raises(SpecError, match="may appear once"):
        load_model(GROWTH + SCENARIO + "      - {variable: D, adjusting: spending.e}\n")


def test_scenarios_are_read_written_and_edited():
    plain, with_scenario = load_model(GROWTH), load_model(GROWTH + SCENARIO)
    assert with_scenario.scenarios["spending_up"] == Scenario(6, "2012Q1", (Hold("C", "spending.e", scale=1.01, periods=2),))
    assert load_model(dump_model(with_scenario)) == with_scenario
    edits = diff(plain, with_scenario)
    assert [edit.op for edit in edits] == ["add_scenario"] and e.apply_edits(plain, edits) == with_scenario
    assert e.edit_from_dict(edits[0].to_dict()) == edits[0]
    assert e.apply_edits(with_scenario, diff(with_scenario, plain)) == plain


def test_every_posterior_draw_gives_a_scenario_path(tmp_path):
    """Through a stored run: the reported response of spending, in per cent of baseline, has a spread, because each draw of the
    parameters gives its own path (here the draws of the peak method's normal approximation)."""
    dataset, _, _, _ = _growth_data(n=80)
    report = ("100 * (scenario(spending_up, C) / baseline(spending_up, C) - 1)",)
    result = runs.run(load_model(GROWTH + SCENARIO), dataset, store=tmp_path, route="by_block", method="peak", report=report)
    response = result.summary["quantities"][report[0]]
    np.testing.assert_allclose(response["mean"][:2], [1.0, 1.0], atol=1e-8)
    assert np.all(np.asarray(response["sd"][:2]) < 1e-8) and np.all(np.asarray(response["sd"][2:]) > 0)
    assert 0 < response["mean"][5] < response["mean"][2] < 1.0


def test_a_variable_in_large_levels_is_held_to_the_precision_of_its_own_size():
    """Held variables in the hundreds of thousands: the adjusting shock is found to rounding error of the variable's size, not
    to a fixed number of decimals, which arithmetic at that size cannot deliver."""
    from mutatis.measure.data import Dataset, quarters
    from mutatis.quantities.scenario import scenario_paths
    from tests.solve.test_step import INCOME

    n = 16
    grow = 1.01 ** np.arange(n)
    N, K, P, B = 778273.4524427993 * grow, 353459.8706687796 * grow, 154.3624991465423 * 1.002 ** np.arange(n), 503118.83018481976 * grow
    X = np.empty(n)
    X[0] = 153020.44618221774
    for t in range(1, n):
        X[t] = X[t - 1] * np.exp(-0.28 - 0.26 * (np.log(X[t - 1]) - np.log(N[t - 1] - K[t - 1])))
    S = K + X
    V = S - B - K / 7
    dataset = Dataset(quarters("2000Q1", n), {"X": X, "S": S, "R": S / P, "V": V, "W": V / (S - K / 7), "N": N, "K": K, "P": P, "B": B})
    problem = prepare(load_model(INCOME), dataset, route="by_block")
    solved = problem.solve({k: jnp.asarray(v) for k, v in problem.layout.fixed.items()})
    labels = problem.system.variable_labels
    scenario = Scenario(periods=8, start="2001Q1", hold=(Hold("S", "other.e", scale=1.01, periods=6),))
    baseline, held = (np.asarray(path) for path in scenario_paths(problem.system, solved, scenario, problem.data))
    np.testing.assert_allclose(baseline[:, labels.index("S")], S[4:12], rtol=1e-12)                  # no shocks: the data's own path
    assert np.all(np.isfinite(held))
    np.testing.assert_allclose(held[:6, labels.index("S")], 1.01 * baseline[:6, labels.index("S")], rtol=1e-12)
    np.testing.assert_allclose(held[:6, labels.index("X")], 1.01 * S[4:10] - K[4:10], rtol=1e-11)   # what the identity S = K + X then requires


def test_a_path_that_changes_over_time_and_a_path_taken_from_another_scenario():
    """Decision 98, on the VAR y = c + B y(-1) + u, in which y[b] feeds y[a] and not the reverse. `up_then_back` holds y[b] one
    above baseline for two quarters and at baseline for three more. `alone` holds y[b] one above for one quarter and lets go.
    `same_path` keeps y[b] where it is in `alone` for all eight quarters while y[a] is held at baseline: y[b]'s gap is the
    same, with its effect on y[a] shut off."""
    scenarios = {"up_then_back": Scenario(8, hold=(Hold("y[b]", "u[b]", add=(1.0, 1.0, 0.0, 0.0, 0.0)),)),
                 "alone": Scenario(8, hold=(Hold("y[b]", "u[b]", add=1.0, periods=1),)),
                 "same_path": Scenario(8, hold=(Hold("y[b]", "u[b]", as_in="alone"), Hold("y[a]", "u[a]")))}
    assert scenarios["up_then_back"].hold[0].periods == 5
    ctx, params = _context("two_variable", scenarios)
    B = np.asarray(params["dynamics.B"])
    gap = lambda name: np.stack([np.asarray(evaluate_quantity(f"scenario({name}, y[{v}]) - baseline({name}, y[{v}])", ctx)) for v in "ab"], axis=1)
    expected, d = [], np.zeros(2)
    for held in [1.0, 1.0, 0.0, 0.0, 0.0, None, None, None]:
        d = B @ d
        if held is not None:
            d[1] = held
        expected.append(d.copy())
    np.testing.assert_allclose(gap("up_then_back"), expected, atol=1e-12)
    assert abs(expected[2][0]) > 0.1 and expected[2][1] == 0.0                     # y[b] is back at baseline while y[a] still carries its effect
    np.testing.assert_allclose(gap("same_path")[:, 1], gap("alone")[:, 1], atol=1e-12)
    np.testing.assert_allclose(gap("same_path")[:, 0], 0.0, atol=1e-12)
    assert np.abs(gap("alone")[:, 0]).max() > 0.05 and gap("alone")[3, 1] > 0.01   # in `alone` y[a] does move, and y[b] decays by itself
    for wrong, message in (({"a": Scenario(8, hold=(Hold("y[a]", "u[a]", as_in="nowhere"),))}, "does not have"),
                           ({"a": Scenario(8, hold=(Hold("y[a]", "u[a]", as_in="b"),)), "b": Scenario(8, hold=(Hold("y[a]", "u[a]", as_in="a"),))}, "follows this one"),
                           ({"a": Scenario(8, hold=(Hold("y[a]", "u[a]", as_in="b"),)), "b": Scenario(4, hold=(Hold("y[a]", "u[a]", add=1.0),))}, "last at least")):
        ctx, _ = _context("two_variable", wrong)
        with pytest.raises((ScenarioError, QuantityError), match=message):
            evaluate_quantity("scenario(a, y[a])", ctx)
    with pytest.raises(ValueError, match="path of additions has 2 values"):
        Hold("y[a]", "u[a]", add=(1.0, 0.0), periods=3)
    with pytest.raises(ValueError, match="takes no `add`"):
        Hold("y[a]", "u[a]", add=1.0, as_in="alone")
    text = dump_model(replace(toy("two_variable"), scenarios=scenarios))
    assert load_model(text).scenarios == scenarios and "as_in: alone" in text


def test_with_no_start_a_model_that_is_not_linear_begins_as_late_as_the_data_allow():
    """Decision 98. Spending in logs cannot begin from zero. With 80 quarters of data from 1999Q1 and a scenario of 6, the last
    quarter with the state before it and income and G for six quarters is 2017Q3; with G missing in the last two quarters it is
    2017Q1. The paths are those of the same scenario with that start written out."""
    from mutatis.quantities.scenario import latest_start

    dataset, params, _, _ = _growth_data(n=80)
    undated = SCENARIO.replace("    start: 2012Q1\n", "")
    for missing, expected in ((0, "2017Q3"), (2, "2017Q1")):
        if missing:
            dataset.series["G"][-missing:] = np.nan
        problem = prepare(load_model(GROWTH + undated), dataset, route="by_block")
        assert latest_start(problem.system, 6, problem.data)[0] == expected
        dated = prepare(load_model(GROWTH + SCENARIO.replace("2012Q1", expected)), dataset, route="by_block")
        for which in ("scenario", "baseline"):
            ours = evaluate_quantity(f"{which}(spending_up, C)", problem.context({**problem.layout.fixed, **params}))
            np.testing.assert_allclose(ours, evaluate_quantity(f"{which}(spending_up, C)", dated.context({**dated.layout.fixed, **params})), rtol=1e-12)
            assert np.all(np.isfinite(ours))
