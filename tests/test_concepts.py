"""Shared names (decision 96): a `concepts:` section gives a name to an expression in a model's own variables, or to one of its
shocks, so that one scenario and one report serve models that name and measure things differently. Checked on a VAR and a
forward-looking model against formulas, on a model that is not linear, and for what a shared name may not be."""

from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.compile.expand import CompileError
from mutatis.compile.system import compile_model
from mutatis.quantities.expressions import QuantityError, evaluate_quantity
from mutatis.quantities.scenario import ScenarioError
from mutatis.spec import edits as e
from mutatis.spec.diff import diff
from mutatis.spec.model import Hold, Scenario
from mutatis.spec.yaml_io import SpecError, dump_model, load_model
from mutatis.versions.pipeline import prepare
from tests.infer.test_at_data import GROWTH, _growth_data
from tests.spec.fixtures import toy
from tests.test_scenarios import _context

# One scenario and one report, written against shared names only: the rate one above baseline for two periods.
RISE = [e.AddScenario("rise", Scenario(6, hold=(Hold("rate", "policy_shock", add=1.0, periods=2),)))]
REPORT = ["scenario(rise, rate) - baseline(rise, rate)", "scenario(rise, activity) - baseline(rise, activity)"]


def _report(name, concepts):
    model = e.apply_edits(replace(toy(name), concepts=concepts), RISE)
    ctx, params = _context(name, model.scenarios)
    ctx.system = compile_model(model)
    return [np.asarray(evaluate_quantity(q, ctx)) for q in REPORT], params


def test_one_scenario_and_one_report_serve_two_kinds_of_model():
    """In the VAR the rate is four times y[a] (as a quarterly rate is to an annual one) and activity is y[b] in hundredths. In
    the forward-looking model the rate is demand x and activity is the price p. The same scenario and report give, in each,
    what holding that model's own variable gives."""
    (rate, activity), params = _report("two_variable", {"rate": "4 * y[a]", "activity": "100 * y[b]", "policy_shock": "u[a]"})
    B, d, expected = np.asarray(params["dynamics.B"]), np.zeros(2), []
    for t in range(6):
        d = B @ d
        if t < 2:
            d[0] = 0.25          # the rate one above baseline is y[a] a quarter above
        expected.append(d.copy())
    np.testing.assert_allclose(rate, 4 * np.array(expected)[:, 0], atol=1e-12)
    np.testing.assert_allclose(activity, 100 * np.array(expected)[:, 1], atol=1e-10)

    (rate, activity), params = _report("forward_looking", {"rate": "x", "activity": "p", "policy_shock": "demand.e"})
    rho, a = float(params["demand.rho"]), float(params["price.a"])
    x = np.array([1.0, 1.0, rho, rho**2, rho**3, rho**4])
    np.testing.assert_allclose(rate, x, atol=1e-12)
    np.testing.assert_allclose(activity, x / (1 - a * rho), atol=1e-12)


def test_a_shared_name_held_in_a_model_that_is_not_linear():
    """Spending in logs. Holding the shared name log_spending 0.01 above baseline is holding spending itself at exp(0.01) times
    baseline; and the name reads the same paths as the expression written out."""
    dataset, params, _, _ = _growth_data(n=80)
    scenarios = """
scenarios:
  by_name:  {start: 2012Q1, periods: 6, hold: [{variable: log_spending, adjusting: surprise, add: 0.01, periods: 2}]}
  directly: {start: 2012Q1, periods: 6, hold: [{variable: C, adjusting: spending.e, scale: %.17g, periods: 2}]}
concepts:
  log_spending: "log(C)"
  surprise: spending.e
""" % np.exp(0.01)
    problem = prepare(load_model(GROWTH + scenarios), dataset, route="by_block")
    ctx = problem.context({**problem.layout.fixed, **params})
    for variable in ("C", "D"):
        np.testing.assert_allclose(evaluate_quantity(f"scenario(by_name, {variable})", ctx), evaluate_quantity(f"scenario(directly, {variable})", ctx), rtol=1e-10)
    np.testing.assert_allclose(evaluate_quantity("scenario(by_name, log_spending) - baseline(by_name, log_spending)", ctx)[:2], 0.01, atol=1e-10)
    np.testing.assert_allclose(evaluate_quantity("baseline(by_name, log_spending)", ctx), np.log(evaluate_quantity("baseline(by_name, C)", ctx)), rtol=1e-12)


TWO_LAGS = """
model: two-lags
time: quarterly
blocks:
  level:
    outputs: [p]
    parameters: {a: {fixed: 0.5}, b: {fixed: 0.2}, s: {fixed: 1.0}}
    shocks: {e: "normal(0, s)"}
    equations: ["p = a * p(-1) + b * p(-2) + e"]
data:
  P: {observes: p}
concepts:
  change: "p - p(-1)"
"""


def test_a_shared_name_reaches_back_only_as_far_as_the_model_does_and_sum_last_adds_along_a_path():
    """The model carries p one period back in its state (its equation uses p two periods back), so a shared name may use
    p(-1): the change in p. Summed over four periods, the change in p's gap to baseline is the gap less the gap four periods
    earlier, with nothing before the path. A name that needs p two periods back in the state would change the model: refused."""
    from mutatis.quantities.expressions import Context
    from mutatis.versions.pipeline import solver

    model = e.apply_edits(load_model(TWO_LAGS), [e.AddScenario("push", Scenario(9, hold=(Hold("p", "e", add=1.0, periods=1),)))])
    system = compile_model(model)
    assert compile_model(replace(model, concepts={})).variable_labels == system.variable_labels   # the shared name added nothing to the state
    ctx = Context(system, solver(system)(system.fixed_parameters()), jnp.zeros((0, 1)), jnp.zeros((0, 0)), None, {})
    gap = np.asarray(evaluate_quantity("scenario(push, p) - baseline(push, p)", ctx))
    change = np.asarray(evaluate_quantity("scenario(push, change) - baseline(push, change)", ctx))
    np.testing.assert_allclose(change, np.diff(np.concatenate([[0.0], gap])), atol=1e-12)
    over_four = np.asarray(evaluate_quantity("sum_last(scenario(push, change) - baseline(push, change), 4)", ctx))
    np.testing.assert_allclose(over_four, gap - np.concatenate([np.zeros(4), gap[:-4]]), atol=1e-12)
    with pytest.raises(CompileError, match="a lag the model's own equations do not carry"):
        compile_model(replace(model, concepts={"change_over_two": "p - p(-2)"}))
    with pytest.raises(QuantityError, match="a path"):
        evaluate_quantity("sum_last(3, 4)", ctx)


def test_shared_names_are_read_written_and_edited():
    plain = toy("two_variable")
    text = dump_model(plain) + "concepts:\n  rate: 4 * y[a]\n  policy_shock: u[a]\n"
    named = load_model(text)
    assert named.concepts == {"rate": "4 * y[a]", "policy_shock": "u[a]"} and load_model(dump_model(named)) == named
    edits = diff(plain, named)
    assert [edit.op for edit in edits] == ["add_concept", "add_concept"] and e.apply_edits(plain, edits) == named
    assert all(e.edit_from_dict(edit.to_dict()) == edit for edit in edits)
    assert e.apply_edits(named, diff(named, plain)) == plain
    changed = replace(named, concepts={**named.concepts, "rate": "y[a]"})
    assert [edit.op for edit in diff(named, changed)] == ["remove_concept", "add_concept"] and e.apply_edits(named, diff(named, changed)) == changed
    with pytest.raises(e.EditError, match="already exists"):
        e.AddConcept("rate", "y[b]").apply(named)
    with pytest.raises(e.EditError, match="no shared name"):
        e.RemoveConcept("output").apply(named)
    with pytest.raises(SpecError):
        load_model(text.replace("rate: 4 * y[a]", "'the rate': 4 * y[a]"))


@pytest.mark.parametrize("concepts, message", [
    ({"y": "y[a]"}, "already uses this name"),                                  # a variable of the model
    ({"u": "y[a]"}, "already uses this name"),                                  # a shock of the model
    ({"rate": "y[a] +"}, "concepts.rate"),                                      # not an expression
    ({"rate": "c[a] * y[a]"}, "the model's variables and numbers"),              # a parameter: a shared name is not estimated
    ({"policy_shock": "v[a]"}, "matches 0 shocks"),
    ({"policy_shock": "nowhere.u[a]"}, "matches 0 shocks"),
])
def test_what_a_shared_name_may_not_be(concepts, message):
    with pytest.raises(CompileError, match=message):
        compile_model(replace(toy("two_variable"), concepts=concepts))


def test_a_shared_name_for_a_shock_is_not_a_variable_and_the_reverse():
    model = replace(toy("two_variable"), concepts={"rate": "y[a]", "policy_shock": "u[a]"})
    ctx, _ = _context("two_variable", {"wrong_way": Scenario(4, hold=(Hold("policy_shock", "u[a]", add=1.0),)), "no_shock": Scenario(4, hold=(Hold("y[a]", "rate", add=1.0),))})
    ctx.system = compile_model(replace(model, scenarios=ctx.system.scenarios))
    with pytest.raises((ScenarioError, QuantityError), match="shared name for a shock"):
        evaluate_quantity("scenario(wrong_way, y[a])", ctx)
    with pytest.raises((ScenarioError, QuantityError), match="matches 0 shocks"):
        evaluate_quantity("scenario(no_shock, y[a])", ctx)
    np.testing.assert_allclose(evaluate_quantity("response(y[b], policy_shock, horizons=0..3)", ctx), evaluate_quantity("response(y[b], u[a], horizons=0..3)", ctx))


def test_a_stored_run_is_reported_on_with_a_scenario_and_shared_names_added_and_nothing_estimated_again(tmp_path):
    """The run stores a posterior for the plain model. Reporting on it with a scenario and shared names added gives exactly
    what a fresh run of the edited model gives (same seed, so the same draws), from the stored draws alone; an edit that
    changes what was estimated is refused."""
    from mutatis.versions import run as runs

    dataset, _, _, _ = _growth_data(n=80)
    plain = load_model(GROWTH)
    added = [e.AddConcept("log_spending", "log(C)"), e.AddConcept("surprise", "spending.e"),
             e.AddScenario("up", Scenario(6, "2012Q1", (Hold("log_spending", "surprise", add=0.01, periods=2),)))]
    report = ("100 * (scenario(up, log_spending) - baseline(up, log_spending))",)
    stored = runs.run(plain, dataset, store=tmp_path / "plain", route="by_block", method="peak")
    fresh = runs.run(plain, dataset, store=tmp_path / "edited", edits=added, route="by_block", method="peak", report=report)
    for model in (None, e.apply_edits(plain, added[:2])):   # the edits alone; or the specification as it is now, with the names in it
        summaries = runs.report_on(stored, report, added if model is None else added[2:], model)
        for statistic in ("mean", "sd", "ci68_lower", "ci68_upper"):
            np.testing.assert_allclose(summaries[report[0]][statistic], fresh.summary["quantities"][report[0]][statistic], rtol=1e-9, atol=1e-12)
    assert abs(summaries[report[0]]["mean"][0] - 1.0) < 1e-8 and summaries[report[0]]["sd"][3] > 0
    with np.load(fresh.folder / "quantities.npz") as draws:   # the median is stored beside the mean: the summary to read when a few draws are extreme
        np.testing.assert_allclose(summaries[report[0]]["median"], np.median(draws["q0"], axis=0), rtol=1e-9)
    with pytest.raises(ValueError, match="more than scenarios and shared names"):
        runs.report_on(stored, report, added + [e.SetPrior("spending.a", "normal(0, 5)")])
    # A run that itself added a scenario can be asked about another of the same name: its own scenario is not carried over.
    longer = [e.AddScenario("up", Scenario(6, "2012Q1", (Hold("log_spending", "surprise", add=0.01, periods=4),)))]
    again = runs.report_on(fresh, report, longer, e.apply_edits(plain, added[:2]))
    np.testing.assert_allclose(again[report[0]]["mean"][:4], 1.0, atol=1e-8)


def test_a_report_computes_each_scenario_once_however_many_quantities_read_it(tmp_path, monkeypatch):
    """Two quantities read the same scenario. Its paths are computed once for the report (one context for each draw, which
    every quantity shares), and each quantity equals what a report of it alone gives."""
    from mutatis.quantities import scenario as scenarios
    from mutatis.versions import run as runs

    dataset, _, _, _ = _growth_data(n=80)
    added = [e.AddConcept("log_spending", "log(C)"), e.AddConcept("surprise", "spending.e"),
             e.AddScenario("up", Scenario(6, "2012Q1", (Hold("log_spending", "surprise", add=0.01, periods=2),)))]
    report = ("100 * (scenario(up, log_spending) - baseline(up, log_spending))", "scenario(up, log_spending)")
    stored = runs.run(load_model(GROWTH), dataset, store=tmp_path, route="by_block", method="peak")
    alone = [runs.report_on(stored, (quantity,), added)[quantity] for quantity in report]
    calls, compute = [], scenarios.scenario_paths
    monkeypatch.setattr(scenarios, "scenario_paths", lambda *args, **kwargs: calls.append(1) or compute(*args, **kwargs))
    together = runs.report_on(stored, report, added)
    assert len(calls) == 1
    for quantity, one in zip(report, alone):
        for statistic in ("mean", "median", "sd"):
            np.testing.assert_allclose(together[quantity][statistic], one[statistic], rtol=1e-12, atol=1e-14)
