"""Long-run blocks (decisions 65 and 69): parameters computed so that the model's resting point meets targets, solved every time
the model is solved. Closed forms on the growth toy with long-run targets; derivatives through the solution; holding a parameter
at its calibrated value and releasing it with an edit; failure as a status; a long-run template over a set that grows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.compile.expand import CompileError
from mutatis.compile.system import compile_model
from mutatis.numerics.status import Status
from mutatis.solve.long_run import complete_parameters
from mutatis.solve.linear import solve_linear
from mutatis.spec import edits as e
from mutatis.spec.checks import check
from mutatis.spec.diff import diff
from mutatis.spec.edits import EditError, apply_edits
from mutatis.spec.model import Block, Parameter, Shock
from mutatis.spec.yaml_io import dump_model, load_model
from tests.spec.fixtures import toy

R, S = 0.01, 0.2   # the toy's targets: interest rate and investment share


def closed_form(alpha):
    delta = S * R / (alpha - S)
    return {"beta": 1 / (1 + R), "delta": delta, "capital": ((R + delta) / alpha) ** (1 / (alpha - 1))}


def values(system, **given):
    return {**system.fixed_parameters(), **{k: jnp.asarray(v) for k, v in given.items()}}


def test_computed_parameters_match_the_closed_form():
    system = compile_model(toy("rbc_targets"))
    for alpha in (0.3, 0.33, 0.4):
        params, status = complete_parameters(system, values(system, alpha=alpha))
        assert status == Status.OK
        for name, value in closed_form(alpha).items():
            np.testing.assert_allclose(params[name], value, rtol=1e-12)


def test_the_model_rests_where_the_targets_say():
    """Solved to first order around its steady state, the model's resting point has the targeted investment share."""
    model = toy("rbc_targets")
    system = compile_model(model)
    solved = solve_linear(system, values(system, alpha=0.33, **{"technology.rho": 0.9, "technology.sigma": 0.01}))
    assert solved.status == Status.OK
    rest = dict(zip(system.variable_labels, np.asarray(solved.kappa @ np.linalg.inv(np.eye(system.n_variables) - solved.P).T)))
    np.testing.assert_allclose(rest["i"] / rest["y"], S, rtol=1e-10)
    np.testing.assert_allclose(rest["k"], closed_form(0.33)["capital"], rtol=1e-10)


def test_derivatives_pass_through_the_long_run_blocks():
    system = compile_model(toy("rbc_targets"))
    computed = jax.grad(lambda a: complete_parameters(system, values(system, alpha=a))[0]["delta"])(jnp.asarray(0.33))
    np.testing.assert_allclose(computed, -S * R / (0.33 - S) ** 2, rtol=1e-9)
    target = jax.grad(lambda s: complete_parameters(system, {**values(system, alpha=0.33), "investment_share": s})[0]["delta"])(jnp.asarray(S))
    np.testing.assert_allclose(target, R * 0.33 / (0.33 - S) ** 2, rtol=1e-9)


def test_holding_a_parameter_at_its_calibrated_value_and_releasing_it():
    """A long-run block's own parameter shadows the model's: the long run is solved at the held value, whatever the estimated
    one, which is how a model computed once at calibrated values is reproduced (decision 67: a device for reproductions, not for
    a mutatis version). Releasing it is one edit."""
    held = e.AddParameter("targets.alpha", Parameter(fixed=0.33)).apply(toy("rbc_targets"))
    system = compile_model(held)
    params, _ = complete_parameters(system, values(system, alpha=0.4))
    np.testing.assert_allclose(params["delta"], closed_form(0.33)["delta"], rtol=1e-12)
    assert jax.grad(lambda a: complete_parameters(system, values(system, alpha=a))[0]["delta"])(jnp.asarray(0.4)) == 0.0
    released = apply_edits(held, diff(held, toy("rbc_targets")))
    assert diff(held, released) == [e.RemoveParameter("targets.alpha")]
    system = compile_model(released)
    np.testing.assert_allclose(complete_parameters(system, values(system, alpha=0.4))[0]["delta"], closed_form(0.4)["delta"], rtol=1e-12)


def test_targets_that_cannot_be_met_give_a_status_not_an_error():
    """An investment share above the capital share needs negative depreciation and a negative return on capital: no solution.
    The solved model is unusable, so the likelihood is minus infinity and a sampler rejects the draw."""
    system = compile_model(toy("rbc_targets"))
    solved = solve_linear(system, {**values(system, alpha=0.15, **{"technology.rho": 0.9, "technology.sigma": 0.01}), "investment_share": 0.3})
    assert solved.status != Status.OK
    assert np.all(np.isfinite(np.asarray(solved.P)))


SECTORS = """
model: depreciation_by_sector
time: quarterly
sets:
  sectors: [n, m]
blocks:
  "depreciation[j in sectors]":
    long_run: true
    outputs: ["rate[j]"]
    parameters:
      life: {fixed: 40, separate: {m: {fixed: 20}}}
    steady_state: {rate: "0.05"}
    equations: ["rate[j] * life = 1"]
  replacement:
    long_run: true
    inputs: ["rate[sectors]"]
    outputs: [total_rate]
    steady_state: {total_rate: "0.1"}
    equations: ["total_rate = sum(j in sectors: rate[j])"]
  "capital[j in sectors]":
    inputs: ["invest[j]"]
    outputs: ["k[j]"]
    equations: ["k[j] = (1 - rate[j]) * k[j](-1) + invest[j]"]
  "investment[j in sectors]":
    outputs: ["invest[j]"]
    parameters:
      sigma: {fixed: 1}
    shocks:
      "u[sectors]": "normal(0, sigma * total_rate)"
    equations: ["invest[j] = u[j]"]
data:
  k_n: {observes: "k[n]", error: "normal(0, 1)"}
"""


def test_a_long_run_template_grows_with_its_set():
    model = load_model(SECTORS)
    assert check(model) == [] and load_model(dump_model(model)) == model
    system = compile_model(model)
    params, _ = complete_parameters(system, system.fixed_parameters())
    np.testing.assert_allclose(params["rate"], [1 / 40, 1 / 20], rtol=1e-13)
    np.testing.assert_allclose(params["total_rate"], 0.075, rtol=1e-13)
    grown = e.ExtendSet("sectors", ("h",)).apply(model)
    system = compile_model(grown)
    params, _ = complete_parameters(system, system.fixed_parameters())
    np.testing.assert_allclose(params["rate"], [1 / 40, 1 / 20, 1 / 40], rtol=1e-13)
    np.testing.assert_allclose(params["total_rate"], 0.1, rtol=1e-13)
    assert solve_linear(system, system.fixed_parameters()).status == Status.OK


def test_checks_on_long_run_blocks():
    model = load_model(SECTORS)
    def findings(changed):
        return [str(f) for f in check(changed)]
    shifted = e.ReplaceEquation("replacement", 0, "total_rate = sum(j in sectors: rate[j](-1))").apply(model)
    assert any("has no time shifts" in f for f in findings(shifted))
    assert any("not an output of any long-run block" in f for f in findings(e.RemoveBlock("depreciation").apply(model)))
    clash = e.AddParameter("total_rate", Parameter(fixed=1.0)).apply(model)
    assert any("also a model-level parameter" in f for f in findings(clash))
    with pytest.raises(EditError, match="must stay a long-run block"):
        e.ReplaceBlock("replacement", Block(inputs=("rate[sectors]",), outputs=("total_rate",), equations=("total_rate = 1",))).apply(model)
    with pytest.raises(ValueError, match="no shocks"):
        Block(outputs=("x",), shocks={"u": Shock("normal(0, 1)")}, equations=("x = 1",), long_run=True)
    short = e.ReplaceBlock("replacement", Block(inputs=("rate[sectors]",), outputs=("total_rate",), long_run=True)).apply(model)
    with pytest.raises(CompileError, match="one equation per output"):
        compile_model(short)
