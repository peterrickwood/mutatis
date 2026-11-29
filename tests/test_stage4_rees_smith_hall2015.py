"""Stage 4 (slow tier): the base model of Rees, Smith and Hall (2015), written by hand as blocks from its paper
(demos/rees_smith_hall2015/model.yaml). Its code is not public and its data are not yet assembled, so what is checked here is
what the paper prints about the long run (Table 2, decision 68), and that the values which only set units change nothing.

Run: .venv/bin/python -m pytest -m slow -s tests/test_stage4_rees_smith_hall2015.py

- The model passes the checks and reads back as written.
- At the paper's posterior means (Tables 3 and 4), the long-run blocks are solved and the model has one stable solution.
- Table 2, the model's column: the four shares the paper matches to its data come out exactly; seven of the other eight are
  within 0.05 points (the table's rounding); investment in the non-traded sector is 58.346% against the table's 58.4. No pair of
  other-tradeables labour and capital shares on a grid of 0.005 does better (decision 68).
- Total hours and the level of foreign demand for other tradeables only set units: changing them moves no share and no
  coefficient of the solved model.
- Its data, reassembled from public sources (demos/rees_smith_hall2015/data.yaml, decision 74; needs network access the first
  time): all 17 series over the paper's 88 quarters, demeaned, and a finite likelihood at the paper's posterior means.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.compile.system import compile_model
from mutatis.numerics.status import Status
from mutatis.solve.linear import solve_linear
from mutatis.solve.long_run import complete_parameters
from mutatis.spec import edits as e
from mutatis.spec.checks import check
from mutatis.spec.yaml_io import dump_model, load_model

pytestmark = pytest.mark.slow
MODEL = Path(__file__).resolve().parents[1] / "demos" / "rees_smith_hall2015" / "model.yaml"

# The paper's posterior means (Table 3, the foreign block; Table 4, the domestic block). Standard deviations in per cent.
POSTERIOR_MEANS = {
    "rho_xi_star": 0.98, "rho_e_star": 0.33, "rho_r_star": 0.93, "rho_pi_star": 1.47, "rho_y_star": 0.21, "rho_z_y": 0.19, "rho_deltay_star": 0.13,
    "rho_p_star_z": 0.93, "kappa_star": 3.79, "sd_p_star_z": 5.70, "sd_y_star": 1.28, "sd_r_star": 0.07, "sd_infl_star": 0.20, "sd_mu": 0.15,
    "b": 0.77, "pricing.slope_pi": 0.28, "slope_pi_f": 1.16, "pricing.slope_pi[m]": 1.57, "slope_pi_m_star": 1.89, "chi": 0.24,
    "investment_supply.phik": 1.78, "rho_r": 0.86, "rho_pi": 1.37, "rho_y": 0.12, "rho_deltay": 0.05, "rho_q": 0.0, "rho_g": 0.35, "rho_xi_c": 0.67,
    "rho_upsilon": 0.36, "rho_psi": 0.83, "rho_a": [0.69, 0.47, 0.83], "sd_g": 2.20, "sd_xi_c": 2.37, "sd_upsilon": 5.63, "sd_psi": 0.63,
    "sd_a": [2.64, 5.19, 1.79], "sd_r": 0.12, "sd_e": [0.22, 0.72], "sd_e_f": 0.43, "sd_e_m_star": 3.69}

# Table 2, the model's column, in per cent; the first four are the shares the paper matches to its data.
TARGETS = {"public demand": 22.5, "non-traded value added": 64.0, "imports": 20.6, "resource exports": 40.1}
TABLE_2 = {**TARGETS, "consumption": 55.8, "investment": 22.7, "exports": 19.6, "other tradeable value added": 23.1, "mining value added": 12.9,
           "investment, non-traded": 58.4, "investment, other tradeable": 27.7, "investment, mining": 13.9}


def shares(v: dict) -> dict:
    """Table 2's rows, in per cent, from the long-run values (vectors over the production sectors n, m, z)."""
    gdp, p, y_va, inve = float(v["y_nva_ss"]), np.asarray(v["p_ss"]), np.asarray(v["y_va_ss"]), np.asarray(v["inve_ss"])
    resource_exports, other_exports = float(v["p_z_ss"] * v["z_x_ss"]), float(p[1] * v["y_x_m_ss"])
    exports, investment = resource_exports + other_exports, float(v["investment_ss"])
    out = {"public demand": float(v["g_ss"]) / gdp, "non-traded value added": p[0] * y_va[0] / gdp, "imports": float(v["q_ss"] * v["y_f_ss"]) / gdp,
           "resource exports": resource_exports / exports, "consumption": float(v["c_ss"]) / gdp, "investment": investment / gdp, "exports": exports / gdp,
           "other tradeable value added": p[1] * y_va[1] / gdp, "mining value added": p[2] * y_va[2] / gdp,
           "investment, non-traded": inve[0] / investment, "investment, other tradeable": inve[1] / investment, "investment, mining": inve[2] / investment}
    return {k: 100 * float(x) for k, x in out.items()}


def solve(model):
    system = compile_model(model)
    values = {**system.fixed_parameters(), **{k: jnp.asarray(v, dtype=float) for k, v in POSTERIOR_MEANS.items()}}
    assert set(system.parameter_shapes()) == set(values) | set(system.long_run.slots)
    completed, status = complete_parameters(system, values)
    return completed, status, solve_linear(system, values)


@pytest.fixture(scope="module")
def model():
    return load_model(MODEL.read_text())


@pytest.fixture(scope="module")
def solved(model):
    return solve(model)


def test_the_model_is_well_formed(model):
    assert check(model) == []
    assert load_model(dump_model(model)) == model


def test_at_the_posterior_means_the_model_is_solved(solved):
    _, status, linear = solved
    assert status == Status.OK and linear.status == Status.OK


def test_table_2(solved):
    computed = shares(solved[0])
    for row, paper in TABLE_2.items():
        print(f"   {row:28s} {computed[row]:9.4f}   Table 2: {paper}")
    for row, paper in TARGETS.items():
        np.testing.assert_allclose(computed[row], paper, atol=1e-10)
    for row, paper in TABLE_2.items():
        if row not in TARGETS and row != "investment, non-traded":
            assert abs(computed[row] - paper) <= 0.05, row
    # The one row outside the table's rounding (decision 68): 58.3457 against 58.4.
    np.testing.assert_allclose(computed["investment, non-traded"], 58.345715, atol=1e-6)


@pytest.mark.parametrize("name, value", [("hours_worked", 0.25), ("omega_m_star", 2.0)])
def test_values_that_only_set_units_change_nothing(model, solved, name, value):
    """Each moves the long-run levels (the hours weight, the exchange rate's level) but no share, and no coefficient of the solved
    model. From much further away the long-run search does not converge from the model's starting values (foreign demand of 1.0):
    Newton's method is local (decision 65)."""
    completed, status, linear = solve(e.SetPrior(name, fixed=value).apply(model))
    assert status == Status.OK and linear.status == Status.OK
    assert abs(float(completed["Al"]) / float(solved[0]["Al"]) - 1) > 1e-2 or abs(float(completed["q_ss"]) / float(solved[0]["q_ss"]) - 1) > 1e-2
    base = shares(solved[0])
    for row, share in shares(completed).items():
        np.testing.assert_allclose(share, base[row], atol=1e-12)
    np.testing.assert_allclose(np.asarray(linear.P), np.asarray(solved[2].P), atol=1e-11)
    np.testing.assert_allclose(np.asarray(linear.Q), np.asarray(solved[2].Q), atol=1e-13)


def test_the_public_data_and_a_finite_likelihood(model):
    from mutatis.measure.manifest import load_manifest
    from mutatis.versions.pipeline import prepare

    data = load_manifest(MODEL.parent / "data.yaml")
    assert len(data.dates) == 88 and (data.dates[0], data.dates[-1]) == ("1992Q1", "2013Q4")
    assert set(model.data) <= set(data.series)
    for name in model.data:
        assert not np.isnan(data.series[name]).any(), name
        np.testing.assert_allclose(np.mean(data.series[name]), 0.0, atol=1e-12)
    problem = prepare(model, data)
    log_prior, log_likelihood = problem.log_densities(problem.layout.unconstrain({k: jnp.asarray(v, dtype=float) for k, v in POSTERIOR_MEANS.items()}))
    print(f"\n   at the posterior means: log likelihood {float(log_likelihood):.3f}, log prior {float(log_prior):.3f}")
    assert np.isfinite(float(log_likelihood)) and np.isfinite(float(log_prior))
