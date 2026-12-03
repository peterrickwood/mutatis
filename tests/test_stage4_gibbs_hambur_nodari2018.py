"""Stage 4, first part (slow tier): the housing model of Gibbs, Hambur and Nodari (2018), imported from the authors' own Dynare
code (demos/gibbs_hambur_nodari2018/dynare.yaml), against Dynare. Needs network access the first time (the 145 MB archive is
downloaded per the demonstration's files) and Dynare's preprocessor (skipped if it is not installed).

Run: .venv/bin/python -m pytest -m slow -s tests/test_stage4_gibbs_hambur_nodari2018.py

- Every fixed parameter value worked out from the file equals the one the authors' run stored.
- At the authors' stored posterior mode, the log-likelihood and the log prior density equal Dynare's (reference/likelihood.csv).
- The reproduction (decision 67): the same model written by hand as blocks (demos/gibbs_hambur_nodari2018/model.yaml), with its
  long-run blocks replaced by the authors' stored steady-state values, gives the same log-likelihood and log prior density at the
  mode.
- The reproduction's posterior density is Dynare's: at several hundred of the draws in the authors' stored Metropolis chains
  (read from the archive), our log prior plus log likelihood equals the log posterior Dynare stored beside the draw.
- The reproduction estimated with the default sampler, its means and standard deviations printed beside the authors' chains'
  (reference/posterior.csv), with no pass mark: the two differ in the tails of three parameters, which our chains reach and
  the authors' do not (decision 85). This one test takes hours.
- The mutatis version (the model file as it stands: its long run solved at every draw, exactly, with the housing-utility weight
  solved for): its log-likelihood at the mode equals the imported model's with the same steady-state values put in its place, so
  two independent transcriptions of the dynamics agree away from the authors' numbers too.
- The step from the base model (demos/rees_smith_hall2015/model.yaml) is two lists of edits (decision 71): the housing paper's
  revisions (edits/revisions.yaml), giving the three-sector model it compared itself with, then housing (edits/housing.yaml).
  Applied to the base model they give the housing model file exactly; the three-sector model in between passes the checks and,
  at the authors' posterior mode (housing's own parameters left out), its long run is solved and it has one stable solution.
"""

import csv
import os
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from mutatis.measure.manifest import fetch, load_manifest
from mutatis.compile.system import compile_model
from mutatis.numerics.status import Status
from mutatis.solve.linear import solve_linear
from mutatis.solve.long_run import complete_parameters
from mutatis.spec import edits as e
from mutatis.spec.checks import check
from mutatis.spec.diff import diff
from mutatis.spec.model import Parameter
from mutatis.spec.yaml_io import load_model
from mutatis.versions.pipeline import prepare
from tests.helpers import compare_posteriors

pytestmark = pytest.mark.slow
DEMO = Path(__file__).resolve().parents[1] / "demos" / "gibbs_hambur_nodari2018"
BASE = DEMO.parent / "rees_smith_hall2015" / "model.yaml"


@pytest.fixture(scope="module")
def imported():
    if not (os.environ.get("MUTATIS_DYNARE_PREPROCESSOR") or shutil.which("dynare-preprocessor")):
        pytest.skip("Dynare's preprocessor is not installed")
    from mutatis.io.dynare import import_dynare_source, stored_parameter_values

    description = yaml.safe_load((DEMO / "dynare.yaml").read_text())
    archive = fetch(description["source"]["url"], description["source"]["sha256"])
    with zipfile.ZipFile(archive) as files:
        stored = stored_parameter_values(files.read(description["values"]))
        mode_file = files.read("Domestic Sector/multisector_mode.mat")
    return import_dynare_source(DEMO / "dynare.yaml"), stored, mode_file


def test_fixed_values_equal_the_stored_ones(imported):
    """Worked out from the file in its order (with the 31 values its MATLAB steady state computes taken from the stored results),
    every fixed parameter equals the value in the authors' stored M_.params."""
    model, stored, _ = imported
    fixed = {k: p.fixed for k, p in model.parameters.items() if p.prior is None}
    assert len(model.parameters) == 189 + 21 and len(fixed) == 210 - 58    # the 21 estimated shock sizes are parameters here
    for name, value in fixed.items():
        assert abs(value - stored[name]) <= 1e-12 * max(1.0, abs(stored[name])), (name, value, stored[name])


def test_likelihood_and_prior_at_the_mode_equal_dynares(imported):
    from io import BytesIO

    from scipy.io import loadmat

    model, _, mode_file = imported
    problem = prepare(model, load_manifest(DEMO / "data.yaml"))
    assert problem.system.n_variables == 150 and len(problem.data.dates) == 99
    mode = loadmat(BytesIO(mode_file), squeeze_me=True)
    values = {}
    for name, x in zip((str(n).strip() for n in mode["parameter_names"]), mode["xparam1"]):
        values[f"stderr_{name}" if f"stderr_{name}" in model.parameters else name] = jnp.asarray(float(x))
    assert len(values) == 58 and set(values) == {u.name for u in problem.parameter_unknowns}
    with open(DEMO / "reference" / "likelihood.csv") as handle:
        reference = {row["quantity"]: float(row["value"]) for row in csv.DictReader(handle)}
    params = {**problem.layout.fixed, **values}
    prior = sum(float(jnp.sum(u.prior.build(params).log_prob(values[u.name]))) for u in problem.parameter_unknowns)
    likelihood = float(problem.log_likelihood(problem.layout.unconstrain(values)))
    print(f"\n   log likelihood {likelihood:.10f} against Dynare's {reference['log_likelihood']:.10f}; log prior {prior:.10f} against {reference['log_prior_density']:.10f}")
    np.testing.assert_allclose(likelihood, reference["log_likelihood"], rtol=1e-12)
    np.testing.assert_allclose(prior, reference["log_prior_density"], rtol=1e-12)


# --- The hand-written model ----------------------------------------------------------------------------------------------------

PRODUCTION, PRICED = "nmzh", "nmh"
# The hand-written model's computed long-run values, in the authors' names: vectors over the sectors, then single values.
STEADY_VECTORS = {"xi_l": ("xi_l_{}", PRODUCTION), "h_ss": ("h_{}_ss", PRODUCTION), "y_va_ss": ("y_va_{}_ss", PRODUCTION), "y_ss": ("y_{}_ss", PRODUCTION),
                  "z_ss": ("z_{}_ss", PRODUCTION), "p_ss": ("p_{}_ss", PRODUCTION), "inve_ss": ("inve_{}_ss", PRODUCTION), "omega": ("omega_{}", PRICED)}
STEADY_SCALARS = {"labour_ss": "h_ss", "total_hours_ss": "total_hours_ss", "gdp_ss": "y_va_ss", "z_x_ss": "z_x_ss", "dfd_ss": "dfd_ss", "y_nva_ss": "y_nva_ss",
                  "p_f_ss": "p_f_ss", "y_d_m_ss": "y_d_m_ss", "y_x_m_ss": "y_x_m_ss", "investment_ss": "inve_ss", "c_ss": "c_ss", "g_ss": "g_ss",
                  "q_ss": "q_ss", "y_f_ss": "y_f_ss", "k_h_ss": "k_h_ss", "lambda_ss": "lambda_ss", "p_z_ss": "p_z_ss", "omega_f": "omega_f",
                  "beta": "beta", "Ah": "Ah"}


def _in_authors_names(values: dict) -> dict:
    out = {source: float(values[name]) for name, source in STEADY_SCALARS.items()}
    for name, (pattern, elements) in STEADY_VECTORS.items():
        out.update({pattern.format(j): float(v) for j, v in zip(elements, np.ravel(np.asarray(values[name])))})
    return out


def _in_our_names(m: dict) -> dict:
    """The 58 estimated parameters, given by Dynare's names, under the hand-written model's names."""
    vector = lambda pattern, elements: [m[pattern.format(j)] for j in elements]   # noqa: E731
    values = {"rho_a": vector("rho_a_{}", PRODUCTION), "sd_a": vector("eps_a_{}", PRODUCTION), "slope_pi_w": vector("slope_pi_w_{}", PRODUCTION),
              "chi_w": vector("chi_w_{}", PRODUCTION), "sd_ws": vector("eps_ws_{}", PRODUCTION), "chi": vector("chi_{}", PRICED), "sd_e": vector("eps_e_{}", PRICED),
              "investment_supply.phik[h]": m["phik_h"], "investment_demand[h].bH": m["bH"], "pricing.slope_pi": m["slope_pi_n"],
              "pricing.slope_pi[m]": m["slope_pi_m"], "pricing.slope_pi[h]": m["slope_pi_h"], "housing_shocks.rho_upsilon_h": m["rho_upsilon_h"],
              "housing_shocks.sd_upsilon_h": m["eps_upsilon_h"], "housing_shocks.rho_xi_house": m["rho_xi_house"], "housing_shocks.sd_xi_house": m["eps_xi_house"]}
    same = {"b": "b", "rho_g": "rho_g", "sd_g": "eps_g", "rho_xi_c": "rho_xi_c", "sd_xi_c": "eps_xi_c", "rho_xi_h": "rho_xi_h", "sd_xi_h": "eps_xi_h",
            "rho_upsilon": "rho_upsilon", "sd_upsilon": "eps_upsilon", "rho_psi": "rho_psi", "sd_psi": "eps_psi", "slope_pi_f": "slope_pi_f", "chi_f": "chi_f",
            "sd_e_f": "eps_e_f", "slope_pi_m_star": "slope_pi_m_star", "chi_m_star": "chi_m_star", "sd_e_m_star": "eps_e_m_star", "phitilde": "phitilde",
            "rho_r": "rho_r", "rho_pi": "rho_pi", "rho_deltay": "rho_deltay", "rho_q": "rho_q", "sd_r": "eps_r"}
    values.update({ours: m[theirs] for ours, theirs in same.items()})
    return {k: jnp.asarray(v, dtype=float) for k, v in values.items()}


def _mode_in_our_names(mode_file) -> dict:
    from io import BytesIO

    from scipy.io import loadmat

    mode = loadmat(BytesIO(mode_file), squeeze_me=True)
    return _in_our_names(dict(zip((str(n).strip() for n in mode["parameter_names"]), (float(x) for x in mode["xparam1"]))))


def _authors_long_run(stored: dict) -> dict:
    """The authors' stored long-run values (their names) in the hand-written model's names."""
    values = {name: [stored[pattern.format(j)] for j in elements] for name, (pattern, elements) in STEADY_VECTORS.items()}
    values.update({name: stored[source] for name, source in STEADY_SCALARS.items()})
    return values


def _with_steady_state(model, values: dict):
    """The model with its long-run blocks replaced by fixed long-run values (given in the hand-written model's names)."""
    edits = [e.RemoveBlock(name) for name, block in model.blocks.items() if block.long_run]
    edits += [e.AddParameter(name, Parameter(fixed=np.asarray(values[name]).tolist(), shape=("production",) if STEADY_VECTORS.get(name, ("", ""))[1] == PRODUCTION
                                             else ("priced",) if name in STEADY_VECTORS else ())) for name in (*STEADY_VECTORS, *STEADY_SCALARS)]
    return e.apply_edits(model, edits)


@pytest.fixture(scope="module")
def hand_written(imported):
    _, stored, mode_file = imported
    model = load_model((DEMO / "model.yaml").read_text())
    return model, _authors_long_run(stored), _mode_in_our_names(mode_file)


def _densities(model, values):
    problem = prepare(model, load_manifest(DEMO / "data.yaml"))
    assert {u.name for u in problem.parameter_unknowns} == set(values)
    params = {**problem.layout.fixed, **values}
    prior = sum(float(jnp.sum(u.prior.build(params).log_prob(values[u.name]))) for u in problem.parameter_unknowns)
    return problem, float(problem.log_likelihood(problem.layout.unconstrain(values))), prior


def test_hand_written_model_with_the_authors_steady_state_equals_dynare(hand_written):
    model, authors, mode = hand_written
    _, likelihood, prior = _densities(_with_steady_state(model, authors), mode)
    with open(DEMO / "reference" / "likelihood.csv") as handle:
        reference = {row["quantity"]: float(row["value"]) for row in csv.DictReader(handle)}
    print(f"\n   hand-written: log likelihood {likelihood:.10f} against Dynare's {reference['log_likelihood']:.10f}; log prior {prior:.10f} against {reference['log_prior_density']:.10f}")
    np.testing.assert_allclose(likelihood, reference["log_likelihood"], rtol=1e-12)
    np.testing.assert_allclose(prior, reference["log_prior_density"], rtol=1e-12)


def _reproduction():
    """The hand-written model with the authors' stored long-run values, and the archive it reads them from. Needs no Dynare."""
    from mutatis.io.dynare import stored_parameter_values

    description = yaml.safe_load((DEMO / "dynare.yaml").read_text())
    archive = fetch(description["source"]["url"], description["source"]["sha256"])
    with zipfile.ZipFile(archive) as files:
        stored = stored_parameter_values(files.read(description["values"]))
    return _with_steady_state(load_model((DEMO / "model.yaml").read_text()), _authors_long_run(stored)), archive


def test_the_reproductions_posterior_density_equals_dynares_at_the_authors_draws():
    """Dynare stored, beside every draw of the authors' two Metropolis chains, the log posterior density it computed there. Ours
    (log prior plus log likelihood, in the parameters' own units) is the same number at every 200th draw and at the 40 draws
    furthest out in each of the three parameters where our chains and theirs differ (decision 85): the same posterior, as a
    function, over everything their chains visited."""
    import re
    from io import BytesIO

    import jax
    from scipy.io import loadmat

    model, archive = _reproduction()
    with zipfile.ZipFile(archive) as files:
        names = [str(n).strip() for n in loadmat(BytesIO(files.read("Domestic Sector/multisector_mode.mat")), squeeze_me=True)["parameter_names"]]
        parts = sorted((int(m[2]), int(m[1]), m[0]) for m in (re.fullmatch(r"Domestic Sector/multisector/metropolis/multisector_mh(\d+)_blck(\d+)\.mat", n) for n in files.namelist()) if m)
        loaded = [loadmat(BytesIO(files.read(name))) for _, _, name in parts]
    draws, theirs = np.concatenate([part["x2"] for part in loaded]), np.concatenate([part["logpo2"].ravel() for part in loaded])
    assert draws.shape == (100000, 58) and len({chain for chain, _, _ in parts}) == 2
    column = names.index
    chosen = np.unique(np.concatenate([np.arange(0, len(draws), 200), np.argsort(draws[:, column("rho_a_m")])[:40],
                                       np.argsort(-draws[:, column("eps_a_m")])[:40], np.argsort(-draws[:, column("eps_xi_house")])[:40]]))

    problem = prepare(model, load_manifest(DEMO / "data.yaml"))
    columns = {name: np.asarray(v).astype(int) for name, v in _in_our_names({name: i for i, name in enumerate(names)}).items()}
    assert set(columns) == {u.name for u in problem.parameter_unknowns}

    def log_posterior(draw):
        values = {u.name: draw[columns[u.name]].reshape(u.shape) for u in problem.parameter_unknowns}
        params = {**problem.layout.fixed, **values}
        prior = sum(jnp.sum(u.prior.build(params).log_prob(values[u.name])) for u in problem.parameter_unknowns)
        return prior + problem.log_likelihood(problem.layout.unconstrain(values))

    ours = np.asarray(jax.jit(lambda rows: jax.lax.map(log_posterior, rows))(jnp.asarray(draws[chosen])))
    difference = ours - theirs[chosen]
    print(f"\n   {len(chosen)} of the authors' draws; Dynare's log posterior from {theirs[chosen].min():.2f} to {theirs[chosen].max():.2f}; "
          f"ours minus Dynare's: largest {np.abs(difference).max():.2e}; rho_a_m from {draws[chosen, column('rho_a_m')].min():.3f}, "
          f"eps_xi_house to {draws[chosen, column('eps_xi_house')].max():.3f}")
    np.testing.assert_allclose(ours, theirs[chosen], rtol=1e-12)


def test_the_reproduction_estimated_beside_the_authors_chains(tmp_path):
    """The reproduction estimated through the generic run, with the default sampler (peak search from prior draws, chains run
    until the convergence tests pass). Asserted: that it converges. Printed, with no pass mark: every parameter's mean and
    standard deviation beside those of the authors' two stored Metropolis chains (reference/posterior.csv; second half of
    each), and which are 5 or more standard errors of the difference apart. Agreement is not asserted because the authors'
    chains do not reach the tails of three parameters (decision 85); that the posterior is the same function is the test
    above. Needs the archive, not Dynare. Takes hours."""
    from mutatis.versions import run as runs

    model, _ = _reproduction()
    result = runs.run(model, load_manifest(DEMO / "data.yaml"), store=tmp_path, method="mcmc", max_seconds=8 * 3600.0)
    summary = result.summary
    print(f"\n   {summary['status']}; {summary['draws']} draws, smallest effective sample size {summary['min_ess']:.0f}; {summary['peak_search']}")
    assert summary["converged"], summary["status"]
    ours = {label: (p["mean"], p["sd"]) for label, p in summary["parameters"].items() if "mean" in p}
    outside = compare_posteriors(ours, summary["min_ess"], DEMO / "reference" / "posterior.csv")
    print("   5 or more standard errors apart: " + ("; ".join(outside) or "none"))


def test_the_mutatis_version_agrees_with_the_imported_model_given_the_same_long_run(imported, hand_written):
    """The model file is the mutatis version (decision 67): its long run is solved again at every draw, at the estimated habit,
    with the housing-utility weight solved for. At the mode, the imported model given the same long-run values has the same
    log-likelihood: two independent transcriptions of the dynamics agree away from the authors' numbers too."""
    model, _, mode = hand_written
    problem, likelihood, _ = _densities(model, mode)
    computed, status = complete_parameters(problem.system, {**problem.layout.fixed, **mode})
    assert int(status) == 0
    their_model, _, _ = imported
    their_model = e.apply_edits(their_model, [e.SetPrior(name, fixed=value) for name, value in _in_authors_names(computed).items()])
    their_problem = prepare(their_model, load_manifest(DEMO / "data.yaml"))
    their_values = {f"stderr_{k}" if f"stderr_{k}" in their_model.parameters else k: v for k, v in _authors_mode(imported).items()}
    theirs = float(their_problem.log_likelihood(their_problem.layout.unconstrain(their_values)))
    print(f"\n   mutatis version (Ah = {float(computed['Ah']):.6f}): hand-written {likelihood:.10f}, imported {theirs:.10f}")
    np.testing.assert_allclose(likelihood, theirs, rtol=1e-12)
    # Holding habit at its calibrated 0.8 in the long run, as the authors computed it (a device of the reproduction, decision 67):
    # the housing-utility weight that makes the authors' system exactly solvable is then 0.1077 (docs/design/stage4-gate.md,
    # Section 6.3) and the long run moves, but the likelihood does not: with every target met exactly, habit moves only the scale
    # of marginal utility in the long run, which the housing-utility weight and the labour weights absorb (the dynamics use only
    # combinations such as Ah / (k_h_ss lambda_ss)). So the authors' holding habit at 0.8 matters only because their steady state
    # misses its targets.
    held = e.AddParameter("aggregates_ss.b", Parameter(fixed=0.8)).apply(model)
    problem_held, again, _ = _densities(held, mode)
    at_calibrated, _ = complete_parameters(problem_held.system, {**problem_held.layout.fixed, **mode})
    np.testing.assert_allclose(at_calibrated["Ah"], 0.10770032090958538, rtol=1e-9)
    print(f"   habit held at 0.8 instead of the mode's {float(mode['b']):.4f}: log likelihood {again:.10f}; lambda_ss {float(computed['lambda_ss']):.6f} -> "
          f"{float(at_calibrated['lambda_ss']):.6f}, Ah {float(computed['Ah']):.6f} -> {float(at_calibrated['Ah']):.6f}")
    assert abs(float(at_calibrated["lambda_ss"]) / float(computed["lambda_ss"]) - 1) > 1e-3   # the long run did move
    np.testing.assert_allclose(again, likelihood, rtol=1e-12)


def _authors_mode(imported) -> dict:
    from io import BytesIO

    from scipy.io import loadmat

    mode = loadmat(BytesIO(imported[2]), squeeze_me=True)
    return {str(n).strip(): jnp.asarray(float(x)) for n, x in zip(mode["parameter_names"], mode["xparam1"])}


# --- From the base model, by edits (decision 71) ----------------------------------------------------------------------------------

def _three_sector():
    return e.apply_edits(load_model(BASE.read_text()), e.load_edit_file(DEMO / "edits" / "revisions.yaml"))


def test_the_base_model_and_two_edit_lists_give_the_housing_model():
    """No data or Dynare needed. The model's name is the base model's: edits change a model, not what it is called."""
    three_sector = _three_sector()
    assert check(three_sector) == []
    housing = load_model((DEMO / "model.yaml").read_text())
    result = replace(e.apply_edits(three_sector, e.load_edit_file(DEMO / "edits" / "housing.yaml")), name=housing.name)
    assert diff(result, housing) == []
    assert result == housing


@pytest.fixture(scope="module")
def authors_mode():
    description = yaml.safe_load((DEMO / "dynare.yaml").read_text())
    with zipfile.ZipFile(fetch(description["source"]["url"], description["source"]["sha256"])) as files:
        return _mode_in_our_names(files.read("Domestic Sector/multisector_mode.mat"))


def test_the_three_sector_model_is_solved_at_the_authors_mode(authors_mode):
    """Its parameters at the housing model's posterior mode, without housing's own (its instances, its shocks, its element of
    each vector): the long run, with the non-traded sector's targets including housing's, is found from the three-sector
    starting values, and the model has one stable solution."""
    own = {"production": 3, "priced": 2}
    vectors = {"rho_a": "production", "sd_a": "production", "slope_pi_w": "production", "chi_w": "production", "sd_ws": "production",
               "chi": "priced", "sd_e": "priced"}
    values = {k: (v[:own[vectors[k]]] if k in vectors else v) for k, v in authors_mode.items() if "[h]" not in k and not k.startswith("housing_shocks.")}
    system = compile_model(_three_sector())
    params = {**system.fixed_parameters(), **values}
    assert set(system.parameter_shapes()) == set(params) | set(system.long_run.slots)
    computed, status = complete_parameters(system, params)
    solved = solve_linear(system, params)
    print(f"\n   three-sector model: {system.n_variables} variables, {len(system.shock_labels)} shocks; long run: omega {np.round(np.asarray(computed['omega']), 4)}, "
          f"omega_f {float(computed['omega_f']):.4f}, q_ss {float(computed['q_ss']):.4f}")
    assert status == Status.OK and solved.status == Status.OK
