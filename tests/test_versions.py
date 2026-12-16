"""Running, storing, loading and comparing versions."""

import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.spec import edits as e
from mutatis.versions import run as runs
from tests.infer.test_routes import PARAMS
from tests.infer.test_regression import FLAT
from mutatis.compile.system import compile_model
from mutatis.quantities.simulate import simulate_data
from mutatis.infer.posterior import Posterior
from mutatis.versions.pipeline import prepare, solver
from tests.spec.fixtures import toy
import jax


def flat_var_and_data():
    model = toy("two_variable")
    for edit in FLAT:
        model = edit.apply(model)
    system = compile_model(model)
    params = {k: jnp.asarray(v, dtype=float) for k, v in PARAMS["two_variable"].items()}
    dataset = simulate_data(system, solver(system)(params), jax.random.key(0), 120, start_state=np.zeros(2))
    return model, dataset


def test_run_store_reload_and_cache(tmp_path):
    model, dataset = flat_var_and_data()
    first = runs.run(model, dataset, store=tmp_path, n_draws=500)
    assert first.run["method"] == "exact_regression" and first.run["route"] == "read_off"
    assert {p.name for p in first.folder.iterdir()} == {"spec.yaml", "run.json", "posterior.npz", "data.npz", "summary.json", "quantities.npz"}
    again = runs.run(model, dataset, store=tmp_path, n_draws=500)
    assert again.folder == first.folder and again.summary == first.summary   # the same inputs give the stored result
    other_seed = runs.run(model, dataset, store=tmp_path, n_draws=500, seed=1)
    assert other_seed.folder != first.folder
    assert runs.load_result(first.folder).model == first.model


def test_the_time_a_run_may_take_is_not_part_of_its_key(tmp_path, monkeypatch, caplog):
    """With a stand-in for the sampler (prior draws, converged only when allowed 100 seconds or more), so that only the
    store's rule is at work: a stored run answers a request whatever the time allowed, unless it stopped short of its
    convergence tests and the request allows more time than it had; then it is run again and replaced."""
    _, dataset = flat_var_and_data()
    model, allowed = toy("two_variable"), []

    def stand_in(problem, key, method, max_seconds, **options):
        allowed.append(max_seconds)
        draws = np.asarray(jax.vmap(problem.draw_prior)(jax.random.split(key, 50)))
        return Posterior(draws, np.full(50, 1 / 50), None, "stand-in", {"converged": max_seconds >= 100.0})

    monkeypatch.setattr(runs, "estimate", stand_in)
    caplog.set_level("INFO", logger="mutatis")
    run = lambda seconds: runs.run(model, dataset, store=tmp_path, method="mcmc", max_seconds=seconds)
    short = run(10.0)
    assert short.summary["converged"] is False and short.run["settings"]["max_seconds"] == 10.0
    assert run(5.0).summary == short.summary and run(10.0).summary == short.summary and allowed == [10.0]   # no more time allowed: the stored run answers
    longer = run(200.0)                                                                                    # more time allowed: run again, in the same place
    assert longer.folder == short.folder and allowed == [10.0, 200.0]
    assert longer.summary["converged"] is True and longer.run["settings"]["max_seconds"] == 200.0
    assert run(50.0).summary == longer.summary and run(5000.0).summary == longer.summary                   # a converged run answers whatever the time allowed
    assert allowed == [10.0, 200.0] and len(list(tmp_path.iterdir())) == 1
    said = [r.getMessage().split(": ", 1)[1].split(";")[0] for r in caplog.records]                        # and each request says what was done
    assert said == ["estimating by mcmc", "stored", "already in the store", "already in the store",
                    "the stored run did not converge in the time it had, and more is allowed now", "estimating by mcmc", "stored",
                    "already in the store", "already in the store"]


def test_how_the_work_is_spread_is_not_part_of_a_run_s_key(tmp_path, monkeypatch):
    """With a stand-in for the sampler: a stored run answers a request that differs only in the number of worker processes,
    which is recorded with the run that was made. Any other setting is another run."""
    _, dataset = flat_var_and_data()
    model, made = toy("two_variable"), []

    def stand_in(problem, key, method, first_answer=None, **options):
        made.append(options)
        draws = np.asarray(jax.vmap(problem.draw_prior)(jax.random.split(key, 50)))
        return Posterior(draws, np.full(50, 1 / 50), None, "stand-in", {"converged": True})

    monkeypatch.setattr(runs, "estimate", stand_in)
    first = runs.run(model, dataset, store=tmp_path, method="mcmc", processes=4)
    assert first.run["settings"]["processes"] == 4
    for processes in (1, 8, "auto"):
        again = runs.run(model, dataset, store=tmp_path, method="mcmc", processes=processes)
        assert again.folder == first.folder and again.run["settings"]["processes"] == 4
    assert runs.run(model, dataset, store=tmp_path, method="mcmc").folder == first.folder      # the default too
    assert made == [{"processes": 4}]
    assert runs.run(model, dataset, store=tmp_path, method="mcmc", processes=4, replicas=8).folder != first.folder


def test_a_first_answer_is_stored_while_the_run_goes_on_and_replaced_when_it_ends(tmp_path, monkeypatch, caplog):
    """With a stand-in for the sampler, which hands over a first answer and then returns: the first answer is in the store,
    marked provisional, while the run goes on, and its table is logged; the final result replaces it in the same place. The
    reported quantities are computed once when the final draws are the first answer's, and again when they are not. A
    provisional run left by a run that did not end answers no request."""
    _, dataset = flat_var_and_data()
    model, report, seen, calls = toy("two_variable"), ("response(y[a], u[b], horizons=0..4)",), [], []
    by_draw = runs._quantities_by_draw
    monkeypatch.setattr(runs, "_quantities_by_draw", lambda *args: calls.append(len(args[1].weights)) or by_draw(*args))

    def stand_in(final_draws, ends=True):
        def estimate(problem, key, method, first_answer, **options):
            draws = np.asarray(jax.vmap(problem.draw_prior)(jax.random.split(key, 50)))
            first_answer(Posterior(draws, np.full(50, 1 / 50), None, "stand-in", {"converged": True, "status": "converged; a first answer: the peak search goes on"}))
            stored = next(r for r in map(runs.load_result, tmp_path.iterdir()) if r.summary.get("provisional"))   # the one run now going
            seen.append((stored, runs._answers(stored, {})))
            if not ends:
                raise KeyboardInterrupt
            return Posterior(draws[:final_draws], np.full(final_draws, 1 / final_draws), None, "stand-in", {"converged": True, "status": "converged"})
        return estimate

    caplog.set_level("INFO", logger="mutatis")
    monkeypatch.setattr(runs, "estimate", stand_in(50))
    final = runs.run(model, dataset, store=tmp_path, method="mcmc", report=report)
    early, answers = seen[0]
    assert early.summary["provisional"] is True and not answers and early.folder == final.folder and "a first answer" in early.summary["status"]
    assert "provisional" not in final.summary and final.summary["status"] == "converged" and final.summary["parameters"] == early.summary["parameters"]
    assert calls == [50] and len(list(tmp_path.iterdir())) == 1                      # the same draws: their quantities are not computed again
    logged = next(r.getMessage() for r in caplog.records if "a first answer is stored" in r.getMessage())
    assert logged.splitlines()[1].split() == ["parameter", "mean", "(sd)"] and len(logged.splitlines()) == 2 + len(early.summary["parameters"])
    assert runs.run(model, dataset, store=tmp_path, method="mcmc", report=report).summary == final.summary and calls == [50]   # the final run answers

    monkeypatch.setattr(runs, "estimate", stand_in(30))                              # another seed, and the first answer is superseded: computed again
    other = runs.run(model, dataset, store=tmp_path, method="mcmc", report=report, seed=1)
    assert calls == [50, 50, 30] and other.summary["draws"] == 30 and "provisional" not in other.summary

    monkeypatch.setattr(runs, "estimate", stand_in(50, ends=False))                  # a run stopped after its first answer leaves it in the store
    with pytest.raises(KeyboardInterrupt):
        runs.run(model, dataset, store=tmp_path, method="mcmc", report=report, seed=2)
    left = seen[-1][0].folder
    assert runs.load_result(left).summary["provisional"] is True
    monkeypatch.setattr(runs, "estimate", stand_in(50))
    again = runs.run(model, dataset, store=tmp_path, method="mcmc", report=report, seed=2)   # which does not answer: the run is made again
    assert again.folder == left and "provisional" not in again.summary
    assert any("the stored run is the first answer of a run that did not end" in r.getMessage() for r in caplog.records)


def test_ranges_by_a_sampler_through_the_run(tmp_path, monkeypatch):
    """A forward-looking model whose rotation has no prior, which the exact formula does not cover: `run()` hands the report to
    whatever computes the ranges (here the peak method, which is quick, with the rotation dealt with apart), and its automatic
    choice for such a model is the general sampler (seen with a stand-in, so that no chains are run)."""
    from tests.infer.test_restrictions import TWO_SHOCK_TRUTH

    model = e.SetPrior("demand.Q", prior="none").apply(toy("two_shock_forward_looking"))
    system = compile_model(model)
    dataset = simulate_data(system, solver(system)({k: jnp.asarray(v, dtype=float) for k, v in TWO_SHOCK_TRUTH.items()}), jax.random.key(4), 80)
    report = ("response(p, e[s1], horizons=0..3)",)
    result = runs.run(model, dataset, store=tmp_path, method="peak", report=report, n_draws=40)
    ranges = result.summary["quantities"][report[0]]
    assert result.run["method"] == "peak (normal approximation) + ranges" and ranges["draws"] == 40 and result.summary["plausibility"] == 1.0
    np.testing.assert_allclose(ranges["set_mean_lower"], 0.0, atol=1e-9)             # the restriction's bound; the upper end is checked in tests/infer
    assert np.all(np.diff(ranges["set_mean_upper"]) < 0) and ranges["set_mean_upper"][-1] > 0
    asked = []
    monkeypatch.setattr(runs, "estimate", lambda problem, key, method, **options: asked.append((method, options.get("report"))) or 1 / 0)
    with pytest.raises(ZeroDivisionError):
        runs.run(model, dataset, store=tmp_path, report=report)
    assert asked == [("mcmc", report)]


def test_storing_a_run_computes_its_quantities_once(tmp_path, monkeypatch):
    """The summary and the file of draws come from one computation of the reported quantities."""
    _, dataset = flat_var_and_data()
    model, report, calls = toy("two_variable"), ("response(y[a], u[b], horizons=0..4)",), []
    problem = prepare(model, dataset)
    draws = np.asarray(jax.vmap(problem.draw_prior)(jax.random.split(jax.random.key(0), 50)))
    by_draw = runs._quantities_by_draw
    monkeypatch.setattr(runs, "_quantities_by_draw", lambda *args: calls.append(args[3]) or by_draw(*args))
    settings = {"route": problem.route, "start": problem.start, "method": "prior"}
    result = runs.save_result(tmp_path / "prior", model, [], dataset, problem, Posterior(draws, np.full(50, 1 / 50), None, "prior"), settings, seed=0, report=report)
    assert calls == [report]
    with np.load(result.folder / "quantities.npz") as stored:
        assert stored["q0"].shape == (50, 5)
        np.testing.assert_allclose(stored["q0"].mean(axis=0), result.summary["quantities"][report[0]]["mean"], rtol=1e-12)


def test_a_run_keeps_its_data_and_rebuilds_its_problem(tmp_path):
    """Stored through `save_result` with prior draws in place of a posterior, so no sampler runs."""
    _, dataset = flat_var_and_data()
    model = toy("two_variable")
    for values in dataset.series.values():
        values[[3, 7]] = [np.nan, -np.nan]                 # missing values, of either sign, survive exactly
    problem = prepare(model, dataset)
    draws = np.asarray(jax.vmap(problem.draw_prior)(jax.random.split(jax.random.key(0), 50)))
    posterior = Posterior(draws, np.full(50, 1 / 50), None, "prior")
    settings = {"route": problem.route, "start": problem.start, "method": "prior"}
    result = runs.load_result(runs.save_result(tmp_path / "prior", model, [], dataset, problem, posterior, settings, seed=0).folder)
    stored = runs.load_data(result)
    assert stored.dates == dataset.dates and stored.series.keys() == dataset.series.keys()
    assert all(np.array_equal(stored.series[k], v, equal_nan=True) for k, v in dataset.series.items())
    problem = runs.problem_of(result, stored)
    assert problem.route == "kalman" and problem.start == result.run["settings"]["start"]
    posterior = runs.load_posterior(result)
    assert posterior.particles.shape == (50, problem.size) and np.isclose(posterior.weights.sum(), 1.0)
    np.save(result.folder / "values.npy", np.zeros(1))     # a stray file is harmless; altered data are refused
    with np.load(result.folder / "data.npz") as original:
        np.savez(result.folder / "data.npz", dates=original["dates"], names=original["names"], values=original["values"] + 1.0)
    with pytest.raises(ValueError, match="fingerprint"):
        runs.load_data(result)
    (result.folder / "data.npz").unlink()
    assert runs.load_data(result) is None                  # stored before runs kept their data


def test_compare_lists_the_edits_and_the_changes(tmp_path):
    model, dataset = flat_var_and_data()
    base = runs.run(model, dataset, store=tmp_path, n_draws=500)
    restricted = runs.run(model, dataset, store=tmp_path, n_draws=500, edits=[e.ReplaceEquation("dynamics", 0, "y = c + B @ y(-1) + u")])
    assert restricted.folder == base.folder   # the same equation text: the same model, so the same stored result
    changed = runs.run(model, dataset, store=tmp_path, n_draws=500, edits=[e.SetPrior("dynamics.Sigma", prior="inverse_wishart(df=10, scale=identity)")])
    text = runs.compare(base, changed)
    assert '"set_prior": {"target": "dynamics.Sigma", "prior": "inverse_wishart(df=10, scale=identity)"}' in text
    assert "dynamics.B[a, b]" in text and "not defined" in text


def test_the_run_command_offers_every_sampler():
    from mutatis.__main__ import METHODS
    from mutatis.infer.estimate import SAMPLERS

    assert set(METHODS) == {"auto", *SAMPLERS}


def test_quantities_are_computed_a_batch_of_draws_at_a_time(monkeypatch):
    """The same values whatever the batch, including one that does not divide the number of draws: first with a made-up
    quantity whose value is known exactly, then with a response of a model."""
    import jax.numpy as jnp

    made_up = Posterior(np.linspace(-1.0, 3.0, 9).reshape(-1, 1), np.full(9, 1 / 9), None, "made up")
    for batch in (4, 9, 500):                              # 9 draws in batches of 4 (padded to 12 and cut back), in one batch, in a batch larger than there are draws
        monkeypatch.setattr(runs, "DRAWS_AT_ONCE", batch)
        monkeypatch.setattr(runs, "_quantities_at", lambda problem, z, quantities: (jnp.stack([z[0], 2 * z[0]]),))
        np.testing.assert_array_equal(runs._quantities_by_draw(None, made_up, None, ("anything",))["anything"], made_up.particles * [1.0, 2.0])
    monkeypatch.undo()
    _, dataset = flat_var_and_data()
    problem = prepare(toy("two_variable"), dataset)
    draws = np.asarray(jax.vmap(problem.draw_prior)(jax.random.split(jax.random.key(0), 50)))
    posterior, response = Posterior(draws, np.full(50, 1 / 50), None, "prior"), ("response(y[a], u[b], horizons=0..4)",)
    whole = runs._quantities_by_draw(problem, posterior, None, response)[response[0]]
    monkeypatch.setattr(runs, "DRAWS_AT_ONCE", 7)
    in_batches = runs._quantities_by_draw(problem, posterior, None, response)[response[0]]
    assert whole.shape == (50, 5) and np.ptp(whole, axis=0).max() > 0
    np.testing.assert_allclose(in_batches, whole, rtol=1e-12, atol=1e-15)


def test_draws_in_which_a_quantity_has_no_value_are_counted_and_left_out(monkeypatch):
    """A quantity that cannot be computed in some draws (a scenario with no path there, say) must not turn every statistic into
    "not a number", nor vanish silently: the statistics are over the draws that have a value, and the others are counted."""
    import jax.numpy as jnp

    from mutatis.infer.posterior import Posterior

    draws = np.linspace(-1.0, 3.0, 9).reshape(-1, 1)     # two of the nine are negative
    monkeypatch.setattr(runs, "_quantities_at", lambda problem, z, quantities: (jnp.where(z[0] < 0, jnp.nan, jnp.stack([z[0], 2 * z[0]])),))
    stats = runs._summarise_quantities(None, Posterior(draws, np.full(9, 1 / 9), None, "made up"), None, ("anything",))["anything"]
    kept = draws[draws[:, 0] >= 0, 0]
    assert stats["draws"] == 7 and stats["draws_without_a_value"] == 2
    np.testing.assert_allclose(stats["median"], [np.median(kept), 2 * np.median(kept)])
    np.testing.assert_allclose(stats["mean"], [kept.mean(), 2 * kept.mean()])
    monkeypatch.setattr(runs, "_quantities_at", lambda problem, z, quantities: (jnp.stack([z[0], 2 * z[0]]),))
    stats = runs._summarise_quantities(None, Posterior(draws, np.full(9, 1 / 9), None, "made up"), None, ("anything",))["anything"]
    assert stats["draws"] == 9 and stats["draws_without_a_value"] == 0


def test_a_run_s_settings_are_its_method_s_and_do_not_change_unnoticed():
    """A run's key is made from its settings, so a setting that appears, goes or changes its default gives every stored run
    another key. The general sampler's are written out here: a change to them is to be decided, not discovered. What a
    sampler is handed by `estimate()` itself (`HOOKS`) is not a setting."""
    from mutatis.infer.estimate import HOOKS, settings

    model, dataset = flat_var_and_data()
    assert runs._settings(prepare(model, dataset), "mcmc", {"max_seconds": 60.0}, ("y[a]",)) == {
        "route": "read_off", "start": "data", "method": "mcmc", "step": "nuts", "rungs": "decide", "reference": "auto", "replicas": "auto", "starts": "search",
        "precision": 0.05, "max_seconds": 60.0, "initial_rungs": 8, "max_rungs": 64, "hmc_max_steps": 10, "random_walk_steps": 10, "target_acceptance": None,
        "dense_limit": 200, "processes": "auto", "rhat": 1.01, "tail_ess": 400, "round_trips": 2, "miss_probability": 0.05, "smallest_peak": 0.01,
        "search_limit": 200, "valley": 2.0, "minor_peak": 1e-4, "warmup_rhat": 1.05, "ladder_after": 1000, "max_kept": 50000,
        "report": ["y[a]"]}
    assert settings("peak") == {"n_draws": 2000, "max_seconds": 600.0, "processes": 1, "miss_probability": 0.05, "smallest_peak": 0.01, "search_limit": 200, "valley": 2.0, "minor_peak": 1e-4}
    assert settings("exact_regression") == {"n_draws": 4000, "report": (), "max_tries": 10_000}
    assert HOOKS == ("counted", "first_answer") and not set(HOOKS) & set(settings("mcmc"))


def test_a_setting_the_method_does_not_have_is_an_error(tmp_path, capsys):
    """In code and on the command line, where settings are given by options of their own and by --set NAME=VALUE."""
    import yaml

    from mutatis.__main__ import main
    from mutatis.infer.estimate import SettingError
    from mutatis.spec.yaml_io import dump_model

    model, dataset = flat_var_and_data()
    with pytest.raises(SettingError, match="the method exact_regression has no setting rungs; its settings are max_tries, n_draws, report"):
        runs.run(model, dataset, store=tmp_path / "store", rungs=1)
    (tmp_path / "model.yaml").write_text(dump_model(model)); dataset.write_csv(tmp_path / "data.csv")
    command = ["run", str(tmp_path / "model.yaml"), "--data", str(tmp_path / "data.csv"), "--store", str(tmp_path / "store")]
    assert main(command + ["--rungs", "1", "--set", "step=hmc"]) == 2
    assert "the method exact_regression has no setting rungs, step" in capsys.readouterr().err
    assert not (tmp_path / "store").exists() or not list((tmp_path / "store").iterdir())      # nothing was estimated or stored
    assert main(command + ["--draws", "300", "--set", "max_tries=50"]) == 0
    (stored,) = (tmp_path / "store").iterdir()
    given = runs.load_result(stored).run["settings"]
    assert given["n_draws"] == 300 and given["max_tries"] == 50
    for wrong in (["--draws", "300", "--set", "n_draws=200"], ["--set", "n_draws"], ["--set", "=3"]):
        with pytest.raises(SystemExit):
            main(command + wrong)


def test_a_value_a_setting_does_not_accept_is_an_error_that_says_what_it_takes(tmp_path, capsys):
    """A value of the wrong kind (a word for a number) and a value the method refuses (a number out of range) both end the
    run before anything is estimated, with a message that names the setting: in code as a `SettingError`, and on the
    command line as that message alone (no traceback) and exit status 2."""
    from mutatis.__main__ import main
    from mutatis.infer.estimate import SettingError
    from mutatis.spec.yaml_io import dump_model

    model = toy("two_variable")                       # proper priors, so the general sampler and the peak method apply
    system = compile_model(model)
    dataset = simulate_data(system, solver(system)({k: jnp.asarray(v, dtype=float) for k, v in PARAMS["two_variable"].items()}), jax.random.key(0), 120, start_state=np.zeros(2))
    with pytest.raises(SettingError, match="the setting tail_ess of the method mcmc takes a whole number, not 'many'"):
        runs.run(model, dataset, store=tmp_path / "store", method="mcmc", tail_ess="many")
    with pytest.raises(SettingError, match="the setting max_kept of the method mcmc takes a whole number or a word, not 2000.5"):
        runs.run(model, dataset, store=tmp_path / "store", method="mcmc", max_kept=2000.5)
    with pytest.raises(SettingError, match="rhat must be above 1"):
        runs.run(model, dataset, store=tmp_path / "store", method="mcmc", rhat=1.0)
    (tmp_path / "model.yaml").write_text(dump_model(model)); dataset.write_csv(tmp_path / "data.csv")
    command = ["run", str(tmp_path / "model.yaml"), "--data", str(tmp_path / "data.csv"), "--store", str(tmp_path / "store")]
    for options, message in ((["--method", "mcmc", "--set", "tail_ess=many"], "the setting tail_ess of the method mcmc takes a whole number, not 'many'"),
                             (["--method", "mcmc", "--max-kept", "none"], "max_kept is 'all' or a whole number of at least 100"),
                             (["--method", "mcmc", "--set", "step=walk"], "unknown step rule 'walk': use one of nuts, hmc, random_walk"),
                             (["--method", "mcmc", "--replicas", "1"], "replicas is 'auto' or a whole number of at least 2"),
                             (["--method", "peak", "--smallest-peak", "0"], "miss_probability and smallest_peak are between 0 and 1"),
                             (["--method", "peak", "--draws", "0"], "processes and n_draws are whole numbers of at least 1")):
        assert main(command + options) == 2
        printed = capsys.readouterr().err
        assert message in printed and "Traceback" not in printed
    assert not (tmp_path / "store").exists() or not any((tmp_path / "store").iterdir())      # nothing was estimated or stored


def test_parameters_are_summarised_from_the_draws_themselves():
    """With equal weights every draw is used once: the summary is the draws' own mean and quantiles, whatever the key. With
    unequal weights the draws are picked by weight, so a draw with all the weight is the summary."""
    import jax

    model, dataset = flat_var_and_data()
    problem = prepare(model, dataset)
    z = np.random.default_rng(0).normal(size=(37, problem.size))
    posterior = Posterior(z, np.full(37, 1 / 37), None, "made up")
    summary = runs._summarise_parameters(problem, posterior, jax.random.key(0))["parameters"]
    assert summary == runs._summarise_parameters(problem, posterior, jax.random.key(1))["parameters"]
    values = jax.vmap(problem.parameters)(jnp.asarray(z))
    checked = 0
    for name, info in problem.system.parameters.items():
        if info.kind in ("fixed", "no_prior"):
            continue
        columns = np.asarray(values[name]).reshape(37, -1)
        for i, label in enumerate(runs._element_labels(name, info.axes, problem.system.sets)):
            entry = summary[label]
            np.testing.assert_allclose([entry["mean"], entry["sd"], entry["q05"], entry["q50"], entry["q95"]],
                                       [columns[:, i].mean(), columns[:, i].std(), *np.quantile(columns[:, i], [0.05, 0.5, 0.95])], rtol=1e-12)
            checked += 1
    assert checked >= 4
    one = Posterior(z, np.eye(37)[5], None, "made up")
    for label, entry in runs._summarise_parameters(problem, one, jax.random.key(0))["parameters"].items():
        if "mean" in entry:
            assert entry["sd"] == pytest.approx(0.0, abs=1e-12) and entry["mean"] == pytest.approx(entry["q50"])
