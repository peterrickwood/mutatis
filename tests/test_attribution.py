"""Attribution (decision 100): what each step along a path of edits does to reported quantities. Checked on a VAR estimated
by the exact formula and on a model that is not linear estimated block by block: each version's quantities are those of
running that version alone, a step's movement is the change from the version before, the movements add up to the whole
change, and a step that changes only a scenario estimates nothing."""

import json

import numpy as np
import yaml

from mutatis.__main__ import main
from mutatis.spec import edits as e
from mutatis.spec.model import Hold, Scenario
from mutatis.spec.yaml_io import dump_model, load_model
from mutatis.versions import run as runs
from tests.infer.test_at_data import GROWTH, _growth_data
from tests.test_versions import flat_var_and_data


def _checked(found, model, dataset, start, steps, report, tmp_path, **options):
    """What every attribution must satisfy; returns the medians of each version."""
    quantity = report[0]
    medians = [np.asarray(version["quantities"][quantity]["median"]) for version in found["versions"]]
    assert [version["name"] for version in found["versions"]] == ["start"] + [name for name, _ in steps]
    edits = list(start)
    for i, version in enumerate(found["versions"]):   # each version's quantities are what running that version alone gives
        edits += steps[i - 1][1] if i else []
        alone = runs.run(model, dataset, store=tmp_path / "alone", edits=edits, report=report, **options)
        for statistic in ("median", "mean", "sd"):
            np.testing.assert_allclose(version["quantities"][quantity][statistic], alone.summary["quantities"][quantity][statistic], rtol=1e-9, atol=1e-12)
    for i, step in enumerate(found["steps"]):         # a step's movement is the change from the version before
        np.testing.assert_allclose(step["movement"][quantity]["median"], medians[i + 1] - medians[i], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(sum(np.asarray(step["movement"][quantity]["median"]) for step in found["steps"]), medians[-1] - medians[0], rtol=1e-9, atol=1e-12)
    return medians


def test_attribution_on_a_var_and_through_the_command(tmp_path):
    """From a one-period rise: hold it three periods (a scenario only, so nothing is estimated again), then change a prior
    (estimated again). The command gives the same."""
    model, dataset = flat_var_and_data()
    rise = lambda periods: Scenario(8, hold=(Hold("y[a]", "u[a]", add=1.0, periods=periods),))
    start = [e.AddScenario("rise", rise(1))]
    steps = [("longer", [e.RemoveScenario("rise"), e.AddScenario("rise", rise(3))]),
             ("another_prior", [e.SetPrior("dynamics.Sigma", prior="inverse_wishart(df=10, scale=identity)")])]
    report = ("scenario(rise, y[a]) - baseline(rise, y[a])",)
    found = runs.attribute(model, dataset, steps, report, store=tmp_path / "store", start=start, n_draws=500)
    medians = _checked(found, model, dataset, start, steps, report, tmp_path, n_draws=500)
    assert [version["estimated"] for version in found["versions"]] == [True, False, True]
    assert found["versions"][0]["result"] == found["versions"][1]["result"] != found["versions"][2]["result"]
    assert len(list((tmp_path / "store").iterdir())) == 2                                  # two posteriors for three versions
    np.testing.assert_allclose(medians[1][:3], 1.0, atol=1e-9)                             # held three periods
    longer = np.asarray(found["steps"][0]["movement"][report[0]]["median"])
    assert abs(longer[0]) < 1e-9 and abs(longer[1]) > 0.01                                 # the first period is held either way; the second is not
    assert np.abs(found["steps"][1]["movement"][report[0]]["median"]).max() > 0            # another prior, other draws
    # The command: the same versions from files.
    (tmp_path / "model.yaml").write_text(dump_model(model)); dataset.write_csv(tmp_path / "data.csv")
    for name, edits in [("start", start)] + steps:
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump([edit.to_dict() for edit in edits]))
    (tmp_path / "report.yaml").write_text(yaml.safe_dump(list(report)))
    assert main(["attribute", str(tmp_path / "model.yaml"), "--data", str(tmp_path / "data.csv"), "--edits", str(tmp_path / "start.yaml"), "--step", str(tmp_path / "longer.yaml"),
                 "--step", str(tmp_path / "another_prior.yaml"), "--report", str(tmp_path / "report.yaml"), "--draws", "500", "--store", str(tmp_path / "store"),
                 "--out", str(tmp_path / "found.json")]) == 0
    assert json.loads((tmp_path / "found.json").read_text()) == json.loads(json.dumps(found))
    assert len(list((tmp_path / "store").iterdir())) == 2                                  # and it estimated nothing: both posteriors were in the store


def test_attribution_on_a_model_that_is_not_linear(tmp_path):
    """The same on a model stepped by solving its own equations, estimated block by block at its peak, with the scenario
    written against shared names: a longer hold, then a wider prior."""
    dataset, _, _, _ = _growth_data(n=80)
    up = lambda periods: Scenario(6, "2012Q1", (Hold("log_spending", "surprise", add=0.01, periods=periods),))
    start = [e.AddConcept("log_spending", "log(C)"), e.AddConcept("surprise", "spending.e"), e.AddScenario("up", up(2))]
    steps = [("longer", [e.RemoveScenario("up"), e.AddScenario("up", up(4))]), ("wider_prior", [e.SetPrior("spending.b", prior="normal(1, 2)")])]
    report = ("100 * (scenario(up, log_spending) - baseline(up, log_spending))",)
    options = {"route": "by_block", "method": "peak"}
    found = runs.attribute(load_model(GROWTH), dataset, steps, report, store=tmp_path / "store", start=start, **options)
    medians = _checked(found, load_model(GROWTH), dataset, start, steps, report, tmp_path, **options)
    assert [version["estimated"] for version in found["versions"]] == [True, False, True]
    np.testing.assert_allclose(medians[1][:4], 1.0, atol=1e-8)
    np.testing.assert_allclose(np.asarray(found["steps"][0]["movement"][report[0]]["median"])[:2], 0.0, atol=1e-8)
