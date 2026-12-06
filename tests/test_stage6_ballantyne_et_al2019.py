"""Stage 6 (slow tier): MARTIN, the Reserve Bank of Australia's macroeconometric model (Ballantyne and others 2019), written
whole as a specification from the paper's online appendix (demos/ballantyne_et_al2019), on the data of the bank's public workfile.
About eight minutes.
Needs network access the first time (the workfile is downloaded per the demonstration's manifest; nothing from it is stored).

Run: .venv/bin/python -m pytest -m slow -s tests/test_stage6_ballantyne_et_al2019.py

What "reproduced" means here was fixed before anything was run (decision 88):

- At the workfile's data every identity of the specification holds, to rounding error; the exceptions are listed with their
  reasons (reference/identities.csv), and the test fails if a listed one holds after all.
- For each estimated equation, the peak of the posterior under flat priors (wide ones on three long-run coefficients, which
  move no printed digit: decision 99), with the likelihood computed block by block
  (every block's inputs taken from the data, as the equations were estimated), equals the coefficients the appendix prints,
  to the printed digits (reference/coefficients.csv). The exceptions are marked there and described in reference/README.md;
  the test fails if a marked one matches after all.
- The regression statistics the appendix prints are shown beside ours, with no pass mark (reference/statistics.csv).
- The response to a rise in the cash rate, set up as the paper's public program sets it up, is shown beside the paper's
  published responses, with no pass mark.

Equations that cannot be re-estimated from the public workfile take their printed coefficients (reference/README.md says which
and why, and lists every difference found between the appendix and the workfile).
"""

import csv
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from mutatis.infer.at_data import block_shocks, identity_gaps
from mutatis.measure.data import evaluate_series
from mutatis.measure.manifest import load_manifest
from mutatis.spec.yaml_io import load_model
from mutatis.versions import run as runs
from mutatis.versions.pipeline import prepare

pytestmark = pytest.mark.slow
DEMO = Path(__file__).resolve().parents[1] / "demos" / "ballantyne_et_al2019"


def _rows(name):
    with open(DEMO / "reference" / name, newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture(scope="module")
def dataset():
    return load_manifest(DEMO / "data.yaml")


@pytest.fixture(scope="module")
def estimated(dataset, tmp_path_factory):
    """The specification estimated through the generic run: block by block, the peak under its flat priors."""
    model = load_model((DEMO / "model.yaml").read_text())
    result = runs.run(model, dataset, store=tmp_path_factory.mktemp("store"), route="by_block", method="peak")
    return result, prepare(model, dataset, route="by_block")


def test_every_identity_holds_at_the_data(dataset):
    problem = prepare(load_model((DEMO / "model.yaml").read_text()), dataset, route="by_block")
    at = problem.at_data
    gaps = identity_gaps(problem.system, at, {k: jnp.asarray(v) for k, v in problem.layout.fixed.items()})
    assert gaps, "the specification has identities"
    listed = {row["block"]: row for row in _rows("identities.csv")}
    assert set(listed) <= set(gaps), "an exception is listed for a block that is not an identity"
    for block in at.blocks:
        if block.block in gaps:
            size = np.abs(at.now[block.periods][:, block.outputs]).max()
            print(f"\n   {block.block:28s} {at.dates[block.periods[0]]} to {at.dates[block.periods[-1]]}: largest gap {gaps[block.block]:.1e} (largest value {size:.4g})", end="")
            if block.block in listed:
                print(f"  listed: {listed[block.block]['reason']}", end="")
                assert 1e-12 * size < gaps[block.block] <= float(listed[block.block]["allowed_gap"]) * (1 + 1e-9), block.block
            else:
                assert gaps[block.block] <= 1e-12 * size, block.block


def test_the_peak_under_flat_priors_equals_the_printed_coefficients(estimated):
    result, _ = estimated
    print(f"\n   {result.summary['status']}; {result.summary['peak_search']}")
    different = []
    for row in _rows("coefficients.csv"):
        label, printed = f"{row['block']}.{row['parameter']}", row["printed"]
        entry = result.summary["parameters"][label]
        decimals = len(printed.split(".")[1])
        ours = f"{entry['peak']:.{decimals}f}"
        print(f"   ({row['equation']}) {label:24s} peak {entry['peak']:+.6f}  printed {printed:>6s}   spread by the normal approximation {entry['sd']:.4f}  printed standard error {row['printed_standard_error']}")
        if (float(ours) != float(printed)) != bool(row["exception"]):
            different.append(f"{label}: {ours} against the printed {printed}" + (f", though listed as an exception ({row['exception']})" if row["exception"] else ""))
        elif row["exception"]:
            print(f"       listed exception ({row['exception']}): {ours} against the printed {printed}")
    assert not different, "; ".join(different)


def test_regression_statistics_beside_the_printed_ones(estimated, dataset):
    """Printed, not asserted: the appendix's statistics do not all follow from its own coefficients (decision 88)."""
    result, problem = estimated
    at = problem.at_data
    peak = {name: jnp.asarray(np.reshape([result.summary["parameters"][label]["peak"] for label in runs._element_labels(name, info.axes, problem.system.sets)], info.shape))
            for name, info in problem.system.parameters.items() if info.kind != "fixed"}
    params = {**{k: jnp.asarray(v) for k, v in problem.layout.fixed.items()}, **peak}
    for row in _rows("statistics.csv"):
        block = next(b for b in at.blocks if b.block == row["block"])
        errors = np.ravel(np.asarray(block_shocks(problem.system, at, block, params)[0]))
        rows = [dataset.dates.index(at.dates[t]) for t in block.periods]
        regressand = evaluate_series(row["regressand"], dataset.series)[rows]
        n, k = len(errors), int(row["coefficients"])
        ours = {"r_squared": 1 - np.sum(errors**2) / np.sum((regressand - regressand.mean()) ** 2), "standard_error_of_regression": np.sqrt(np.sum(errors**2) / (n - k)),
                "durbin_watson": np.sum(np.diff(errors) ** 2) / np.sum(errors**2)}
        print(f"\n   ({row['equation']}) {row['block']}, {at.dates[block.periods[0]]} to {at.dates[block.periods[-1]]} ({n} quarters): "
              + "; ".join(f"{name.replace('_', ' ')} {value:.4f} (printed {row[name]})" for name, value in ours.items()), end="")
        assert np.all(np.isfinite(list(ours.values())))


def _published(dataset_manifest, sheet, columns):
    """The MARTIN columns of one sheet of the paper's published graph data (in the same archive as the workfile): quarter by quarter."""
    import io
    import zipfile

    import openpyxl
    import yaml

    from mutatis.measure.manifest import fetch

    source = yaml.safe_load(dataset_manifest.read_text())["source"]
    with zipfile.ZipFile(fetch(source["url"], source["sha256"])) as archive:
        rows = list(openpyxl.load_workbook(io.BytesIO(archive.read("rdp-2019-07-graph-data.xlsx")), read_only=True, data_only=True)[sheet].iter_rows(values_only=True))
    rows = [r for r in rows if isinstance(r[0], (int, float)) and not isinstance(r[0], bool)]
    assert [int(r[0]) for r in rows] == list(range(len(rows))), "the sheet's rows are quarters 0, 1, 2, ..."
    return {name: np.array([float(r[column]) for r in rows]) for name, column in columns.items()}


def test_the_papers_cash_rate_rise_beside_its_published_responses(estimated, dataset):
    """The specification's own scenario, set up as the paper's public program sets up its first experiment: from 2019Q1 the cash
    rate is held 1 percentage point above baseline for four quarters and then follows its rule, with the neutral rate and
    public consumption and investment held on their baseline paths. Computed at the peak, and shown beside the responses the
    paper publishes (its Figures 12 and 13) with no pass mark: the paper's come from the bank's internal data, the public
    workfile replaces about twenty series with simulated ones, and a third of the estimated equations here take coefficients
    to the two decimals the appendix prints (decision 88, part 3). Asserted: what is held is held, and every path is a number."""
    from mutatis.quantities.expressions import evaluate_quantity

    result, problem = estimated
    scenario = problem.system.scenarios["cash_rate_rise"]
    peak = {name: jnp.asarray(np.reshape([result.summary["parameters"][label]["peak"] for label in runs._element_labels(name, info.axes, problem.system.sets)], info.shape))
            for name, info in problem.system.parameters.items() if info.kind != "fixed"}
    ctx = problem.context({**problem.layout.fixed, **peak})
    path = lambda which, v: np.asarray(evaluate_quantity(f"{which}(cash_rate_rise, {v})", ctx))
    gap = lambda v: path("scenario", v) - path("baseline", v)
    per_cent = lambda v: 100 * (path("scenario", v) / path("baseline", v) - 1)
    t0 = dataset.dates.index(scenario.start)

    def over_the_year(v):   # the growth over four quarters, in per cent: scenario less baseline
        before = dataset.series[v.lower()][t0 - 4:t0]
        growth = lambda x: 100 * (x / np.concatenate([before, x[:-4]]) - 1)
        return growth(path("scenario", v)) - growth(path("baseline", v))

    np.testing.assert_allclose(gap("NCR")[:4], 1.0, atol=1e-8)
    for held in ("RSTAR", "GC", "GI"):
        np.testing.assert_allclose(path("scenario", held)[:40], path("baseline", held)[:40], rtol=1e-9)
    ours = {"cash rate": gap("NCR"), "output": per_cent("Y"), "unemployment rate": gap("LUR"), "trimmed mean inflation": over_the_year("PTM"),
            "wage growth": over_the_year("PW"), "real exchange rate": per_cent("RTWI"), "consumption": per_cent("RC"),
            "dwelling investment": per_cent("ID"), "business investment": per_cent("IB"), "resource exports": per_cent("XRE"), "imports": per_cent("M")}
    paper = {**_published(DEMO / "data.yaml", "Figure 12", {"cash rate": 1, "output": 3, "unemployment rate": 5, "trimmed mean inflation": 6, "wage growth": 8, "real exchange rate": 10}),
             **_published(DEMO / "data.yaml", "Figure 13", {"consumption": 1, "dwelling investment": 3, "business investment": 5, "resource exports": 9, "imports": 11})}
    quarters = [0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 28, 36]
    print("\n   response to the cash rate held 1 point above baseline for four quarters; ours, then the paper's, at quarters " + " ".join(str(q) for q in quarters))
    for name, values in ours.items():
        assert np.all(np.isfinite(values)), name
        print(f"   {name:24s} ours  " + " ".join(f"{values[q]:7.3f}" for q in quarters))
        print(f"   {'':24s} paper " + " ".join(f"{paper[name][q]:7.3f}" for q in quarters))
        lowest, theirs = int(np.argmin(values[:40])), int(np.argmin(paper[name][:40]))
        print(f"   {'':24s} lowest: ours {values[lowest]:.3f} in quarter {lowest}; the paper's {paper[name][theirs]:.3f} in quarter {theirs}")
