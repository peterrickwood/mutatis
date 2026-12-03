"""Stage 6 (slow tier): MARTIN, the Reserve Bank of Australia's macroeconometric model (Ballantyne and others 2019), written
as a specification from the paper's online appendix (demos/ballantyne_et_al2019), on the data of the bank's public workfile.
Needs network access the first time (the workfile is downloaded per the demonstration's manifest; nothing from it is stored).

Run: .venv/bin/python -m pytest -m slow -s tests/test_stage6_ballantyne_et_al2019.py

What "reproduced" means here was fixed before anything was run (decision 88):

- At the workfile's data every identity of the specification holds, to rounding error; the exceptions are listed with their
  reasons (reference/identities.csv), and the test fails if a listed one holds after all.
- For each estimated equation, the peak of the posterior under flat priors, with the likelihood computed block by block
  (every block's inputs taken from the data, as the equations were estimated), equals the coefficients the appendix prints,
  to the printed digits (reference/coefficients.csv). The exceptions are marked there and described in reference/README.md;
  the test fails if a marked one matches after all.
- The regression statistics the appendix prints are shown beside ours, with no pass mark (reference/statistics.csv).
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


def test_on_the_excerpt_a_cash_rate_rise_moves_what_its_equations_say(estimated, dataset):
    """Not the paper's experiment, which needs the whole model: a check of the scenario on the blocks written so far, from a
    date inside the data so that everything the excerpt takes from the rest of the model is fed. The cash rate is held 1 point
    above baseline for four quarters with its rule's shock adjusting, then released. With inflation and unemployment fed, the
    rule alone brings it back: the gap is 0.7 to the power of the quarters since release. The real cash rate's gap is the
    cash rate's divided by inflation over the year. Consumption falls through the real cash rate in its long-run term."""
    from mutatis.quantities.expressions import evaluate_quantity
    from mutatis.spec import edits as e
    from mutatis.spec.model import Hold, Scenario

    result, _ = estimated
    scenario = Scenario(periods=12, start="2010Q1", hold=(Hold("NCR", "cash_rate.e", add=1.0, periods=4),))
    model = e.AddScenario("cash_rate_rise", scenario).apply(load_model((DEMO / "model.yaml").read_text()))
    problem = prepare(model, dataset, route="by_block")
    peak = {name: jnp.asarray(np.reshape([result.summary["parameters"][label]["peak"] for label in runs._element_labels(name, info.axes, problem.system.sets)], info.shape))
            for name, info in problem.system.parameters.items() if info.kind != "fixed"}
    ctx = problem.context({**problem.layout.fixed, **peak})
    gap = lambda v: np.asarray(evaluate_quantity(f"scenario(cash_rate_rise, {v}) - baseline(cash_rate_rise, {v})", ctx))
    np.testing.assert_allclose(gap("NCR"), [1.0] * 4 + [0.7**k for k in range(1, 9)], atol=1e-9)
    t0, ptm = dataset.dates.index("2010Q1"), dataset.series["ptm"]
    np.testing.assert_allclose(gap("RCR"), gap("NCR") / (ptm[t0:t0 + 12] / ptm[t0 - 4:t0 + 8]), rtol=1e-9)
    spending = np.asarray(evaluate_quantity("100 * (scenario(cash_rate_rise, RC) / baseline(cash_rate_rise, RC) - 1)", ctx))
    print("\n   consumption, per cent from baseline, quarters 0 to 11:", np.round(spending, 4))
    assert spending[0] == 0.0 and np.all(spending[1:] < 0) and np.all(np.diff(spending[:6]) < 0)
    gamma = float(peak["consumption.gamma"])
    np.testing.assert_allclose(spending[1], 100 * (np.exp(gamma * 0.5 * gap("RCR")[0] / 100) - 1), rtol=1e-8)   # one quarter after: only the real rate has moved
