"""Stage 7 (slow tier): the flagship. "What does a rise in the cash rate do to output and inflation?", asked of the SVAR
(Read 2022, its first set of restrictions), the two DSGE models (Rees, Smith and Hall 2015; Gibbs, Hambur and Nodari 2018) and
MARTIN (Ballantyne and others 2019) with one scenario file and one report file (demos/cash_rate_rise), written against the
names each specification gives its own variables (decisions 96 to 100).

What is checked was fixed before anything was run (decision 96): the same two files run unchanged on every model through the
generic mechanism; the responses are printed beside the published benchmark's (the RBA Bulletin article named in
demos/cash_rate_rise/benchmark.yaml), with no pass mark, since its MARTIN and DSGE are later versions; and two of its claims
are computed and printed beside its own numbers: that holding the exchange rate at baseline removes most of MARTIN's GDP
response, and that the housing block lengthens the DSGE's.

Posteriors come from the results store at the repository's root, so only what is not there is estimated. With nothing
stored that is about four hours (the housing DSGE two hours forty, the base DSGE fifty minutes, MARTIN and the SVAR minutes);
with everything stored, about seventeen minutes of scenarios. Needs network access the first time.

Run: .venv/bin/python -m pytest -m slow -s tests/test_stage7_cash_rate_rise.py
"""

from pathlib import Path

import numpy as np
import pytest
import yaml

from mutatis.measure.manifest import fetch, load_manifest
from mutatis.spec.edits import load_edit_file
from mutatis.spec.yaml_io import load_model
from mutatis.versions import run as runs

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[1]
DEMOS, RISE, STORE = ROOT / "demos", ROOT / "demos" / "cash_rate_rise", ROOT / "results"
REPORT = tuple(yaml.safe_load((RISE / "report.yaml").read_text()))
CASH, OUTPUT, INFLATION = REPORT

# Each model: its demonstration, the edits that are part of it, how it is estimated, and its column in the benchmark's data.
MODELS = {"SVAR": ("read2022", ["edits/restriction1.yaml"], {}, "Beckers (2020)"),
          "base DSGE": ("rees_smith_hall2015", [], {"method": "mcmc", "max_seconds": 21600.0}, "DINGO"),
          "housing DSGE": ("gibbs_hambur_nodari2018", [], {"method": "mcmc", "max_seconds": 21600.0}, "DINGO"),
          "MARTIN": ("ballantyne_et_al2019", [], {"route": "by_block", "method": "peak", "n_draws": 200}, "MARTIN")}
SAME_PATH = ("SVAR", "base DSGE", "housing DSGE")   # experiment B is not run on MARTIN (decision 99)


def _attributed(name, experiment, steps=()):
    demo, edits, options, _ = MODELS[name]
    start = [e for path in edits for e in load_edit_file(DEMOS / demo / path)] + load_edit_file(RISE / experiment)
    return runs.attribute(load_model((DEMOS / demo / "model.yaml").read_text()), load_manifest(DEMOS / demo / "data.yaml"),
                          [(Path(step).stem, load_edit_file(RISE / step)) for step in steps], REPORT, store=STORE, start=start, **options)


@pytest.fixture(scope="module")
def one_quarter():
    """Experiment A on every model; on MARTIN followed by the step that holds the exchange rate at baseline."""
    return {name: _attributed(name, "one_quarter.yaml", ("exchange_rate_held.yaml",) if name == "MARTIN" else ()) for name in MODELS}


@pytest.fixture(scope="module")
def same_path():
    return {name: _attributed(name, "same_path.yaml") for name in SAME_PATH}


@pytest.fixture(scope="module")
def benchmark():
    """The article's graph data: {graph number: [(column name, values by quarter), ...]}, columns in the sheet's order."""
    import io

    import openpyxl

    source = yaml.safe_load((RISE / "benchmark.yaml").read_text())["source"]
    workbook = openpyxl.load_workbook(io.BytesIO(fetch(source["url"], source["sha256"]).read_bytes()), read_only=True, data_only=True)
    rows = [list(r) for r in workbook[source["sheet"]].iter_rows(values_only=True)]
    width = max(len(r) for r in rows)
    rows = [r + [None] * (width - len(r)) for r in rows]
    assert rows[2][0] == "Graph number" and rows[6][0] == "Data", "the sheet's third row numbers the graphs and its seventh names their columns"
    starts = [j for j in range(2, width) if rows[2][j] is not None] + [width]
    number = lambda cell: isinstance(cell, (int, float)) and not isinstance(cell, bool)
    return {int(rows[2][j]): [(rows[6][c], np.array([float(r[c]) for r in rows[7:] if number(r[c])])) for c in range(j, k) if rows[6][c] is not None]
            for j, k in zip(starts, starts[1:])}


def _median(found, quantity, version=0):
    return np.asarray(found["versions"][version]["quantities"][quantity]["median"])


def _line(label, values, quarters=(1, 2, 3, 4, 6, 8, 12, 16, 20)):
    lowest = int(np.argmin(values))
    return f"   {label:34s}" + " ".join(f"{values[q - 1]:7.3f}" for q in quarters) + f"   lowest {values[lowest]:.3f} in quarter {lowest + 1}"


def test_one_scenario_and_one_report_serve_every_model(one_quarter, same_path, benchmark):
    """Criterion parts 1 and 2. Asserted: in every model the cash rate is on the path the scenario asks for, and every
    response is a number in at least nine draws in ten. Printed: each response beside the benchmark's."""
    for name, found in one_quarter.items():
        np.testing.assert_allclose(_median(found, CASH)[0], 1.0, atol=1e-6, err_msg=name)
    for name, found in same_path.items():
        np.testing.assert_allclose(_median(found, CASH), [1.0] * 4 + [0.0] * 16, atol=1e-6, err_msg=name)
    for experiment in (one_quarter, same_path):
        for name, found in experiment.items():
            for quantity in REPORT:
                stats = found["versions"][0]["quantities"][quantity]
                assert np.all(np.isfinite(stats["median"])) and stats["draws_without_a_value"] <= 0.1 * (stats["draws"] + stats["draws_without_a_value"]), (name, quantity)
    published = {quantity: dict(benchmark[graph]) for quantity, graph in ((OUTPUT, 1), (INFLATION, 2), (CASH, 3))}
    print("\n   medians over the draws, by quarter:                 1       2       3       4       6       8      12      16      20")
    for title, quantity in (("the cash rate, in percentage points from baseline", CASH), ("GDP, in per cent from baseline", OUTPUT), ("inflation over the year, in percentage points from baseline", INFLATION)):
        print(f"\n   Experiment A (1 point up for one quarter, then each model's own rule): {title}")
        for name, found in one_quarter.items():
            print(_line(name, _median(found, quantity)))
        for column in dict.fromkeys(m[3] for m in MODELS.values()):
            print(_line(f"the article's {column}", published[quantity][column]))
        if quantity != CASH:
            print(f"   Experiment B (1 point up for four quarters, then at baseline, in every model): {title}")
            for name, found in same_path.items():
                missing = found["versions"][0]["quantities"][quantity]["draws_without_a_value"]
                print(_line(name, _median(found, quantity)) + (f"   ({missing} draws have no path)" if missing else ""))


def test_the_exchange_rate_in_martin(one_quarter, benchmark):
    """Criterion part 3, first claim, as an attribution: experiment A, then the step that holds the exchange rate at baseline
    with the cash rate on the path it took. Asserted: the step leaves the cash rate's path alone and estimates nothing again.
    Printed: the part of the lowest GDP response the step removes, beside the article's (its Graph 6, first panel)."""
    found = one_quarter["MARTIN"]
    assert [v["estimated"] for v in found["versions"]] == [True, False]
    np.testing.assert_allclose(found["steps"][0]["movement"][CASH]["median"], 0.0, atol=1e-6)
    whole, held, moved = _median(found, OUTPUT), _median(found, OUTPUT, 1), np.asarray(found["steps"][0]["movement"][OUTPUT]["median"])
    lowest = int(np.argmin(whole))
    graph = benchmark[6]
    theirs, theirs_exchange = graph[1][1], next(values for name, values in graph[1:] if name == "Exchange rate")   # the first panel is MARTIN's
    assert graph[1][0] == "Total"
    their_lowest = int(np.argmin(theirs))
    print("\n   GDP in MARTIN, per cent from baseline, by quarter:   1       2       3       4       6       8      12      16      20")
    print(_line("experiment A", whole)); print(_line("with the exchange rate held", held)); print(_line("what holding it moves", -moved))
    print(_line("the article's total", theirs)); print(_line("the article's exchange-rate part", theirs_exchange))
    print(f"   at the lowest point, the exchange rate's part: ours {moved[lowest]:.3f} of {-whole[lowest]:.3f} in quarter {lowest + 1} ({-moved[lowest] / whole[lowest]:.0%}); "
          f"the article's {-theirs_exchange[their_lowest]:.3f} of {-theirs[their_lowest]:.3f} in quarter {their_lowest + 1} ({theirs_exchange[their_lowest] / theirs[their_lowest]:.0%})")


def test_housing_and_the_length_of_the_response(same_path):
    """Criterion part 3, second claim. Printed: the GDP response of the base and the housing DSGE to the same cash-rate path
    (experiment B), and how long each takes to come back to half its lowest value."""
    print("\n   GDP, per cent from baseline, under the same cash-rate path:  1       2       3       4       6       8      12      16      20")
    for name in ("base DSGE", "housing DSGE"):
        values = _median(same_path[name], OUTPUT)
        lowest = int(np.argmin(values))
        back = next((q for q in range(lowest, len(values)) if values[q] > values[lowest] / 2), None)
        print(_line(name, values) + ("; not back to half of it in 20 quarters" if back is None else f"; back to half of it in quarter {back + 1}"))
