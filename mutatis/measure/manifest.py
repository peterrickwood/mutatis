"""Data manifests: where a dataset comes from, so that data need not be stored with a model.

A manifest is a small YAML file. With one source file:

    source:
      url: https://.../replication-files.zip
      sha256: <checksum of the downloaded file>
      member: data.xlsx          # the file inside a zip; omit for a plain file
      sheet: Data                # for a spreadsheet; omit for CSV and for an EViews workfile (.wf1: every series in it)
      date_column: Date
      first_date: 1983Q1         # for a CSV file with no date column: its rows are consecutive quarters from this one
      date_column: ""            # (a date column with an empty heading)
    sample: {first: 1984Q1, last: 2019Q4}
    demean: true                 # optional: subtract each series' mean over the sample (Dynare's prefilter=1)
    values:                      # optional: single numbers, observed once (long-run observations, decision 72)
      public_demand_share: {value: 0.225, source: where the number comes from}
      mining_share: {mean_of: mining_share_series}    # a series' mean over the sample, before any demeaning
    attribution: who made the data, and on what terms

Or with several sources, each a table as statistical agencies publish them, and series computed from their columns (decision 74):

    sources:
      - url: https://www.abs.gov.au/.../5206002_Expenditure_Volume_Measures.xlsx
        sha256: <checksum>
        sheet: Data1
        header_row: Series ID    # the row naming the columns: its first cell's text, or its number counting from 1
        quarterly: mean          # for monthly or daily data: the mean, last or sum of each quarter's values
        columns: {gdp: A2304402X, consumption: A2304081W}     # a short name for each column used, and its heading
        attribution: the source's owner and terms
      - url: https://stats.bis.org/api/v1/data/WS_CBPOL/M.US+JP?format=csv
        sha256: <checksum>
        long: {key: REF_AREA, date: TIME_PERIOD, value: OBS_VALUE}   # one row per series and date (SDMX services)
        quarterly: mean
        columns: {us_rate: US, japan_rate: JP}                       # the key column's values name the series
      - url: https://.../files.zip
        sha256: <checksum>
        member: model.wf1        # an EViews workfile: its series, by name in lower case (mutatis.measure.workfile)
        columns: {cash_rate: ncr}
    series:
      gdp_growth: 100 * d(log(gdp))     # expressions in the short names (see mutatis.measure.data.evaluate_series)

Each file is pinned by its checksum: when an agency revises a file in place, loading fails, and updating the checksum (which
changes the data) is a deliberate step. `load_manifest` downloads each file once into a cache outside the repository
(~/.cache/mutatis, or $MUTATIS_CACHE), checks the checksum, and returns the dataset.
"""

import csv
import hashlib
import io
import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import yaml

from mutatis.measure.data import DataError, Dataset, evaluate_series, quarters
from mutatis.measure.workfile import read_workfile


def cache_folder() -> Path:
    return Path(os.environ.get("MUTATIS_CACHE", Path.home() / ".cache" / "mutatis"))


def fetch(url: str, sha256: str) -> Path:
    target = cache_folder() / sha256
    if target.exists():
        return target
    request = urllib.request.Request(url, headers={"User-Agent": "mutatis"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()
    found = hashlib.sha256(content).hexdigest()
    if found != sha256:
        raise DataError(f"the file at {url} has checksum {found}, not the {sha256} the manifest expects")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


def load_manifest(path: str | Path) -> Dataset:
    manifest = yaml.safe_load(Path(path).read_text())
    if "sources" in manifest:
        dataset = _assemble(manifest)
    else:
        source = manifest["source"]
        raw, name = _download(source)
        if name.lower().endswith(".wf1"):
            dataset = read_workfile(raw)
        elif name.lower().endswith((".xlsx", ".xlsm")):
            dataset = Dataset.read_excel(io.BytesIO(raw), source["sheet"], source.get("date_column", "date"))
        else:
            scratch = cache_folder() / (hashlib.sha256(raw).hexdigest() + ".csv")
            scratch.write_bytes(raw)
            dataset = Dataset.read_csv(scratch, source.get("first_date"))
    sample = manifest.get("sample", {})
    dataset = dataset.between(sample.get("first"), sample.get("last"))
    values = {name: _value(name, given, dataset) for name, given in (manifest.get("values") or {}).items()}
    dataset = dataset.demeaned() if manifest.get("demean", False) else dataset
    return dataset.with_values(values) if values else dataset


def _download(source: dict) -> tuple[bytes, str]:
    """A source's file (from the cache after the first time), and its name, which tells its format."""
    if not isinstance(source.get("sha256"), str):
        raise DataError("put the sha256 checksum in quotes: YAML reads a checksum made only of digits as a number and drops its leading zeros")
    downloaded = fetch(source["url"], source["sha256"])
    if "member" in source:
        with zipfile.ZipFile(downloaded) as archive:
            return archive.read(source["member"]), source["member"]
    return downloaded.read_bytes(), source["url"]


_SOURCE_KEYS = {"url", "sha256", "member", "sheet", "header_row", "long", "quarterly", "columns", "attribution"}


def _assemble(manifest: dict) -> Dataset:
    """Several sources, each read as a table, their named columns on common quarters, and the series computed from them."""
    columns: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for source in manifest["sources"]:
        unknown = set(source) - _SOURCE_KEYS
        if unknown:
            raise DataError(f"source {source.get('url')}: unknown key(s) {sorted(unknown)}; allowed: {sorted(_SOURCE_KEYS)}")
        raw, name = _download(source)
        if name.lower().endswith(".wf1"):
            table = read_workfile(raw)
        elif "long" in source:
            long = source["long"]
            table = Dataset.read_long(_rows(raw, name, source.get("sheet")), long["key"], long["date"], long["value"], source.get("quarterly"))
        else:
            table = Dataset.read_table(_rows(raw, name, source.get("sheet")), source.get("header_row"), source.get("quarterly"))
        for short, heading in source["columns"].items():
            if short in columns:
                raise DataError(f"two sources give a column named {short!r}")
            if str(heading) not in table.series:
                raise DataError(f"{name}: no column headed {heading!r}")
            columns[short] = (table.dates, table.series[str(heading)])
    first = min((d[0] for d, _ in columns.values()), key=_order)
    last = max((d[-1] for d, _ in columns.values()), key=_order)
    dates = quarters(first, _order(last) - _order(first) + 1)
    aligned = {}
    for short, (own, values) in columns.items():
        full = np.full(len(dates), np.nan)
        full[_order(own[0]) - _order(first):_order(own[0]) - _order(first) + len(own)] = values
        aligned[short] = full
    return Dataset(dates, {name: evaluate_series(str(text), aligned) for name, text in manifest["series"].items()})


def _order(quarter: str) -> int:
    year, q = quarter.split("Q")
    return int(year) * 4 + int(q) - 1


def _rows(raw: bytes, name: str, sheet: str | None) -> list:
    """A source file's rows: a sheet of a spreadsheet, or a CSV file."""
    if name.lower().endswith((".xlsx", ".xlsm")):
        import openpyxl

        book = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
        rows = book[sheet]
        rows.reset_dimensions()   # some agencies' files record their size as one cell (the RBA's, seen 2026-11-29)
        return [list(r) for r in rows.iter_rows(values_only=True)]
    text = raw.decode("utf-8-sig", errors="replace")
    return [row for row in csv.reader(io.StringIO(text))]


def _value(name: str, given, dataset: Dataset) -> float:
    """One entry of `values`: a number, {value: number}, or {mean_of: series} (its mean over the sample, before demeaning)."""
    if isinstance(given, (int, float)):
        return float(given)
    if isinstance(given, dict) and set(given) - {"source"} == {"value"}:
        return float(given["value"])
    if isinstance(given, dict) and set(given) - {"source"} == {"mean_of"}:
        if given["mean_of"] not in dataset.series:
            raise DataError(f"values.{name}: no series {given['mean_of']!r} to take the mean of")
        return float(np.nanmean(dataset.series[given["mean_of"]]))
    raise DataError(f"values.{name}: give a number, {{value: number}} or {{mean_of: series}} (each with an optional source)")
