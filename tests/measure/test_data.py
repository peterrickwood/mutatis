"""Datasets, transforms, calendar variables, spreadsheets, manifests, and reading the starting state from data."""

import hashlib
import zipfile

import numpy as np
import pytest

from mutatis.measure import manifest
from mutatis.measure.data import DataError, Dataset, calendar_values, quarters, transform_series


def test_transforms_are_expressions_in_x():
    x = np.array([100.0, 110.0, 121.0])
    np.testing.assert_allclose(transform_series("100 * log(x)", x), 100 * np.log(x))
    np.testing.assert_allclose(transform_series("d(log(x))", x), [np.nan, np.log(1.1), np.log(1.1)])
    np.testing.assert_allclose(transform_series("x / x(-1) - 1", x), [np.nan, 0.1, 0.1])
    np.testing.assert_array_equal(transform_series(None, x), x)
    with pytest.raises(DataError):
        transform_series("x(+1)", x)
    with pytest.raises(DataError):
        transform_series("y * 2", x)


def test_quarters_and_calendar():
    dates = quarters("2007Q3", 4)
    assert dates == ("2007Q3", "2007Q4", "2008Q1", "2008Q2")
    np.testing.assert_array_equal(calendar_values("date < 2008Q2", dates), [1, 1, 1, 0])


def test_csv_round_trip_and_sample(tmp_path):
    data = Dataset(quarters("2000Q1", 5), {"a": np.arange(5.0), "b": np.array([1.0, np.nan, 3.0, 4.0, 5.0])})
    data.write_csv(tmp_path / "d.csv")
    back = Dataset.read_csv(tmp_path / "d.csv")
    assert back.dates == data.dates
    np.testing.assert_array_equal(back.series["b"], data.series["b"])
    middle = back.between("2000Q2", "2000Q4")
    assert middle.dates == ("2000Q2", "2000Q3", "2000Q4") and list(middle.series["a"]) == [1.0, 2.0, 3.0]


def _spreadsheet(path):
    import datetime

    import openpyxl

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Data"
    sheet.append(["Date", "GDP", "RATE"])
    for i, month in enumerate([3, 6, 9, 12]):
        sheet.append([datetime.datetime(1999, month, 30 if month in (6, 9) else 31), 100.0 + i, None if i == 2 else 5.0])
    book.save(path)


def test_spreadsheet_dates_become_quarters(tmp_path):
    _spreadsheet(tmp_path / "data.xlsx")
    data = Dataset.read_excel(tmp_path / "data.xlsx", "Data", "Date")
    assert data.dates == ("1999Q1", "1999Q2", "1999Q3", "1999Q4")
    assert np.isnan(data.series["RATE"][2]) and data.series["GDP"][3] == 103.0


def test_manifest_downloads_once_checks_the_checksum_and_selects_the_sample(tmp_path, monkeypatch):
    _spreadsheet(tmp_path / "data.xlsx")
    with zipfile.ZipFile(tmp_path / "files.zip", "w") as archive:
        archive.write(tmp_path / "data.xlsx", "data.xlsx")
    checksum = hashlib.sha256((tmp_path / "files.zip").read_bytes()).hexdigest()
    monkeypatch.setenv("MUTATIS_CACHE", str(tmp_path / "cache"))
    (tmp_path / "manifest.yaml").write_text(f"""
source:
  url: {(tmp_path / 'files.zip').as_uri()}
  sha256: {checksum}
  member: data.xlsx
  sheet: Data
  date_column: Date
sample: {{first: 1999Q2, last: 1999Q3}}
""")
    data = manifest.load_manifest(tmp_path / "manifest.yaml")
    assert data.dates == ("1999Q2", "1999Q3")
    assert (tmp_path / "cache" / checksum).exists()
    (tmp_path / "manifest.yaml").write_text((tmp_path / "manifest.yaml").read_text().replace(checksum, "0" * 64))
    with pytest.raises(DataError, match="in quotes"):  # all digits: YAML would read it as a number
        manifest.load_manifest(tmp_path / "manifest.yaml")
    (tmp_path / "manifest.yaml").write_text((tmp_path / "manifest.yaml").read_text().replace("0" * 64, '"' + "1" * 63 + 'a"'))
    with pytest.raises(DataError, match="checksum"):
        manifest.load_manifest(tmp_path / "manifest.yaml")


def test_an_unnamed_date_column_and_demeaning_over_the_sample(tmp_path, monkeypatch):
    """Dynare's data sheets often leave the date column's heading empty; `prefilter=1` demeans each series over the estimation
    sample, using the values present."""
    import openpyxl

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Input"
    for row in [(None, "a", "b"), ("1999Q1", 1.0, "#N/A"), ("1999Q2", 2.0, 4.0), ("1999Q3", 3.0, 8.0), ("1999Q4", 10.0, 9.0)]:
        sheet.append(row)
    book.save(tmp_path / "data.xlsx")
    data = Dataset.read_excel(tmp_path / "data.xlsx", "Input", "")
    assert data.dates[0] == "1999Q1" and np.isnan(data.series["b"][0])
    checksum = hashlib.sha256((tmp_path / "data.xlsx").read_bytes()).hexdigest()
    monkeypatch.setenv("MUTATIS_CACHE", str(tmp_path / "cache"))
    (tmp_path / "manifest.yaml").write_text(f"""
source: {{url: {(tmp_path / 'data.xlsx').as_uri()}, sha256: "{checksum}", sheet: Input, date_column: ""}}
sample: {{first: 1999Q1, last: 1999Q3}}
demean: true
""")
    data = manifest.load_manifest(tmp_path / "manifest.yaml")
    np.testing.assert_allclose(data.series["a"], [-1.0, 0.0, 1.0])
    assert np.isnan(data.series["b"][0])
    np.testing.assert_allclose(data.series["b"][1:], [-2.0, 2.0])



def test_single_values_in_a_manifest_are_kept_out_of_demeaning(tmp_path, monkeypatch):
    """A long-run observation is one number (decision 72): given, or a series' mean over the sample, taken before demeaning."""
    import openpyxl

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Input"
    for row in [("date", "a"), ("1999Q1", 1.0), ("1999Q2", 2.0), ("1999Q3", 6.0), ("1999Q4", 10.0)]:
        sheet.append(row)
    book.save(tmp_path / "data.xlsx")
    checksum = hashlib.sha256((tmp_path / "data.xlsx").read_bytes()).hexdigest()
    monkeypatch.setenv("MUTATIS_CACHE", str(tmp_path / "cache"))
    (tmp_path / "manifest.yaml").write_text(f"""
source: {{url: {(tmp_path / 'data.xlsx').as_uri()}, sha256: "{checksum}", sheet: Input, date_column: date}}
sample: {{first: 1999Q1, last: 1999Q3}}
demean: true
values:
  a_average: {{mean_of: a, source: the sample mean of a}}
  share: {{value: 0.225, source: a published average}}
  plain: 1.5
""")
    data = manifest.load_manifest(tmp_path / "manifest.yaml")
    np.testing.assert_allclose(data.series["a"], [-2.0, -1.0, 3.0])
    for name, value in [("a_average", 3.0), ("share", 0.225), ("plain", 1.5)]:
        assert data.series[name][-1] == value and np.isnan(data.series[name][:-1]).all()
    (tmp_path / "manifest.yaml").write_text((tmp_path / "manifest.yaml").read_text().replace("mean_of: a,", "mean_of: missing,"))
    with pytest.raises(DataError, match="no series 'missing'"):
        manifest.load_manifest(tmp_path / "manifest.yaml")


def test_several_sources_as_agencies_publish_them(tmp_path, monkeypatch):
    """Decision 74: a quarterly spreadsheet with notes above the row of series identifiers, and a monthly CSV made quarterly by
    its mean; columns named for the manifest, and series computed from them across sources, on common quarters."""
    import datetime

    import openpyxl

    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Data1"
    for row in [("Gross domestic product", "Public final demand"), ("Unit", "$ Millions", "$ Millions"), ("Series Type", "Seasonally Adjusted", "Seasonally Adjusted"),
                ("Series ID", "A230", "A231"), (datetime.datetime(1999, 3, 1), 100.0, 20.0), (datetime.datetime(1999, 6, 1), 102.0, 21.0),
                (datetime.datetime(1999, 9, 1), 103.0, 22.0)]:
        sheet.append(row)
    book.save(tmp_path / "accounts.xlsx")
    (tmp_path / "rates.csv").write_text("Title,Cash rate\nSeries ID,FIRM\n01-Mar-1999,4.0\n01-Apr-1999,4.5\n01-May-1999,5.0\n01-Jun-1999,5.5\n"
                                        "01-Jul-1999,6.0\n01-Oct-1999,7.0\n")
    checksums = {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() for name in ("accounts.xlsx", "rates.csv")}
    monkeypatch.setenv("MUTATIS_CACHE", str(tmp_path / "cache"))
    text = f"""
sources:
  - url: {(tmp_path / 'accounts.xlsx').as_uri()}
    sha256: "{checksums['accounts.xlsx']}"
    sheet: Data1
    header_row: Series ID
    columns: {{gdp: A230, public: A231}}
  - url: {(tmp_path / 'rates.csv').as_uri()}
    sha256: "{checksums['rates.csv']}"
    header_row: Series ID
    quarterly: mean
    columns: {{cash: FIRM}}
series:
  gdp_growth: 100 * d(log(gdp))
  public_share: public / gdp
  real_rate: cash - 100 * d(log(gdp))
"""
    (tmp_path / "manifest.yaml").write_text(text)
    data = manifest.load_manifest(tmp_path / "manifest.yaml")
    assert data.dates == ("1999Q1", "1999Q2", "1999Q3", "1999Q4")
    np.testing.assert_allclose(data.series["gdp_growth"][1:3], 100 * np.log([102 / 100, 103 / 102]))
    assert np.isnan(data.series["gdp_growth"][0]) and np.isnan(data.series["gdp_growth"][3])
    np.testing.assert_allclose(data.series["public_share"][:3], [0.2, 21 / 102, 22 / 103])
    np.testing.assert_allclose(data.series["real_rate"][1], 5.0 - 100 * np.log(1.02))   # April to June average 5.0
    (tmp_path / "manifest.yaml").write_text(text.replace("    quarterly: mean\n", ""))
    with pytest.raises(DataError, match="several rows fall in one quarter"):
        manifest.load_manifest(tmp_path / "manifest.yaml")
    (tmp_path / "manifest.yaml").write_text(text.replace("cash: FIRM", "cash: FIRMX"))
    with pytest.raises(DataError, match="no column headed 'FIRMX'"):
        manifest.load_manifest(tmp_path / "manifest.yaml")
    (tmp_path / "manifest.yaml").write_text(text.replace("public / gdp", "public / gross"))
    with pytest.raises(DataError, match="'gross' is not one of the series"):
        manifest.load_manifest(tmp_path / "manifest.yaml")


def test_a_long_table_and_joining_a_series_that_stops_onto_one_that_starts(tmp_path, monkeypatch):
    """SDMX services give one row per series and date, unsorted, with dates such as 1998-12 (a month) or 1998-Q4; either(a, b)
    joins a series that stops onto one that starts (Germany's policy rate to 1998, the euro area's from 1999)."""
    (tmp_path / "rates.csv").write_text("FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE\nM,XM,1999-01,3.0\nM,DE,1998-12,3.3\nM,DE,1998-11,3.3\n"
                                        "M,XM,1999-02,3.0\nM,US,1998-11,5.0\nM,US,1998-12,4.75\nM,US,1999-01,4.75\nM,US,1999-02,4.75\n")
    (tmp_path / "prices.csv").write_text("REF_AREA,TIME_PERIOD,OBS_VALUE\nG7,1999-Q1,101.0\nG7,1998-Q4,100.0\n")
    sums = {n: hashlib.sha256((tmp_path / n).read_bytes()).hexdigest() for n in ("rates.csv", "prices.csv")}
    monkeypatch.setenv("MUTATIS_CACHE", str(tmp_path / "cache"))
    (tmp_path / "manifest.yaml").write_text(f"""
sources:
  - url: {(tmp_path / 'rates.csv').as_uri()}
    sha256: "{sums['rates.csv']}"
    long: {{key: REF_AREA, date: TIME_PERIOD, value: OBS_VALUE}}
    quarterly: mean
    columns: {{us: US, germany: DE, euro: XM}}
  - url: {(tmp_path / 'prices.csv').as_uri()}
    sha256: "{sums['prices.csv']}"
    long: {{key: REF_AREA, date: TIME_PERIOD, value: OBS_VALUE}}
    columns: {{g7_prices: G7}}
series:
  europe: either(germany, euro)
  average: (us + either(germany, euro)) / 2
  inflation: 100 * d(log(g7_prices))
""")
    data = manifest.load_manifest(tmp_path / "manifest.yaml")
    assert data.dates == ("1998Q4", "1999Q1")
    np.testing.assert_allclose(data.series["europe"], [3.3, 3.0])
    np.testing.assert_allclose(data.series["average"], [(4.875 + 3.3) / 2, (4.75 + 3.0) / 2])
    np.testing.assert_allclose(data.series["inflation"][1], 100 * np.log(1.01))


def _workfile(first: tuple[int, int], n_periods: int, objects: list, frequency: int = 4) -> bytes:
    """A workfile in the layout mutatis.measure.workfile describes: `objects` are (name, type code, values or None)."""
    import struct

    header = bytearray(b"New MicroTSP Workfile".ljust(196 + 26, b"\0"))
    for fmt, at, value in (("<q", 80, 196), ("<i", 114, len(objects)), ("<h", 124, frequency), ("<h", 126, first[1]), ("<i", 128, first[0]), ("<i", 140, n_periods)):
        struct.pack_into(fmt, header, at, value)
    records, blocks, at = bytearray(), bytearray(), len(header) + 70 * len(objects)
    for name, code, values in objects:
        record = bytearray(70)
        record[22:22 + len(name)] = name.encode()
        struct.pack_into("<h", record, 62, code)
        if values is not None:
            block = struct.pack("<i", len(values)).ljust(22, b"\0") + struct.pack(f"<{len(values)}d", *values)
            struct.pack_into("<i", record, 6, len(block))
            struct.pack_into("<q", record, 14, at + len(blocks))
            blocks += block
        records += record
    return bytes(header + records + blocks)


def test_series_are_read_from_an_eviews_workfile(tmp_path, monkeypatch):
    from mutatis.measure.workfile import read_workfile

    raw = _workfile((1998, 4), 3, [("RATE", 44, [1.5, 1e-37, 2.0]), ("EQ_RATE", 7, None), ("GDP", 44, [100.0, 101.0, 102.5])])
    data = read_workfile(raw)
    assert data.dates == ("1998Q4", "1999Q1", "1999Q2") and set(data.series) == {"rate", "gdp"}     # names in lower case; not the equation
    np.testing.assert_array_equal(data.series["rate"], [1.5, np.nan, 2.0])                            # 1e-37 is EViews' missing value
    np.testing.assert_array_equal(data.series["gdp"], [100.0, 101.0, 102.5])
    with pytest.raises(DataError, match="not an EViews workfile"):
        read_workfile(b"PK" + raw)
    with pytest.raises(DataError, match="only quarterly"):
        read_workfile(_workfile((1998, 4), 3, [], frequency=12))
    with pytest.raises(DataError, match="does not describe this file"):
        read_workfile(raw[:250])
    with pytest.raises(DataError, match="layout this reader does not know"):
        read_workfile(_workfile((1998, 4), 3, [("RATE", 44, [1.5, 2.0])]))                           # two numbers for three periods

    # Through a manifest: alone, and as one of several sources.
    with zipfile.ZipFile(tmp_path / "files.zip", "w") as archive:
        archive.writestr("model.wf1", raw)
    checksum = hashlib.sha256((tmp_path / "files.zip").read_bytes()).hexdigest()
    monkeypatch.setenv("MUTATIS_CACHE", str(tmp_path / "cache"))
    source = f"url: {(tmp_path / 'files.zip').as_uri()}\n  sha256: '{checksum}'\n  member: model.wf1"
    (tmp_path / "one.yaml").write_text(f"source:\n  {source}\nsample: {{first: 1999Q1}}\n")
    one = manifest.load_manifest(tmp_path / "one.yaml")
    assert one.dates == ("1999Q1", "1999Q2") and np.isnan(one.series["rate"][0]) and one.series["gdp"][1] == 102.5
    (tmp_path / "several.yaml").write_text(f"sources:\n- {source.replace(chr(10) + '  ', chr(10) + '  ')}\n  columns: {{output: gdp}}\nseries:\n  growth: 100 * d(log(output))\n")
    several = manifest.load_manifest(tmp_path / "several.yaml")
    np.testing.assert_allclose(several.series["growth"], [np.nan, 100 * np.log(1.01), 100 * np.log(102.5 / 101)])
