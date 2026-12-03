"""Series from an EViews workfile (.wf1), read from the file's bytes. Quarterly workfiles only.

The layout is the one the R package hexView documents for simple workfiles (its `readEViews`), checked on a workfile written by
EViews 10. All numbers are little-endian.

- The file starts with the text "New MicroTSP Workfile". In its header: the position of the list of objects, less 26 (8 bytes
  at 80); the number of objects (4 bytes at 114); the frequency (2 bytes at 124: 4 for quarterly); the first period's quarter
  and year (2 bytes at 126, 4 bytes at 128); the number of periods (4 bytes at 140).
- Each object has a 70-byte record: the size of its data block (4 bytes at 6), the block's position (8 bytes at 14), its name
  (32 bytes at 22, padded with zeros), and a code for what it is (2 bytes at 62: 44 for a series).
- A series' data block is 22 bytes that begin with the number of periods, then one 8-byte floating-point number per period.
  A missing value is stored as 1e-37.

Everything that is not a series (equations, the model, graphs, scalars) is skipped. Names are returned in lower case: EViews
does not distinguish case and stores names in upper case.
"""

import struct

import numpy as np

from mutatis.measure.data import DataError, Dataset, quarters

_MAGIC = b"New MicroTSP Workfile"
_RECORD, _BLOCK_HEADER, _SERIES, _QUARTERLY, _MISSING = 70, 22, 44, 4, 1e-37


def read_workfile(raw: bytes) -> Dataset:
    if not raw.startswith(_MAGIC) or len(raw) < 144:
        raise DataError("not an EViews workfile: it does not start with 'New MicroTSP Workfile'")
    (objects_at,), (n_objects,), (frequency, quarter), (year,), (n_periods,) = (struct.unpack_from(f, raw, at) for f, at in
                                                                                 (("<q", 80), ("<i", 114), ("<hh", 124), ("<i", 128), ("<i", 140)))
    if frequency != _QUARTERLY:
        raise DataError(f"the workfile's frequency code is {frequency}; only quarterly workfiles (code {_QUARTERLY}) are read")
    if not (1 <= quarter <= 4 and n_periods > 0 and n_objects >= 0 and objects_at + 26 + _RECORD * n_objects <= len(raw)):
        raise DataError("the workfile's header does not describe this file (its list of objects runs past the end, or its dates are not quarters)")
    block_size = _BLOCK_HEADER + 8 * n_periods
    series = {}
    for i in range(n_objects):
        record = objects_at + 26 + _RECORD * i
        size, at, code = struct.unpack_from("<i", raw, record + 6)[0], struct.unpack_from("<q", raw, record + 14)[0], struct.unpack_from("<h", raw, record + 62)[0]
        if code != _SERIES:
            continue
        name = raw[record + 22:record + 54].split(b"\0")[0].decode("latin-1").lower()
        if size != block_size or at <= 0 or at + block_size > len(raw) or struct.unpack_from("<i", raw, at)[0] != n_periods:
            raise DataError(f"series {name!r} in the workfile is not stored as {n_periods} numbers: a layout this reader does not know")
        values = np.array(struct.unpack_from(f"<{n_periods}d", raw, at + _BLOCK_HEADER))
        series[name] = np.where(values == _MISSING, np.nan, values)
    return Dataset(quarters(f"{year}Q{quarter}", n_periods), series)
