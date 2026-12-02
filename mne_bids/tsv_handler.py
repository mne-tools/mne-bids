"""Private functions to handle tabular data."""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

import codecs
import gzip
import io
import json
import re
from collections import OrderedDict
from copy import deepcopy
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from mne.utils import _validate_type, logger

from mne_bids._fileio import _has_text, _open_lock

# Match digit,digit not adjacent to other word chars; rewrites
# European-locale decimal commas (e.g. "0,5") to "0.5" without touching
# strings like "EEG, channel 1" or "10,000" inside non-numeric cells.
_DECIMAL_COMMA_RE = re.compile(r"(?<!\w)(\d+),(\d+)(?!\w)")


def _normalize_tsv_cell(value):
    """Strip whitespace and normalize decimal commas in a TSV cell."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if "," not in stripped:
        return stripped
    return _DECIMAL_COMMA_RE.sub(r"\1.\2", stripped)


def _detect_file_encoding(fname, chunk_size=65536, *, content=None):
    # Only the first chunk is checked (chunk_size=None checks the whole file);
    # ``content`` (bytes) is used instead of reading the file.
    fname = Path(fname)
    opener = gzip.open if fname.suffix == ".gz" else open
    with opener(fname, "rb") if content is None else io.BytesIO(content) as f:
        chunk = f.read(chunk_size)
    if chunk.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if chunk.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    decoder = codecs.getincrementaldecoder("utf-8")()
    try:
        decoder.decode(chunk, final=chunk_size is None)
        return "utf-8"
    except UnicodeDecodeError:
        # cp1252 is the usual Windows encoding (e.g. ``µV``); latin-1 decodes
        # any byte, so it is the last resort
        try:
            chunk.decode("cp1252")
            return "cp1252"
        except UnicodeDecodeError:
            return "latin-1"


def _combine_rows(data1, data2, drop_column=None):
    """Add two OrderedDict's together and optionally drop repeated data.

    Parameters
    ----------
    data1 : collections.OrderedDict
        Original OrderedDict.
    data2 : collections.OrderedDict
        New OrderedDict to be added to the original.
    drop_column : str, optional
        Name of the column to check for duplicate values in.
        Any duplicates found will be dropped from the original data array (ie.
        most recent value are kept).

    Returns
    -------
    data : collections.OrderedDict
        The new combined data.
    """
    data = deepcopy(data1)
    # next extend the values in data1 with values in data2
    for key, value in data2.items():
        data[key].extend(value)

    # Make sure that if there are any columns in data1 that didn't get new
    # data they are populated with "n/a"'s.
    for key in set(data1.keys()) - set(data2.keys()):
        data[key].extend(["n/a"] * len(next(iter(data2.values()))))

    if drop_column is None:
        return data

    # Find any repeated values and remove all but the most recent value.
    n_rows = len(data[drop_column])
    _, idxs = np.unique(data[drop_column][::-1], return_index=True)
    for key in data:
        data[key] = [data[key][n_rows - 1 - idx] for idx in idxs]

    return data


def _contains_row(data, row_data):
    """Determine whether the specified row data exists in the OrderedDict.

    Parameters
    ----------
    data : collections.OrderedDict
        OrderedDict to check.
    row_data : dict
        Dictionary with column names as keys, and values being the column value
        to match within a row.

    Returns
    -------
    bool
        True if `row_data` exists in `data`.

    Note
    ----
    This function will return True if the supplied `row_data` contains less
    columns than the number of columns in the existing data but there is still
    a match for the partial row data.

    """
    mask = None
    for key, row_value in row_data.items():
        # if any of the columns don't even exist in the keys
        # this data_value will return False
        data_value = np.array(data.get(key))

        # Cast row_value to the same dtype as data_value to avoid a NumPy
        # FutureWarning, see
        # https://github.com/mne-tools/mne-bids/pull/372
        if data_value.size > 0:
            row_value = np.array(row_value, dtype=data_value.dtype)
        column_mask = np.isin(data_value, row_value)
        mask = column_mask if mask is None else (mask & column_mask)
    return np.any(mask)


def _drop(data, values, column):
    """Remove rows from the OrderedDict.

    Parameters
    ----------
    data : collections.OrderedDict
        Data to drop values from.
    values : list
        List of values to drop. Any row containing this value in the specified
        column will be dropped.
    column : string
        Name of the column to check for the existence of `value` in.

    Returns
    -------
    new_data : collections.OrderedDict
        Copy of the original data with 0 or more rows dropped.

    """
    new_data_col = np.array(data[column])

    # Cast `values` to the same dtype as `new_data_col` to avoid a NumPy
    # FutureWarning, see
    # https://github.com/mne-tools/mne-bids/pull/372
    dtype = new_data_col.dtype
    if new_data_col.shape == (0,):
        dtype = np.array(values).dtype
    values = np.array(values, dtype=dtype)

    mask = np.isin(new_data_col, values, invert=True)
    new_data = type(data)()
    for key, column_data in data.items():
        new_data[key] = np.array(column_data)[mask].tolist()
    return new_data


def _from_tsv(fname, dtypes=None, *, content=None):
    """Read a tsv file into an OrderedDict.

    Parameters
    ----------
    fname : str
        Path to the file being loaded.
    dtypes : list, optional
        List of types to cast the values loaded as. This is specified column by
        column. Defaults to None. In this case all the data is loaded as strings.
    content : bytes | None
        The file's bytes, if already read. They are parsed instead of the file.

    Returns
    -------
    data_dict : collections.OrderedDict
        Keys are the column names, and values are the column data.
    """
    from .utils import warn  # avoid circular import

    fname = Path(fname)
    compressed = fname.suffix == ".gz"

    def _load(encoding):
        source = fname if content is None else io.StringIO(content.decode(encoding))
        return np.loadtxt(
            source, dtype=str, delimiter="\t", ndmin=2, comments=None, encoding=encoding
        )

    # parse as UTF-8 (utf-8-sig also strips a BOM) and only detect the encoding
    # of the whole file when that fails, so valid files are read once (gh-1593)
    encoding = "utf-8"
    try:
        data = _load("utf-8-sig")
    except UnicodeDecodeError:
        encoding = _detect_file_encoding(fname, chunk_size=None, content=content)
        data = _load(encoding)
    if not encoding.startswith("utf-8"):
        logger.info(f"Reading non-UTF-8 TSV as {encoding}: '{fname}'")
    # Handle empty files - data may be empty or only have a header
    if data.size == 0:
        warn(f"TSV file is empty: '{fname}'")
        return OrderedDict()

    # If data is 1-dimensional (only header), make it 2D
    data = np.atleast_2d(data)

    if compressed:
        # Compressed TSVs are headerless
        rows = data
        column_names, json_fpath = _get_column_names_from_json(fname)

        n_cols = rows.shape[1]
        if len(column_names) != n_cols:
            raise ValueError(
                f"{fname.name} has {n_cols} columns but {json_fpath} "
                f"lists {len(column_names)} column names in its 'Columns' field."
            )

    else:
        # cast to list to avoid `np.str_()` keys in dict
        column_names = data[0, :].tolist()
        rows = data[1:, :]
    data_dict = OrderedDict()
    if dtypes is None:
        dtypes = [str] * rows.shape[1]
    if not isinstance(dtypes, list | tuple):
        dtypes = [dtypes] * rows.shape[1]
    if not len(dtypes) == rows.shape[1]:
        raise ValueError(
            "dtypes length mismatch. "
            f"Provided: {len(dtypes)}, Expected: {rows.shape[1]}"
        )
    empty_cols = 0
    for i, name in enumerate(column_names):
        cells = np.array([_normalize_tsv_cell(v) for v in rows[:, i].tolist()])
        values = cells.astype(dtypes[i]).tolist()
        data_dict[name] = values
        if len(values) == 0:
            empty_cols += 1

    if empty_cols == len(column_names):
        warn(f"TSV file is empty: '{fname}'")

    return data_dict


def _get_column_names_from_json(fname, dtypes=None):
    """Read column names for gzipped TSV files from corresponding JSON."""
    fname = Path(fname)
    sidecar_json = fname.with_suffix("").with_suffix(".json")

    if not sidecar_json.exists():
        raise ValueError(
            f"To read {fname}, a corresponding sidecar JSON is needed. searched for:\n "
            f"  {sidecar_json}"
        )

    with _open_lock(sidecar_json, encoding="utf-8") as fid:
        sidecar = json.load(fid)
    column_names = sidecar["Columns"]
    _validate_type(column_names, list)
    return column_names, sidecar_json


def _to_tsv(data, fname, *, compress=False, lock=True):
    """Write an OrderedDict into a tsv file.

    Parameters
    ----------
    data : collections.OrderedDict
        Ordered dictionary containing data to be written to a tsv file.
    fname : str
        Path to the file being written.
    """
    include_header = False if compress else True

    n_rows = len(data[list(data.keys())[0]])
    output = _tsv_to_str(data, n_rows, include_header=include_header)
    output = f"{output}\n"

    if compress:
        with _open_lock(fname, "wb") as f:
            f.write(gzip.compress(output.encode("utf-8")))
    elif not _has_text(fname, output):
        with _open_lock(fname, "w", encoding="utf-8", lock=lock) as f:
            f.write(output)
    else:
        logger.debug(f"{fname} contents are unchanged. Skipping write.")


def _tsv_to_str(data, rows=5, *, include_header=True):
    """Return a string representation of the OrderedDict.

    Parameters
    ----------
    data : collections.OrderedDict
        OrderedDict to return string representation of.
    rows : int, optional
        Maximum number of rows of data to output.
    include_header : bool
        Whether to include the column names in the TSV file. For writing gzipped text
        files, this should be False

    Returns
    -------
    str
        String representation of the first `rows` lines of `data`.

    """
    col_names = list(data.keys())
    n_rows = len(data[col_names[0]])
    output = list()
    # write headings.
    if include_header:
        output.append("\t".join(col_names))

    # write column data.
    max_rows = min(n_rows, rows)
    for idx in range(max_rows):
        row_data = list(_nansafe_to_str(data[key][idx]) for key in data)
        output.append("\t".join(row_data))

    return "\n".join(output)


def _nansafe_to_str(value):
    """Convert np.nan to 'n/a, which BIDS tsv files require."""
    if isinstance(value, float | np.floating) and np.isnan(value):
        return "n/a"
    return str(value)


def _typed(col, value):
    """Convert BIDS-standard typed columns; keep everything else a string."""
    if value == "n/a":
        return None
    if col == "acq_time":
        return _parse_acq_time(value)
    if col in ("age", "height", "weight"):
        try:
            return float(value)
        except ValueError:
            return None
    return value


def _parse_tsv_rows(fname, content, key_col, prefix):
    """Parse a TSV file into typed rows keyed by ``key_col``."""
    table = _from_tsv(fname, content=content)
    if key_col not in table:
        raise ValueError(f"{fname} has no {key_col} column.")
    rows, duplicates = {}, []
    for values in zip(*table.values(), strict=True):
        row = dict(zip(table, values, strict=True))
        key = row[key_col].removeprefix(prefix)
        if key in rows:
            duplicates.append(row[key_col])
        else:
            rows[key] = {k: _typed(k, v) for k, v in row.items()}
    return rows, tuple(duplicates)


def _parse_acq_time(value):
    """Parse a BIDS ``acq_time`` string to a UTC datetime; None if invalid."""
    from .utils import _convert_dt_to_utc  # avoid circular import

    if value is None:
        return None
    s = value.strip()
    if not s or s.lower() == "nan":
        return None
    try:
        parsed = datetime.fromisoformat(
            s.replace("Z", "+00:00") if s.endswith("Z") else s
        )
    except ValueError:
        return None
    return parsed.astimezone(UTC) if parsed.tzinfo else _convert_dt_to_utc(parsed)


# Keep only the last few tables: the cache key holds the file bytes,
# so every rewritten version of a large table would otherwise be retained
_tsv_rows_cached = lru_cache(maxsize=3)(_parse_tsv_rows)


def _read_tsv_rows(fname, key_col, prefix="", *, content=None, cache=True):
    from .utils import warn  # avoid circular import

    if content is None:
        content = Path(fname).read_bytes()
    # scans.tsv files are small and read once per call: callers pass
    # cache=False so they do not evict (or bloat) the table cache
    parse = _tsv_rows_cached if cache else _parse_tsv_rows
    rows, duplicates = parse(str(fname), content, key_col, prefix)
    for dup in duplicates:
        warn(f"Duplicate {key_col} {dup!r} in {fname}; keeping the first row.")
    return rows
