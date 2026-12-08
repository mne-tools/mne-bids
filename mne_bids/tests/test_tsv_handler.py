"""Test for the tsv handling functions."""

# Authors: The MNE-BIDS developers
# SPDX-License-Identifier: BSD-3-Clause

import codecs
import gzip
from collections import OrderedDict as odict

import pytest
from mne.utils import catch_logging

import mne_bids._fileio as _fileio
from mne_bids.tsv_handler import (
    _combine_rows,
    _contains_row,
    _detect_file_encoding,
    _drop,
    _from_tsv,
    _read_tsv_rows,
    _to_tsv,
    _tsv_rows_cached,
    _tsv_to_str,
)


def test_tsv_handler(tmp_path):
    """Test the TSV handling."""
    # create some dummy data
    d = odict(a=[1, 2, 3, 4], b=["five", "six", "seven", "eight"])
    assert _contains_row(d, {"a": 1, "b": "five"})
    d2 = odict(a=[5], b=["nine"])
    d = _combine_rows(d, d2)
    assert 5 in d["a"]
    d2 = odict(a=[5])
    d = _combine_rows(d, d2)
    assert "n/a" in d["b"]
    d2 = odict(a=[5], b=["ten"])
    d = _combine_rows(d, d2, drop_column="a")
    # make sure that the repeated data was dropped
    assert "nine" not in d["b"]
    print(_tsv_to_str(d))

    d_path = tmp_path / "output.tsv"

    # write the data to an output tsv file
    _to_tsv(d, d_path)
    # now read it back
    d = _from_tsv(d_path)
    # test reading the file in with the incorrect number of datatypes raises
    # an Error
    with pytest.raises(ValueError):
        d = _from_tsv(d_path, dtypes=[str])
    # we can also pass just a single data type and it will be applied to all
    # columns
    d = _from_tsv(d_path, str)

    # remove any rows with 2 or 5 in them
    d = _drop(d, [2, 5], "a")
    assert 2 not in d["a"]

    # test combining data with differing numbers of columns
    d = odict(a=[1, 2], b=["three", "four"])
    d2 = odict(a=[4], b=["five"], c=[3.1415])
    # raise error if a new column is tried to be added
    with pytest.raises(KeyError):
        d = _combine_rows(d, d2)
    d2 = odict(a=[5])
    d = _combine_rows(d, d2)
    assert d["b"] == ["three", "four", "n/a"]
    assert _contains_row(d, {"a": 5})

    # test reading a single column
    _to_tsv(odict(a=[1, 2, 3, 4]), d_path)
    d = _from_tsv(d_path)
    assert d["a"] == ["1", "2", "3", "4"]

    # test an empty tsv (just headers)
    _to_tsv(odict(onset=[], duration=[], trial_type=[]), d_path)
    with pytest.warns(RuntimeWarning, match="TSV file is empty"):
        d = _from_tsv(d_path)
    d = _drop(d, "n/a", "trial_type")


def test_to_tsv_without_filelock(monkeypatch, tmp_path):
    """Ensure TSV writes succeed when filelock is unavailable."""
    data = odict(a=[1, 2], b=["five", "six"])
    tsv_path = tmp_path / "file.tsv"
    lock_path = tsv_path.parent / f"{tsv_path.name}.lock"
    refcount_path = tsv_path.parent / f"{tsv_path.name}.lock.refcount"

    monkeypatch.setattr(_fileio, "_soft_import", lambda *args, **kwargs: False)

    _to_tsv(data, tsv_path)

    assert tsv_path.exists()
    assert tsv_path.read_text().strip()
    assert not lock_path.exists()
    assert not refcount_path.exists()


def test_compressed_tsv(tmp_path):
    """Compressed TSV reader should get column names from sidecar JSON."""
    data = dict(onset=[0.1, 0.2], duration=[1, 2], trial_type=["a", "b"])
    tsv_path = tmp_path / "physioevents.tsv.gz"
    json_path = tmp_path / "physioevents.json"

    _to_tsv(data, tsv_path, compress=True)
    json_path.write_text(
        '{"Columns": ["onset", "duration", "trial_type"]}', encoding="utf-8"
    )
    parsed = _from_tsv(tsv_path, dtypes=[float, float, str])
    assert parsed == data

    # Errors
    json_path.unlink()
    with pytest.raises(ValueError, match="a corresponding sidecar JSON is needed"):
        _from_tsv(tsv_path)
    json_path.write_text('{"Columns": ["onset", "duration"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="physioevents.json lists 2 column names"):
        _from_tsv(tsv_path)


def test_contains_row_different_types():
    """Test that _contains_row() can handle different dtypes without warning.

    This is to check if we're successfully avoiding a FutureWarning emitted by
    NumPy, see https://github.com/mne-tools/mne-bids/pull/372
    (pytest must be configured to fail on warnings for this to work!)
    """
    data = odict(age=[20, 30, 40, "n/a"])  # string
    row = dict(age=60)  # int
    _contains_row(data, row)


@pytest.mark.parametrize(
    "payload,expected",
    [
        (b"name\tunit\nEEG\tuV\n", "utf-8"),
        ("name\tunit\nEEG\tµV\n".encode(), "utf-8"),
        (codecs.BOM_UTF8 + b"name\tunit\nEEG\tuV\n", "utf-8-sig"),
        ("name\tunit\nEEG\tµV\n".encode("utf-16"), "utf-16"),
        (b"name\tunit\nEEG\t\xb5V\n", "cp1252"),  # \xb5: µ (micro sign)
        (b"name\tunit\nEEG\t\x81\n", "latin-1"),  # \x81: undefined in cp1252
    ],
    ids=["ascii", "utf8", "utf8-bom", "utf16", "cp1252", "latin1"],
)
def test_detect_file_encoding(tmp_path, payload, expected):
    """Encoding is detected deterministically from BOM and UTF-8 validity."""
    fpath = tmp_path / "test.tsv"
    fpath.write_bytes(payload)
    assert _detect_file_encoding(fpath) == expected
    assert _from_tsv(fpath)["name"] == ["EEG"]


def test_from_tsv_latin1_logs_info(tmp_path):
    """``_from_tsv`` reads non-UTF-8 TSV files and emits a soft info message."""
    tsv = tmp_path / "channels.tsv"
    tsv.write_bytes(b"name\tunit\nEEG\t\xb5V\n")  # 'µV' in latin-1
    with catch_logging(verbose="info") as log:
        d = _from_tsv(tsv)
    assert d["unit"] == ["µV"]
    assert "non-UTF-8" in log.getvalue()


@pytest.mark.parametrize("ext", [".tsv", ".tsv.gz"])
@pytest.mark.parametrize(
    "last, expected",
    [(b"\xb5V\n", "µV"), (b"\xe9", "é")],  # cp1252 bytes; \xe9 without a newline
)
def test_from_tsv_non_utf8_past_first_chunk(tmp_path, ext, last, expected):
    """A non-UTF-8 byte after the first 64 KiB chunk still reads."""
    rows = b"EEG\tV\n" * 20_000 + b"EEG\t" + last
    tsv = tmp_path / f"channels{ext}"
    if ext == ".tsv.gz":  # compressed TSVs are headerless
        tsv.write_bytes(gzip.compress(rows))
        (tmp_path / "channels.json").write_text('{"Columns": ["name", "unit"]}')
    else:
        tsv.write_bytes(b"name\tunit\n" + rows)
    assert _from_tsv(tsv)["unit"][-1] == expected


def test_from_tsv_strips_whitespace_and_normalizes_decimal_commas(tmp_path):
    """``_from_tsv`` tolerates padded ``n/a`` cells and European decimal commas."""
    tsv = tmp_path / "events.tsv"
    tsv.write_text(
        "onset\tduration\ttrial_type\n"
        "0,5\t1,25\tstim\n"  # European decimals
        "n/a    \t  n/a\tstim\n"  # whitespace-padded n/a
        "1.0\t1\trest, eyes-open\n",  # untouched: dot decimal, comma in string
        encoding="utf-8",
    )
    d = _from_tsv(tsv)
    assert d["onset"] == ["0.5", "n/a", "1.0"]
    assert d["duration"] == ["1.25", "n/a", "1"]
    assert d["trial_type"] == ["stim", "stim", "rest, eyes-open"]


def test_drop_different_types():
    """Test that _drop() can handle different dtypes without warning.

    This is to check if we're successfully avoiding a FutureWarning emitted by
    NumPy, see https://github.com/mne-tools/mne-bids/pull/372
    (pytest must be configured to fail on warnings for this to work!)
    """
    column = "age"
    data = odict([(column, [20, 30, 40, "n/a"])])  # string
    values_to_drop = (20,)  # int

    result = _drop(data, values=values_to_drop, column=column)
    for value in values_to_drop:
        assert value not in result


def test_read_tsv_rows_cache(tmp_path):
    """Only a few tables are cached; ``cache=False`` bypasses the cache."""
    tsv = tmp_path / "participants.tsv"
    tsv.write_text("participant_id\tage\nsub-01\t29\n", encoding="utf-8")
    # The cache key holds the file bytes, so it must stay small: every
    # rewritten version of a large table would otherwise be retained
    assert _tsv_rows_cached.cache_info().maxsize == 3
    _tsv_rows_cached.cache_clear()
    rows = _read_tsv_rows(tsv, "participant_id", "sub-", cache=False)
    assert rows["01"]["age"] == 29.0
    assert _tsv_rows_cached.cache_info().currsize == 0
    _read_tsv_rows(tsv, "participant_id", "sub-")
    assert _tsv_rows_cached.cache_info().currsize == 1
    _tsv_rows_cached.cache_clear()
