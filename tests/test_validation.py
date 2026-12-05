import math
import pathlib

import pytest

from src.validation import (
    REQUIRED_COLUMNS,
    load_csv_rows,
    normalize_bars,
    validate_bars,
)

HEADER = "date,open,high,low,close,volume\n"


def good():
    return [
        {"date": "2025-03-05", "open": 119.0, "high": 122.0, "low": 118.0, "close": 120.0, "volume": 200000000},
        {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000},
        {"date": "2025-03-07", "open": 123.0, "high": 126.0, "low": 122.0, "close": 125.0, "volume": 230000000},
    ]


def with_row1(**changes):
    bars = good()
    bars[1].update(changes)
    return bars


def test_valid_snapshot_passes():
    r = validate_bars(good())
    assert r.valid and r.errors == [] and r.n_rows == 3


def test_zero_volume_and_weekend_gap_are_valid():
    bars = good()
    bars[2]["date"] = "2025-03-10"  # Friday -> Monday gap is normal
    bars[2]["volume"] = 0
    assert validate_bars(bars).valid


def test_integral_float_volume_accepted():
    assert validate_bars(with_row1(volume=210000000.0)).valid


BAD = [
    ("close", None), ("close", math.nan), ("close", math.inf), ("close", -1.0),
    ("close", "abc"), ("open", 0), ("low", 0.0),
    ("high", 119.5),   # below open/close
    ("low", 125.0),    # above open/close
    ("volume", -5), ("volume", 1.5), ("volume", None), ("volume", True), ("volume", math.nan),
    ("date", "2025-3-06"), ("date", "03/06/2025"), ("date", "2025-02-30"), ("date", None),
    ("date", "2025-03-05"),  # duplicate of row 0
    ("date", "2025-03-04"),  # out of chronological order
]


@pytest.mark.parametrize("field,value", BAD)
def test_malformed_row_is_rejected(field, value):
    r = validate_bars(with_row1(**{field: value}))
    assert not r.valid
    assert r.errors


@pytest.mark.parametrize("bad", [[], None, "x", {}])
def test_non_list_or_empty_rejected(bad):
    assert not validate_bars(bad).valid


def test_missing_column_rejected():
    bars = good()
    del bars[0]["volume"]
    assert not validate_bars(bars).valid


def test_non_object_row_rejected():
    bars = good()
    bars[1] = "oops"
    assert not validate_bars(bars).valid


def test_extra_keys_ignored():
    bars = good()
    bars[0]["note"] = "x"
    assert validate_bars(bars).valid


def test_normalize_types_order_and_keys():
    bars = good()
    bars[0]["open"] = 119
    bars[0]["volume"] = 200000000.0
    bars[0]["note"] = "dropped"
    out = normalize_bars(bars)
    assert [b["date"] for b in out] == sorted(b["date"] for b in out)
    assert isinstance(out[0]["open"], float) and isinstance(out[0]["volume"], int)
    assert set(out[0]) == set(REQUIRED_COLUMNS)


def _write(tmp_path, text):
    p = tmp_path / "x.csv"
    p.write_text(text)
    return p


def test_load_csv_roundtrip(tmp_path):
    p = _write(tmp_path, HEADER + "2025-03-05,119,122,118,120,200000000\n2025-03-06,120,124,119,123,210000000\n")
    rows = load_csv_rows(p)
    assert len(rows) == 2 and validate_bars(rows).valid


def test_load_csv_rejects_wrong_header(tmp_path):
    p = _write(tmp_path, "date,open,high,low,close,volume,Name\n2025-03-05,1,1,1,1,1,NVDA\n")
    with pytest.raises(ValueError):
        load_csv_rows(p)


def test_empty_cell_becomes_invalid(tmp_path):
    p = _write(tmp_path, HEADER + "2025-03-05,119,122,118,,200000000\n")
    assert not validate_bars(load_csv_rows(p)).valid


def test_real_development_csv_is_valid():
    path = pathlib.Path("data/nvda.csv")
    if not path.exists():
        pytest.skip("data/nvda.csv not present (run dvc pull)")
    r = validate_bars(load_csv_rows(path))
    assert r.valid, r.errors[:5]
    assert r.n_rows >= 1000
