import hashlib
import json

from src.provenance import canonical_bars_json, data_sha256, file_sha256


def sample():
    return [
        {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 210000000},
        {"date": "2025-03-05", "open": 119.0, "high": 122.0, "low": 118.0, "close": 120.0, "volume": 200000000},
    ]


def test_matches_reference_recipe():
    bars = sample()
    ref = json.dumps(
        sorted(bars, key=lambda b: b["date"]),
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
    )
    assert data_sha256(bars) == hashlib.sha256(ref.encode("utf-8")).hexdigest()


def test_row_order_and_key_order_do_not_matter():
    a = sample()
    b = [dict(reversed(list(r.items()))) for r in reversed(sample())]
    assert data_sha256(a) == data_sha256(b)


def test_duplicate_dates_keep_received_order():
    x = {"date": "2025-03-05", "close": 1.0}
    y = {"date": "2025-03-05", "close": 2.0}
    assert json.loads(canonical_bars_json([x, y])) == [x, y]
    assert json.loads(canonical_bars_json([y, x])) == [y, x]


def test_unserializable_snapshot_returns_none():
    nan_bars = sample()
    nan_bars[0]["close"] = float("nan")
    assert data_sha256(nan_bars) is None
    none_date = sample()
    none_date[0]["date"] = None
    assert data_sha256(none_date) is None
    assert data_sha256([{"close": 1.0}]) is None


def test_hash_is_lowercase_hex64():
    h = data_sha256(sample())
    assert len(h) == 64 and h == h.lower() and int(h, 16) >= 0


def test_file_sha256(tmp_path):
    p = tmp_path / "m.bin"
    p.write_bytes(b"model-bytes")
    assert file_sha256(p) == hashlib.sha256(b"model-bytes").hexdigest()
