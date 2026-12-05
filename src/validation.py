"""Strict validation and normalization of NVDA daily bars (spec section 4).

Any violation makes the whole snapshot unsafe: callers must abstain with
INVALID_DATA (malformed data is a data-quality issue, never "drift").
"""
from __future__ import annotations

import csv
import math
import re
import sys
from dataclasses import dataclass, field
from datetime import date

REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PRICE_FIELDS = ("open", "high", "low", "close")


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    n_rows: int = 0


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _valid_date(s) -> bool:
    if not isinstance(s, str) or not _DATE_RE.match(s):
        return False
    try:
        date.fromisoformat(s)
    except ValueError:
        return False
    return True


def _valid_volume(v) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    if not math.isfinite(v) or v < 0:
        return False
    return not (isinstance(v, float) and not v.is_integer())


def validate_bars(bars) -> ValidationResult:
    """Validate a snapshot (list of bar dicts). Never raises on bad input."""
    if not isinstance(bars, list) or len(bars) == 0:
        return ValidationResult(False, ["snapshot is empty or not a list"], 0)

    errors: list[str] = []
    seen: set[str] = set()
    prev: str | None = None

    for i, b in enumerate(bars):
        tag = f"row {i}"
        if not isinstance(b, dict):
            errors.append(f"{tag}: not an object")
            continue
        missing = [c for c in REQUIRED_COLUMNS if c not in b]
        if missing:
            errors.append(f"{tag}: missing keys {missing}")
            continue

        d = b["date"]
        if not _valid_date(d):
            errors.append(f"{tag}: invalid date {d!r}")
        else:
            if d in seen:
                errors.append(f"{tag}: duplicate date {d}")
            elif prev is not None and d < prev:
                errors.append(f"{tag}: date {d} not ascending (after {prev})")
            seen.add(d)
            prev = d if prev is None else max(prev, d)

        prices_ok = True
        for k in _PRICE_FIELDS:
            v = b[k]
            if not _is_number(v) or v <= 0:
                errors.append(f"{tag} ({d}): {k} must be a positive finite number, got {v!r}")
                prices_ok = False
        if prices_ok:
            o, h, lo, c = (float(b[k]) for k in _PRICE_FIELDS)
            if h < max(o, c, lo):
                errors.append(f"{tag} ({d}): high {h} below max(open, close, low)")
            if lo > min(o, c, h):
                errors.append(f"{tag} ({d}): low {lo} above min(open, close, high)")

        if not _valid_volume(b["volume"]):
            errors.append(f"{tag} ({d}): volume must be a non-negative integer, got {b['volume']!r}")

    return ValidationResult(not errors, errors, len(bars))


def normalize_bars(bars) -> list[dict]:
    """Return clean typed bars sorted by date. Call only on validated input."""
    out = [
        {
            "date": b["date"],
            "open": float(b["open"]),
            "high": float(b["high"]),
            "low": float(b["low"]),
            "close": float(b["close"]),
            "volume": int(b["volume"]),
        }
        for b in bars
    ]
    out.sort(key=lambda r: r["date"])
    return out


def _num(s: str):
    s = s.strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _vol(s: str):
    s = s.strip()
    if s == "":
        return None
    try:
        return int(s)
    except ValueError:
        return _num(s)


def load_csv_rows(path) -> list[dict]:
    """Read the development CSV as raw bar dicts (bad cells become None).

    The header must be exactly date,open,high,low,close,volume.
    """
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != REQUIRED_COLUMNS:
            raise ValueError(f"unexpected header {reader.fieldnames!r}, need {REQUIRED_COLUMNS}")
        rows = []
        for r in reader:
            rows.append(
                {
                    "date": (r["date"] or "").strip(),
                    "open": _num(r["open"] or ""),
                    "high": _num(r["high"] or ""),
                    "low": _num(r["low"] or ""),
                    "close": _num(r["close"] or ""),
                    "volume": _vol(r["volume"] or ""),
                }
            )
    return rows


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: python -m src.validation <csv>")
        return 2
    rows = load_csv_rows(args[0])
    res = validate_bars(rows)
    first = rows[0]["date"] if rows else None
    last = rows[-1]["date"] if rows else None
    print(f"rows={res.n_rows} valid={res.valid} first={first} last={last}")
    for e in res.errors[:10]:
        print("  ", e)
    if len(res.errors) > 10:
        print(f"   ... {len(res.errors) - 10} more errors")
    return 0 if res.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
