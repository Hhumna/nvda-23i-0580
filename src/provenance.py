"""Canonical hashing for prediction provenance (spec: data_sha256 / model_sha256)."""
from __future__ import annotations

import hashlib
import json


def canonical_bars_json(bars) -> str:
    """Reference recipe: bars sorted by date (stable), sorted keys, compact, UTF-8."""
    ordered = sorted(bars, key=lambda b: b["date"])
    return json.dumps(
        ordered,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sort_bars_canonical(bars):
    """Return bars in the canonical stable date order used for provenance."""
    return sorted(bars, key=lambda bar: bar["date"])


def data_sha256(bars) -> str | None:
    """SHA-256 of the received snapshot, or None if it cannot be serialized."""
    try:
        text = canonical_bars_json(bars)
    except (TypeError, ValueError, KeyError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file on disk (used for the serialized model artifact)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()
