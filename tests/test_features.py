import numpy as np
import pytest

from src.features import (
    FEATURES,
    MIN_ROWS,
    InsufficientHistory,
    build_labeled,
    feature_frame,
    latest_features,
    make_labels,
)


def synth(n=80, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))) * scale
    bars = []
    for i, c in enumerate(close):
        o = c * (1 + rng.normal(0, 0.005))
        h = max(o, c) * (1 + abs(rng.normal(0, 0.004)))
        lo = min(o, c) * (1 - abs(rng.normal(0, 0.004)))
        bars.append({"date": f"2024-{1 + i // 28:02d}-{1 + i % 28:02d}", "open": o, "high": h, "low": lo,
                     "close": c, "volume": int(1e6 * (1 + rng.random()))})
    return bars


def test_spec_label_example():
    # 123 -> 125 (UP), 125 -> 121 (DOWN); last row has no label
    assert make_labels([123, 125, 121]).tolist() == [1, 0]


def test_tie_is_down():
    assert make_labels([10, 10, 11, 11]).tolist() == [0, 1, 0]


def test_features_never_use_future_rows():
    bars = synth()
    full = feature_frame(bars)
    for k in (MIN_ROWS - 1, 40, 60, len(bars) - 1):
        part = feature_frame(bars[: k + 1])
        np.testing.assert_allclose(part.iloc[-1].to_numpy(), full.iloc[k].to_numpy(), rtol=0, atol=1e-12)


def test_changing_future_does_not_change_past_features():
    bars = synth()
    altered = [dict(b) for b in bars]
    for b in altered[50:]:
        b["close"] *= 3
        b["high"] *= 3
        b["open"] *= 3
        b["low"] *= 3
    a, b = feature_frame(bars), feature_frame(altered)
    np.testing.assert_allclose(a.iloc[:50].to_numpy(), b.iloc[:50].to_numpy(), atol=1e-12, equal_nan=True)


def test_price_level_invariance():
    a = feature_frame(synth(scale=1.0))
    b = feature_frame(synth(scale=4.0))
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-9, equal_nan=True)


def test_warmup_rows_are_nan_then_defined():
    f = feature_frame(synth())
    assert f.iloc[: MIN_ROWS - 1].isna().any(axis=1).all()
    assert not f.iloc[MIN_ROWS - 1:].isna().any().any()
    assert list(f.columns) == FEATURES


def test_build_labeled_alignment():
    bars = synth()
    X, y, dates = build_labeled(bars)
    assert len(X) == len(y) == len(dates) == len(bars) - MIN_ROWS  # warm-up rows and last row dropped
    assert dates[0] == bars[MIN_ROWS - 1]["date"]
    assert dates[-1] == bars[-2]["date"]  # final row has no label
    closes = [b["close"] for b in bars]
    assert y[0] == int(closes[MIN_ROWS] > closes[MIN_ROWS - 1])


def test_latest_features_needs_history():
    with pytest.raises(InsufficientHistory):
        latest_features(synth(MIN_ROWS - 1))
    row, as_of = latest_features(synth(MIN_ROWS))
    assert row.shape == (1, len(FEATURES)) and as_of


def test_zero_volume_and_flat_bar_do_not_break_features():
    bars = synth()
    bars[30].update(volume=0)
    bars[31].update(high=bars[31]["close"], low=bars[31]["close"], open=bars[31]["close"])
    f = feature_frame(bars)
    assert np.isfinite(f.iloc[MIN_ROWS:].to_numpy()).all()
