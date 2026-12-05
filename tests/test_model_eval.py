import pickle

import numpy as np

from src.evaluate import baseline_probs, metrics, walk_forward
from src.model import P_MAX, P_MIN, DirectionModel


def toy(n=400, seed=1):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = (rng.random(n) < 0.55).astype(int)
    return X, y


def test_probabilities_bounded_and_deterministic():
    X, y = toy()
    m1 = DirectionModel(C=1.0).fit(X, y)
    m2 = DirectionModel(C=1.0).fit(X, y)
    p = m1.predict_proba_up(X)
    assert p.min() >= P_MIN and p.max() <= P_MAX
    np.testing.assert_array_equal(p, m2.predict_proba_up(X))


def test_shrink_zero_is_base_rate():
    X, y = toy()
    m = DirectionModel(C=1.0, shrink=0.0).fit(X, y)
    np.testing.assert_allclose(m.predict_proba_up(X), y.mean())


def test_single_class_training_is_safe():
    X, _ = toy(50)
    m = DirectionModel().fit(X, np.ones(50, dtype=int))
    assert np.allclose(m.predict_proba_up(X[:3]), P_MAX)  # base rate 1.0 clipped


def test_pickle_roundtrip_identical():
    X, y = toy()
    m = DirectionModel(C=0.1, shrink=0.5).fit(X, y)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(m.predict_proba_up(X), m2.predict_proba_up(X))


def test_walk_forward_trains_only_on_the_past():
    X, y = toy()
    seen = []

    class Spy(DirectionModel):
        def fit(self, X_, y_):
            seen.append(len(y_))
            return super().fit(X_, y_)

    idx, _ = walk_forward(X, y, Spy, min_train=100, step=50)
    assert seen == [100, 150, 200, 250, 300, 350]
    assert idx[0] == 100 and idx[-1] == len(y) - 1


def test_future_labels_cannot_change_earlier_predictions():
    X, y = toy()
    _, p1 = walk_forward(X, y, DirectionModel, 100, 50)
    y2, X2 = y.copy(), X.copy()
    y2[300:] = 1 - y2[300:]
    X2[300:] += 5
    _, p2 = walk_forward(X2, y2, DirectionModel, 100, 50)
    np.testing.assert_array_equal(p1[: 300 - 100], p2[: 300 - 100])


def test_baseline_uses_only_known_labels_window_and_clip():
    y = np.array([1] * 100 + [0] * 100)
    b = baseline_probs(y, [0, 10, 100, 160, 199])
    assert b[0] == 0.5   # no labels known yet
    assert b[1] == 0.95  # all UP so far, clipped
    assert b[2] == 0.95  # window y[40:100] all ones
    assert b[3] == 0.05  # window y[100:160] all zeros, clipped up to 0.05


def test_metrics_perfect_and_constant():
    y = np.array([1, 0, 1, 0])
    m = metrics(y, np.array([0.95, 0.05, 0.95, 0.05]), np.full(4, 0.5))
    assert m["accuracy"] == 1.0 and m["balanced_accuracy"] == 1.0 and m["brier"] < 0.01
    m2 = metrics(y, np.full(4, 0.5), np.full(4, 0.5))
    assert abs(m2["brier"] - 0.25) < 1e-12 and m2["brier_skill"] == 0.0
