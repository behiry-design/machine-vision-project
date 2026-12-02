"""Unit tests for src/knn.py   —   run with:  python -m pytest -q tests/"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from knn import standardize, knn_predict, pairwise_distances, macro_f1, confusion_matrix  # noqa: E402


# ---------- vote tie: the nearest neighbour among the tied classes decides ----------
def test_tie_broken_by_nearest_tied_neighbour():
    # 1-D points; the query is at 0. Neighbours by distance: 1, 2, 3, 4
    X_train = np.array([[1.0], [2.0], [3.0], [4.0]])
    y_train = np.array([1, 0, 0, 1])
    # K=4 -> votes: class 0 = 2, class 1 = 2 (tie). Nearest of the tied is at 1 -> class 1
    assert knn_predict(X_train, y_train, np.array([[0.0]]), k=4)[0] == 1


def test_tie_ignores_nearest_neighbour_of_a_non_tied_class():
    X_train = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    y_train = np.array([2, 0, 1, 0, 1])
    # K=5 -> votes 0:2, 1:2, 2:1. Nearest overall is class 2 (not tied),
    # nearest among the tied classes is at 2 -> class 0
    assert knn_predict(X_train, y_train, np.array([[0.0]]), k=5)[0] == 0


def test_clear_majority_wins_over_nearest():
    X_train = np.array([[1.0], [2.0], [3.0]])
    y_train = np.array([1, 0, 0])
    assert knn_predict(X_train, y_train, np.array([[0.0]]), k=3)[0] == 0


# ---------- cosine and euclidean disagree ----------
def test_cosine_and_euclidean_differ():
    X_train = np.array([[1.0, 0.0],      # class 0: close in distance
                        [10.0, 10.0]])   # class 1: same direction as the query
    y_train = np.array([0, 1])
    q = np.array([[5.0, 5.0]])
    # euclidean: |q-A| = 6.40 < |q-B| = 7.07 -> class 0
    assert knn_predict(X_train, y_train, q, k=1, metric="euclidean")[0] == 0
    # cosine: q and B point the same way (distance 0) -> class 1
    assert knn_predict(X_train, y_train, q, k=1, metric="cosine")[0] == 1


def test_cosine_zero_vector_no_nan():
    D = pairwise_distances(np.zeros((1, 3)), np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]), "cosine")
    assert np.all(np.isfinite(D)) and np.allclose(D, 1.0)


# ---------- standardize uses TRAIN statistics only ----------
def test_standardize_uses_only_train_statistics():
    X_train = np.array([[0.0, 10.0], [2.0, 10.0], [4.0, 10.0]])   # col 0 mean 2, std 1.633; col 1 constant
    X_val = np.array([[100.0, 50.0]])
    tr, va = standardize(X_train, X_val)
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    assert np.allclose(va[0, 0], (100.0 - mean[0]) / std[0])      # TRAIN mean/std applied
    assert np.isclose(va[0, 1], 40.0)                             # std 0 -> 1: (50 - 10) / 1
    assert np.allclose(tr.mean(axis=0), 0)
    # changing VAL must not change the TRAIN result
    tr2, _ = standardize(X_train, X_val * 1000)
    assert np.array_equal(tr, tr2)


# ---------- 1-NN equals a brute-force loop ----------
def test_1nn_matches_brute_force():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(30, 5))
    y_train = rng.integers(0, 4, size=30)
    X_query = rng.normal(size=(10, 5))
    expected = []
    for q in X_query:
        best_d, best_y = np.inf, None
        for x, y in zip(X_train, y_train):
            d = np.sqrt(((q - x) ** 2).sum())
            if d < best_d:
                best_d, best_y = d, y
        expected.append(best_y)
    assert np.array_equal(knn_predict(X_train, y_train, X_query, k=1), expected)


def test_batches_give_same_result():
    rng = np.random.default_rng(1)
    X_train, y_train = rng.normal(size=(50, 4)), rng.integers(0, 3, size=50)
    X_query = rng.normal(size=(20, 4))
    a = knn_predict(X_train, y_train, X_query, k=5, metric="cosine", batch_size=3)
    b = knn_predict(X_train, y_train, X_query, k=5, metric="cosine", batch_size=1000)
    assert np.array_equal(a, b)


# ---------- metrics ----------
def test_macro_f1_hand_example():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    # class 0: P=1, R=0.5 -> F1 2/3 ; class 1: P=2/3, R=1 -> F1 0.8 ; class 2 never seen -> 0
    assert np.isclose(macro_f1(y_true, y_pred, 2), (2 / 3 + 0.8) / 2)
    assert np.isclose(macro_f1(y_true, y_pred, 3), (2 / 3 + 0.8 + 0) / 3)


def test_confusion_matrix_counts():
    cm = confusion_matrix(np.array([0, 0, 1]), np.array([0, 1, 1]), 2)
    assert np.array_equal(cm, [[1, 1], [0, 1]])
