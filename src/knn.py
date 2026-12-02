"""
knn.py  —  CSE480 Milestone 1, section 7: nearest-neighbour classifiers (NumPy only)

Functions
    standardize(X_train, *others)              z-score with TRAIN mean/std
    knn_predict(X_train, y_train, X_query, k, metric)   1-NN / K-NN
    accuracy(y_true, y_pred)
    macro_f1(y_true, y_pred, n_classes)
    confusion_matrix(y_true, y_pred, n_classes)

Example
    from knn import standardize, knn_predict
    Xtr, Xva = standardize(Xtr, Xva)
    pred = knn_predict(Xtr, ytr, Xva, k=5, metric="cosine")
"""
import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------
# Standardisation
# --------------------------------------------------------------------------
def standardize(X_train, *others):
    """Return (X_train, *others) standardised with TRAIN mean/std (std 0 -> 1)."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0                          # constant feature: leave it at 0
    out = [(X_train - mean) / std]
    for X in others:
        out.append((X - mean) / std)             # TRAIN statistics only
    return tuple(out)


# --------------------------------------------------------------------------
# Distances (vectorised: one matrix product per batch of queries)
# --------------------------------------------------------------------------
def pairwise_distances(X_query, X_train, metric="euclidean"):
    """Distance matrix of shape (n_query, n_train)."""
    if metric == "euclidean":
        # ||q - t||^2 = ||q||^2 + ||t||^2 - 2 q.t
        q2 = (X_query ** 2).sum(axis=1)[:, None]
        t2 = (X_train ** 2).sum(axis=1)[None, :]
        d2 = q2 + t2 - 2.0 * X_query @ X_train.T
        return np.sqrt(np.maximum(d2, 0.0))      # tiny negatives from rounding -> 0
    if metric == "cosine":
        # 1 - cos(q, t); a zero vector has similarity 0 with everything
        qn = np.linalg.norm(X_query, axis=1, keepdims=True)
        tn = np.linalg.norm(X_train, axis=1, keepdims=True)
        q = X_query / np.maximum(qn, EPS)
        t = X_train / np.maximum(tn, EPS)
        return 1.0 - q @ t.T
    raise ValueError(f"unknown metric: {metric}")


# --------------------------------------------------------------------------
# 1-NN / K-NN
# --------------------------------------------------------------------------
def knn_predict(X_train, y_train, X_query, k=1, metric="euclidean", batch_size=256):
    """Labels for X_query. metric: "euclidean" or "cosine" (1 - cosine similarity).
    k=1 is 1-NN. Majority vote with uniform weights; a tie between classes is broken
    by the nearest neighbour among the tied classes. Inputs are already standardised."""
    y_train = np.asarray(y_train)
    n_classes = int(y_train.max()) + 1
    preds = np.empty(len(X_query), dtype=y_train.dtype)

    for start in range(0, len(X_query), batch_size):     # loop over batches of queries
        D = pairwise_distances(X_query[start:start + batch_size], X_train, metric)
        rows = np.arange(len(D))

        if k == 1:
            preds[start:start + len(D)] = y_train[np.argmin(D, axis=1)]
            continue

        # indices of the k nearest TRAIN images, sorted from nearest to farthest
        nearest = np.argpartition(D, k - 1, axis=1)[:, :k]
        order = np.argsort(D[rows[:, None], nearest], axis=1, kind="stable")
        nearest = nearest[rows[:, None], order]
        labels = y_train[nearest]                         # (batch, k)

        # votes per class
        votes = np.zeros((len(D), n_classes), dtype=np.int64)
        np.add.at(votes, (np.repeat(rows, k), labels.ravel()), 1)

        # tie-break: among neighbours whose class has the top vote, take the nearest
        top = votes.max(axis=1, keepdims=True)
        is_top = votes[rows[:, None], labels] == top      # (batch, k) True if tied class
        first = np.argmax(is_top, axis=1)                 # first = nearest such neighbour
        preds[start:start + len(D)] = labels[rows, first]

    return preds


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true, y_pred, n_classes):
    """cm[i, j] = number of images of class i predicted as class j."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def macro_f1(y_true, y_pred, n_classes):
    """Mean F1 over all classes. A class with no predictions (precision 0/0) or
    no true images (recall 0/0) gets F1 = 0 for the undefined part."""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm).astype(np.float64)
    pred_count = cm.sum(axis=0)
    true_count = cm.sum(axis=1)
    precision = np.divide(tp, pred_count, out=np.zeros(n_classes), where=pred_count > 0)
    recall = np.divide(tp, true_count, out=np.zeros(n_classes), where=true_count > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(n_classes), where=denom > 0)
    return float(f1.mean())
