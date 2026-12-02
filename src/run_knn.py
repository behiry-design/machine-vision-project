"""
run_knn.py  —  CSE480 Milestone 1, section 7: 1-NN and K-NN on every feature set

For every feature set:
  1. standardise with TRAIN statistics
  2. 1-NN (Euclidean) on VAL and TEST
  3. grid search on VAL: K in {3, 5, 9, 15} x distance in {euclidean, cosine}
     (ties: smaller K first, then euclidean)
  4. evaluate the chosen setting ONCE on TEST (TEST is never used for a decision)

Feature sets: color, lbp, glcm, hog, pooled_hog, all_handcrafted, backbone, bovw, all.
A set whose features/<method>/ folder does not exist yet is skipped.

Usage (from the repo root):
    python src/run_knn.py
    python src/run_knn.py --features_dir features --out_dir results/knn

Outputs in results/knn/:
    table_1_2_feature_sets.csv   features, 1-NN and tuned K-NN accuracy + macro-F1, VAL and TEST
    table_1_3_knn_grid.csv       VAL accuracy for every K and distance, chosen setting, its TEST accuracy
    chosen_settings.csv          feature_set, K, distance, val_acc  (read by the mRMR code)
    prediction_time.csv          ms per query image for each K and distance, TRAIN memory, hardware
    fig_val_acc_vs_k.png         VAL accuracy vs K for every feature set
    fig_confusion_<set>.png      TEST confusion matrix (row-normalised) of the chosen setting
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_io import load_features                                   # noqa: E402
from knn import standardize, knn_predict, accuracy, macro_f1, confusion_matrix  # noqa: E402

K_VALUES = [3, 5, 9, 15]
METRICS = ["euclidean", "cosine"]          # order also used for tie-breaking
SPLITS = ["train", "val", "test"]

# (feature set name, method folder, families inside that folder or None for all columns)
FEATURE_SETS = [
    ("color", "handcrafted", ["color"]),
    ("lbp", "handcrafted", ["lbp"]),
    ("glcm", "handcrafted", ["glcm"]),
    ("hog", "handcrafted", ["hog"]),
    ("pooled_hog", "handcrafted", ["pooled_hog"]),
    ("all_handcrafted", "handcrafted", None),
    ("backbone", "backbone", None),
    ("bovw", "bovw", None),
    ("all", "all", None),
]


def hardware_string():
    cpu = platform.processor()
    if os.path.exists("/proc/cpuinfo"):                 # Linux: processor() is often empty
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    return f"{cpu or platform.machine()} | {platform.system()} {platform.release()} | Python {platform.python_version()}"


def timed_predict(Xtr, ytr, Xq, k, metric):
    """Predictions and milliseconds per query image."""
    t0 = time.perf_counter()
    pred = knn_predict(Xtr, ytr, Xq, k=k, metric=metric)
    ms = 1000.0 * (time.perf_counter() - t0) / len(Xq)
    return pred, ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", default="features")
    ap.add_argument("--splits_dir", default=os.path.join("data", "splits"))
    ap.add_argument("--out_dir", default=os.path.join("results", "knn"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(args.splits_dir, "classes.json")) as f:
        class_names = json.load(f)
    n_classes = len(class_names)
    hw = hardware_string()
    print(f"Hardware: {hw}\n")

    # reference labels: every method must store the images in the same order
    ref = {s: load_features("handcrafted", s, features_dir=args.features_dir)[1] for s in SPLITS}

    grid_rows, chosen_rows, table2_rows, time_rows = [], [], [], []
    curves, confusions = {}, {}

    for name, method, families in FEATURE_SETS:
        if not os.path.isdir(os.path.join(args.features_dir, method)):
            print(f"[skip] {name}: features/{method}/ does not exist yet\n")
            continue

        data = {s: load_features(method, s, families, features_dir=args.features_dir) for s in SPLITS}
        for s in SPLITS:
            if not np.array_equal(data[s][1], ref[s]):
                raise ValueError(f"{name}: labels of {s} do not match handcrafted -> rows are not the same images")

        Xtr, Xva, Xte = standardize(data["train"][0], data["val"][0], data["test"][0])
        ytr, yva, yte = ref["train"], ref["val"], ref["test"]
        n_feat = Xtr.shape[1]
        train_mb = Xtr.astype(np.float32).nbytes / 2 ** 20
        print(f"=== {name}  ({n_feat} features) ===")

        # ---- 1-NN (Euclidean): no settings
        p_va, ms = timed_predict(Xtr, ytr, Xva, 1, "euclidean")
        p_te = knn_predict(Xtr, ytr, Xte, k=1, metric="euclidean")
        nn1 = {"val_acc": accuracy(yva, p_va), "val_f1": macro_f1(yva, p_va, n_classes),
               "test_acc": accuracy(yte, p_te), "test_f1": macro_f1(yte, p_te, n_classes)}
        time_rows.append({"feature_set": name, "n_features": n_feat, "K": 1, "distance": "euclidean",
                          "ms_per_query": round(ms, 4), "train_matrix_MB": round(train_mb, 2), "hardware": hw})
        print(f"  1-NN euclidean       VAL acc {nn1['val_acc']:.4f}")

        # ---- grid search on VAL
        results = []
        for k in K_VALUES:
            for metric in METRICS:
                p, ms = timed_predict(Xtr, ytr, Xva, k, metric)
                acc = accuracy(yva, p)
                results.append((k, metric, acc))
                time_rows.append({"feature_set": name, "n_features": n_feat, "K": k, "distance": metric,
                                  "ms_per_query": round(ms, 4), "train_matrix_MB": round(train_mb, 2), "hardware": hw})
                print(f"  K={k:<2d} {metric:9s}       VAL acc {acc:.4f}")
        curves[name] = results

        # ---- choose: highest VAL accuracy; ties -> smaller K, then euclidean
        best_k, best_metric, best_val = sorted(
            results, key=lambda r: (-r[2], r[0], METRICS.index(r[1])))[0]

        # ---- the chosen setting, once on TEST
        p_va = knn_predict(Xtr, ytr, Xva, k=best_k, metric=best_metric)
        p_te = knn_predict(Xtr, ytr, Xte, k=best_k, metric=best_metric)
        test_acc = accuracy(yte, p_te)
        confusions[name] = (confusion_matrix(yte, p_te, n_classes), best_k, best_metric, test_acc)
        print(f"  -> chosen K={best_k} {best_metric}: VAL {best_val:.4f}, TEST {test_acc:.4f}\n")

        for k, metric, acc in results:
            is_chosen = (k == best_k and metric == best_metric)
            grid_rows.append({"feature_set": name, "K": k, "distance": metric, "val_acc": round(acc, 4),
                              "chosen": is_chosen, "test_acc": round(test_acc, 4) if is_chosen else ""})
        chosen_rows.append({"feature_set": name, "K": best_k, "distance": best_metric,
                            "val_acc": round(best_val, 4)})
        table2_rows.append({
            "feature_set": name, "n_features": n_feat,
            "val_acc_1nn": round(nn1["val_acc"], 4), "val_f1_1nn": round(nn1["val_f1"], 4),
            "test_acc_1nn": round(nn1["test_acc"], 4), "test_f1_1nn": round(nn1["test_f1"], 4),
            "knn_K": best_k, "knn_distance": best_metric,
            "val_acc_knn": round(best_val, 4), "val_f1_knn": round(macro_f1(yva, p_va, n_classes), 4),
            "test_acc_knn": round(test_acc, 4), "test_f1_knn": round(macro_f1(yte, p_te, n_classes), 4),
        })

    if not table2_rows:
        print("No feature sets found.")
        return

    # ---- tables
    pd.DataFrame(grid_rows).to_csv(os.path.join(args.out_dir, "table_1_3_knn_grid.csv"), index=False)
    pd.DataFrame(chosen_rows).to_csv(os.path.join(args.out_dir, "chosen_settings.csv"), index=False)
    pd.DataFrame(table2_rows).to_csv(os.path.join(args.out_dir, "table_1_2_feature_sets.csv"), index=False)
    pd.DataFrame(time_rows).to_csv(os.path.join(args.out_dir, "prediction_time.csv"), index=False)

    # ---- figure: VAL accuracy vs K
    n = len(curves)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.6 * rows), squeeze=False)
    for ax, (name, results) in zip(axes.ravel(), curves.items()):
        for metric, style in zip(METRICS, ["o-", "s--"]):
            acc = [100 * a for k, m, a in results if m == metric]
            ax.plot(K_VALUES, acc, style, label=metric)
        nn1_acc = [r["val_acc_1nn"] for r in table2_rows if r["feature_set"] == name][0]
        ax.plot([1], [100 * nn1_acc], "k*", markersize=10, label="1-NN")
        ax.set_title(name)
        ax.set_xlabel("K")
        ax.set_ylabel("VAL accuracy (%)")
        ax.set_xticks([1] + K_VALUES)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig_val_acc_vs_k.png"), dpi=130)
    plt.close(fig)

    # ---- figures: confusion matrices (TEST, chosen setting, row-normalised)
    for name, (cm, k, metric, acc) in confusions.items():
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(11, 10))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n_classes))
        ax.set_yticks(range(n_classes))
        ax.set_xticklabels(class_names, rotation=90, fontsize=6)
        ax.set_yticklabels(class_names, fontsize=6)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{name}: K={k}, {metric}  (TEST accuracy {100 * acc:.1f}%)")
        fig.colorbar(im, fraction=0.046)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f"fig_confusion_{name}.png"), dpi=130)
        plt.close(fig)

    print("Table 1.2 summary:")
    print(pd.DataFrame(table2_rows)[["feature_set", "n_features", "val_acc_1nn", "val_acc_knn",
                                     "knn_K", "knn_distance", "test_acc_knn", "test_f1_knn"]].to_string(index=False))
    print(f"\nSaved tables and figures to {args.out_dir}/")


if __name__ == "__main__":
    main()
