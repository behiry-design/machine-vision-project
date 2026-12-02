"""
run_mrmr.py  —  CSE480 Milestone 1, section 6: mRMR feature selection on ALL

Library: mrmr-selection (mrmr_classif). Read from the installed source (0.2.8):
  relevance  = ANOVA F-statistic between each feature and the class label
  redundancy = |Pearson correlation| with each already-selected feature (floored at 0.001),
               averaged over the selected features (denominator="mean")
  score      = relevance / mean redundancy   -> a RATIO (the "FCQ" variant), greedy:
               the first pick is the feature with the highest F; then each step adds the
               feature with the best score.

Protocol: the selector is fitted on TRAIN only. For each k in {20, 50, 100} the ORIGINAL
values of the selected ALL columns are standardised with TRAIN statistics and classified
with the K-NN setting chosen for ALL in Table 1.3 (results/knn/chosen_settings.csv).
k is chosen on VAL (ties keep the smaller k). TEST accuracy is reported but never used.

Outputs in results/mrmr/:
    table_1_4_mrmr.csv       per k: VAL/TEST accuracy and macro-F1, selection time,
                             prediction time, selected features per method
    selected_features.csv    the 100 selected features in selection order (rank, name, method, family)
    fig_val_acc_vs_k.png     VAL accuracy vs k

Usage (repo root):
    python src/run_mrmr.py
"""
import json
import os
import platform
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mrmr import mrmr_classif

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_io import load_features                              # noqa: E402
from knn import standardize, knn_predict, accuracy, macro_f1       # noqa: E402

K_VALUES = [20, 50, 100]
METHODS = ["handcrafted", "backbone", "bovw"]
OUT_DIR = "results/mrmr"
N_CLASSES = 37


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    X = {s: load_features("all", s)[0] for s in ("train", "val", "test")}
    y = {s: load_features("all", s)[1] for s in ("train", "val", "test")}
    with open("features/all/feature_dictionary.json") as f:
        entries = json.load(f)["features"]
    names = [e["name"] for e in entries]
    chosen = pd.read_csv("results/knn/chosen_settings.csv").set_index("feature_set").loc["all"]
    K, metric = int(chosen["K"]), chosen["distance"]
    print(f"ALL: {X['train'].shape[1]} features; K-NN setting from Table 1.3: K={K}, {metric}")

    # ---- selection on TRAIN only, timed separately for each k
    train_df = pd.DataFrame(X["train"], columns=names)
    train_y = pd.Series(y["train"])
    selected, sel_time = {}, {}
    for k in K_VALUES:
        t0 = time.perf_counter()
        selected[k] = mrmr_classif(X=train_df, y=train_y, K=k, show_progress=False)
        sel_time[k] = time.perf_counter() - t0
        print(f"  k = {k:3d}: selected in {sel_time[k]:.1f} s")

    # ---- evaluate each k with the Table 1.3 K-NN setting on the ORIGINAL column values
    col = {n: i for i, n in enumerate(names)}
    rows = []
    for k in K_VALUES:
        idx = [col[n] for n in selected[k]]
        Xtr, Xva, Xte = standardize(X["train"][:, idx], X["val"][:, idx], X["test"][:, idx])
        t0 = time.perf_counter()
        pv = knn_predict(Xtr, y["train"], Xva, k=K, metric=metric)
        pred_ms = 1000 * (time.perf_counter() - t0) / len(Xva)
        pt = knn_predict(Xtr, y["train"], Xte, k=K, metric=metric)
        methods = [entries[i]["method"] for i in idx]
        rows.append({
            "k": k, "knn_K": K, "knn_distance": metric,
            "val_acc": round(accuracy(y["val"], pv), 4), "val_f1": round(macro_f1(y["val"], pv, N_CLASSES), 4),
            "test_acc": round(accuracy(y["test"], pt), 4), "test_f1": round(macro_f1(y["test"], pt, N_CLASSES), 4),
            "selection_s": round(sel_time[k], 2), "prediction_ms_per_image": round(pred_ms, 3),
            "memory_MB_train": round(Xtr.nbytes / 2 ** 20, 2),
            **{f"n_{m}": methods.count(m) for m in METHODS},
            "prefix_of_k100": selected[k] == selected[100][:k],
        })
    table = pd.DataFrame(rows)
    best = int(table.loc[table["val_acc"].idxmax(), "k"])        # first maximum = smaller k
    table["chosen"] = table["k"] == best
    table["package"] = f"mrmr-selection {version('mrmr-selection')}"
    table["hardware"] = f"CPU {cpu_name()} | {platform.system()} | Python {platform.python_version()}"
    table.to_csv(os.path.join(OUT_DIR, "table_1_4_mrmr.csv"), index=False)
    print(table.drop(columns=["package", "hardware"]).to_string(index=False))
    print(f"  -> chosen k = {best} (VAL only)")

    sel = pd.DataFrame([{"rank": r + 1, "name": n, "method": entries[col[n]]["method"],
                         "family": entries[col[n]]["family"], "column": col[n]}
                        for r, n in enumerate(selected[100])])
    sel.to_csv(os.path.join(OUT_DIR, "selected_features.csv"), index=False)
    print(sel.groupby("family").size().to_string())

    # ---- figure: VAL accuracy vs k, with ALL without selection for reference
    full_val = float(chosen["val_acc"])
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot(table["k"], table["val_acc"] * 100, marker="o", label=f"mRMR on ALL (K-NN K={K}, {metric})")
    ax.axhline(full_val * 100, color="grey", ls="--", lw=1, label=f"ALL, all 2712 features ({full_val:.1%})")
    ax.set_xticks(K_VALUES); ax.set_xlabel("number of selected features k")
    ax.set_ylabel("VAL accuracy (%)"); ax.set_ylim(0, 100)
    ax.set_title("mRMR: VAL accuracy vs k"); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "fig_val_acc_vs_k.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
