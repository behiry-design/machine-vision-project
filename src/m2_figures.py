"""
m2_figures.py  —  CSE480 Milestone 2: figures and the comparison with Milestone 1.
Reads only the CSV/NumPy outputs of m2_classify.py, m2_semseg.py, m2_maskrcnn.py and Milestone 1.

Writes to results/m2/:
    fig_curves_classifiers.png   VAL accuracy and train loss per epoch, every Part A trial
    fig_curves_tuning.png        every search trial: VAL accuracy, train and VAL loss (chosen one highlighted)
    fig_curves_segmentation.png  U-Net VAL mIoU + losses, Mask R-CNN VAL mask AP + train loss, every LR
    fig_hp_search.png            VAL accuracy against each tuned hyper-parameter
    fig_confusion_<model>.png    TEST confusion matrices (classifiers, tuned model, U-Net pixels)
    fig_predictions.png          TEST images with true and predicted breed (tuned model)
    fig_accuracy_vs_cost.png     every configuration of both milestones (VAL accuracy; TEST for chosen ones)
    comparison_m1_m2.csv         Table 2.1 view: M2 models and the best Milestone 1 K-NN (params, ms/image,
                                 TEST accuracy / macro-F1, McNemar test against the K-NN)
    mcnemar_m2_pairs.csv         McNemar test between every pair of M2 classifiers

Usage (repo root):
    python src/m2_figures.py
"""
import json
import os
import sys

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_io import load_features                                  # noqa: E402
from knn import standardize, knn_predict, accuracy, macro_f1, confusion_matrix   # noqa: E402
from m2_common import load_split                                        # noqa: E402

R = "results/m2"
# resize to 224 + ImageNet normalisation per image (CPU), measured in Milestone 1; the fine-tuned networks
# need the same step, so it is added to their GPU forward time to keep the two milestones comparable
M1_BB = pd.read_csv("results/backbone/extraction_time.csv")
PREPROCESS_MS = M1_BB[M1_BB.step.str.startswith("preprocess")].ms_per_image.iloc[0]
CLASSES = json.load(open("data/splits/classes.json"))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{R}/{name}", dpi=130, bbox_inches="tight")
    plt.close(fig)


def curves():
    h = pd.read_csv(f"{R}/history_classifiers.csv")
    models = list(dict.fromkeys(h.model))
    fig, ax = plt.subplots(2, len(models), figsize=(5 * len(models), 7), squeeze=False)
    for c, m in enumerate(models):
        for lr, g in h[h.model == m].groupby("lr"):
            ax[0, c].plot(g.epoch, 100 * g.val_acc, marker=".", label=f"lr {lr:g}")
            ax[1, c].plot(g.epoch, g.train_loss, label=f"lr {lr:g} train")
            ax[1, c].plot(g.epoch, g.val_loss, ls="--", color=ax[1, c].lines[-1].get_color())
        ax[0, c].set_title(m); ax[0, c].set_ylabel("VAL accuracy (%)"); ax[0, c].legend(fontsize=8)
        ax[1, c].set_ylabel("loss (solid train, dashed VAL)"); ax[1, c].set_xlabel("epoch")
    save(fig, "fig_curves_classifiers.png")

    t = pd.read_csv(f"{R}/table_2_4_tuning.csv")
    h = pd.read_csv(f"{R}/history_tuning.csv")
    chosen = int(t.loc[t.chosen, "trial"].iloc[0])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for trial, g in h.groupby("trial"):
        style = dict(color="tab:red", lw=2, zorder=3, label=f"chosen trial {trial}") if trial == chosen else \
            dict(color="grey", lw=0.8, alpha=0.5)
        ax[0].plot(g.epoch, 100 * g.val_acc, **style)
        ax[1].plot(g.epoch, g.train_loss, **style)
        ax[2].plot(g.epoch, g.val_loss, **style)
    ax[0].set_ylabel("VAL accuracy (%)"); ax[1].set_ylabel("train loss"); ax[2].set_ylabel("VAL loss")
    for a in ax:
        a.set_xlabel("epoch"); a.legend(fontsize=8)
    fig.suptitle(f"Random search on {t.model.iloc[0]}: all {len(t)} trials")
    save(fig, "fig_curves_tuning.png")

    s, d = pd.read_csv(f"{R}/history_semseg.csv"), pd.read_csv(f"{R}/history_maskrcnn.csv")
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    for lr, g in s.groupby("lr"):
        ax[0, 0].plot(g.epoch, 100 * g.val_miou, label=f"lr {lr:g}")
        ax[1, 0].plot(g.epoch, g.train_loss, label=f"lr {lr:g}")
        ax[1, 0].plot(g.epoch, g.val_loss, ls="--", color=ax[1, 0].lines[-1].get_color())
    for lr, g in d.groupby("lr"):
        ax[1, 1].plot(g.epoch, g.train_loss, label=f"lr {lr:g}")
        g = g.dropna(subset=["val_segm_map"])                          # VAL AP every 2 epochs
        ax[0, 1].plot(g.epoch, 100 * g.val_segm_map, marker="o", label=f"lr {lr:g}")
    ax[0, 0].set_title("U-Net"); ax[0, 0].set_ylabel("VAL mean IoU (%)")
    ax[0, 1].set_title("Mask R-CNN"); ax[0, 1].set_ylabel("VAL mask AP@[.5:.95] (%)")
    ax[1, 0].set_ylabel("pixel CE (solid train, dashed VAL)"); ax[1, 1].set_ylabel("train loss (sum of heads)")
    for a in ax.ravel():
        a.set_xlabel("epoch"); a.legend(fontsize=8)
    save(fig, "fig_curves_segmentation.png")


def hp_search():
    t = pd.read_csv(f"{R}/table_2_4_tuning.csv")
    hps = ["lr", "weight_decay", "batch", "label_smoothing", "drop_path", "crop_scale", "frozen_stages"]
    fig, ax = plt.subplots(2, 4, figsize=(15, 7))
    for a, hp in zip(ax.ravel(), hps):
        a.scatter(t[hp], 100 * t.val_acc, s=25)
        a.scatter(t.loc[t.chosen, hp], 100 * t.loc[t.chosen, "val_acc"], s=90, color="tab:red", marker="*", label="chosen")
        a.set_xlabel(hp); a.set_ylabel("VAL accuracy (%)")
        if hp in ("lr", "weight_decay"):
            a.set_xscale("log")
    ax.ravel()[0].legend(fontsize=8)
    ax.ravel()[-1].axis("off")
    save(fig, "fig_hp_search.png")


def mcnemar(p, q, y):
    """Exact McNemar test: images only one of the two models gets right, compared with a fair coin."""
    a_only, b_only = int(((p == y) & (q != y)).sum()), int(((p != y) & (q == y)).sum())
    pval = binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return {"right_only_this": a_only, "right_only_other": b_only, "mcnemar_p": float(f"{pval:.3g}")}


def m1_best():
    """Best Milestone 1 K-NN: the chosen row (one per feature set) with the highest VAL accuracy."""
    g = pd.read_csv("results/knn/table_1_3_knn_grid.csv")
    return g[g.chosen].sort_values("val_acc", ascending=False).iloc[0]


def m1_predictions(y):
    """TEST predictions of the best Milestone 1 K-NN, recomputed and checked against its reported accuracy."""
    m1 = m1_best()
    xtr, ytr = load_features(m1.feature_set, "train")
    xte, _ = load_features(m1.feature_set, "test")
    a, b = standardize(xtr, xte)
    pred = knn_predict(a, ytr, b, k=int(m1.K), metric=m1.distance)
    assert round(accuracy(y, pred), 4) == m1.test_acc, "M1 K-NN does not reproduce its TEST accuracy"
    return pred


def m1_ms():
    """Milestone 1 cost per image of the chosen K-NN: feature extraction on GPU + K-NN prediction."""
    m1 = m1_best()
    extract = M1_BB[(M1_BB.step == "TOTAL per image") & (M1_BB.device == "cuda")].ms_per_image.iloc[0]
    pt = pd.read_csv("results/knn/prediction_time.csv").set_index(["feature_set", "K", "distance"]).ms_per_query
    return round(extract + pt[(m1.feature_set, m1.K, m1.distance)], 3)


def confusion_fig(cm, labels, title, name, size=(11, 10), fs=6):
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=size)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=fs); ax.set_yticklabels(labels, fontsize=fs)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.colorbar(im, fraction=0.046)
    save(fig, name)


def classifier_results():
    """Confusion matrices, prediction examples, and TEST comparison with the best M1 K-NN."""
    y = load_split("test")[2]
    tags = [f.removeprefix("test_logits_").removesuffix(".npy") for f in sorted(os.listdir(R)) if f.startswith("test_logits_")]
    preds = {t: np.load(f"{R}/test_logits_{t}.npy").argmax(1) for t in tags}

    preds["m1_knn"] = m1_predictions(y)

    t21 = pd.read_csv(f"{R}/table_2_1_classifiers.csv").set_index("model")
    rows = []
    for t, p in preds.items():
        base = t.removesuffix("_tuned")
        cost = {"params_M": round(M1_BB.n_parameters.iloc[0] / 1e6, 2), "ms_per_image": m1_ms()} if t == "m1_knn" else \
            {"params_M": t21.loc[base, "params_M"], "ms_per_image": round(PREPROCESS_MS + t21.loc[base, "infer_ms_per_img_b64"], 3)}
        rows.append({"model": t, **cost, "test_acc": round(accuracy(y, p), 4), "test_f1": round(macro_f1(y, p, 37), 4),
                     **(mcnemar(p, preds["m1_knn"], y) if t != "m1_knn" else {})})
        if t != "m1_knn":
            confusion_fig(confusion_matrix(y, p, 37), CLASSES, f"{t}: TEST accuracy {100 * accuracy(y, p):.1f}%",
                          f"fig_confusion_{t}.png")
    rows = pd.DataFrame(rows).astype({"right_only_this": "Int64", "right_only_other": "Int64"})
    rows.to_csv(f"{R}/comparison_m1_m2.csv", index=False)
    print(rows.to_string(index=False))

    names = [t for t in preds if t != "m1_knn"]                         # the M2 models against each other
    pairs = [{"a": p, "b": q, **mcnemar(preds[p], preds[q], y)} for i, p in enumerate(names) for q in names[i + 1:]]
    pd.DataFrame(pairs).to_csv(f"{R}/mcnemar_m2_pairs.csv", index=False)
    print(pd.DataFrame(pairs).to_string(index=False))

    tuned = [t for t in tags if t.endswith("_tuned")][0]
    images = load_split("test")[0]
    idx = np.random.default_rng(0).choice(len(y), 16, replace=False)
    fig, ax = plt.subplots(4, 4, figsize=(12, 13))
    for a_, i in zip(ax.ravel(), idx):
        ok = preds[tuned][i] == y[i]
        a_.imshow(images[i]); a_.axis("off")
        a_.set_title(f"true: {CLASSES[y[i]]}\npred: {CLASSES[preds[tuned][i]]}", fontsize=8,
                     color="black" if ok else "tab:red")
    fig.suptitle(f"{tuned}: 16 random TEST images (red = wrong)", y=1.01)
    save(fig, "fig_predictions.png")

    cm = np.load(f"{R}/confusion_semseg_test.npy")
    confusion_fig(cm, ["pet", "background", "border"], "U-Net: TEST pixel confusion (row-normalised)",
                  "fig_confusion_unet_pixels.png", size=(5, 4.3), fs=9)


def accuracy_vs_cost():
    """VAL accuracy of every configuration of both milestones against inference cost per image."""
    hc = pd.read_csv("results/handcrafted/extraction_time.csv").set_index("step").ms_per_image
    base = hc["resize"] + hc["preprocess"]
    bb = pd.read_csv("results/backbone/extraction_time.csv")
    bb_gpu = bb[(bb.step == "TOTAL per image") & (bb.device == "cuda")].ms_per_image.iloc[0]
    bovw = pd.read_csv("results/bovw/extraction_time.csv").set_index("step").ms_per_image["TOTAL per image"]
    extract = {f: base + hc[f] for f in ["color", "lbp", "glcm", "hog", "pooled_hog"]}
    extract.update(all_handcrafted=hc["TOTAL (all handcrafted)"], backbone=bb_gpu, bovw=bovw,
                   all=hc["TOTAL (all handcrafted)"] + bb_gpu + bovw)
    gpu_sets = {"backbone", "all"}
    pt = pd.read_csv("results/knn/prediction_time.csv").set_index(["feature_set", "K", "distance"]).ms_per_query

    pts = []                                                     # (group, cost ms, VAL acc, chosen, TEST acc)
    grid = pd.read_csv("results/knn/table_1_3_knn_grid.csv")
    for _, r in grid.iterrows():
        pts.append(("M1 K-NN, GPU features" if r.feature_set in gpu_sets else "M1 K-NN, CPU features",
                    extract[r.feature_set] + pt[(r.feature_set, r.K, r.distance)], r.val_acc, bool(r.chosen),
                    r.test_acc if r.chosen else np.nan))
    for _, r in pd.read_csv("results/knn/table_1_2_feature_sets.csv").iterrows():
        pts.append(("M1 K-NN, GPU features" if r.feature_set in gpu_sets else "M1 K-NN, CPU features",
                    extract[r.feature_set] + pt[(r.feature_set, 1, "euclidean")], r.val_acc_1nn, False, np.nan))
    for _, r in pd.read_csv("results/mrmr/table_1_4_mrmr.csv").iterrows():
        pts.append(("M1 mRMR + K-NN", extract["all"] + r.prediction_ms_per_image, r.val_acc, bool(r.chosen),
                    r.test_acc if r.chosen else np.nan))
    t21 = pd.read_csv(f"{R}/table_2_1_classifiers.csv").set_index("model")
    for _, r in pd.read_csv(f"{R}/trials_classifiers.csv").iterrows():
        chosen = r.lr == t21.loc[r.model, "chosen_lr"]
        pts.append(("M2 fine-tuned", PREPROCESS_MS + t21.loc[r.model, "infer_ms_per_img_b64"], r.val_acc, chosen,
                    t21.loc[r.model, "test_acc"] if chosen else np.nan))
    t24 = pd.read_csv(f"{R}/table_2_4_tuning.csv")
    for _, r in t24.iterrows():
        pts.append(("M2 search trials", PREPROCESS_MS + t21.loc[r.model, "infer_ms_per_img_b64"], r.val_acc, bool(r.chosen),
                    r.test_acc if r.chosen else np.nan))
    df = pd.DataFrame(pts, columns=["group", "cost_ms", "val_acc", "chosen", "test_acc"])
    df.to_csv(f"{R}/accuracy_vs_cost_points.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    style = {"M1 K-NN, CPU features": ("o", "tab:blue"), "M1 K-NN, GPU features": ("^", "tab:green"),
             "M1 mRMR + K-NN": ("D", "tab:olive"), "M2 fine-tuned": ("s", "tab:red"), "M2 search trials": ("P", "tab:purple")}
    for g, (mk, col) in style.items():
        d = df[df.group == g]
        ax.scatter(d.cost_ms, 100 * d.val_acc, marker=mk, color=col, s=22, alpha=0.55, label=f"{g} (VAL)")
        c = d[d.chosen]
        ax.scatter(c.cost_ms, 100 * c.test_acc, marker="*", color=col, s=140, edgecolor="black", linewidth=0.6)
    ax.scatter([], [], marker="*", color="white", edgecolor="black", s=140, label="chosen setting (TEST)")
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("inference cost per image (ms, log scale): preprocessing + features/network + prediction\n"
                  "(M1 GPU features fp32; M2 networks bf16, batch 64)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Accuracy vs cost, every configuration of both milestones")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    save(fig, "fig_accuracy_vs_cost.png")


if __name__ == "__main__":
    curves()
    hp_search()
    classifier_results()
    accuracy_vs_cost()
    print(f"Figures and tables written to {R}/")
