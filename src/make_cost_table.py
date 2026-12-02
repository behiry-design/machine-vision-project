"""
make_cost_table.py  —  CSE480 Milestone 1, Table 1.5 (cost)

Collects the timings that the other scripts measured into one table; no number is typed by hand.
    extraction : results/{handcrafted,backbone,bovw}/extraction_time.csv  (ms per image)
    mRMR       : results/mrmr/table_1_4_mrmr.csv                         (selection time per k)
    K-NN       : results/knn/prediction_time.csv                         (ms per query image, on ALL)
Writes results/table_1_5_cost.csv. Run it after all the other scripts.

Usage (repo root):
    python src/make_cost_table.py
"""
import pandas as pd


def total_row(path, device=None):
    d = pd.read_csv(path)
    d = d[d["step"].str.startswith("TOTAL")]
    return d[d["device"] == device].iloc[0] if device else d.iloc[0]


def main():
    rows = []
    hc = total_row("results/handcrafted/extraction_time.csv")
    rows.append(("extraction", "Method 1 handcrafted (2228 features)", "cpu", hc["ms_per_image"], None, None,
                 hc["memory_MB_all_splits"], hc["hardware"]))
    for dev in ("cuda", "cpu"):
        bb = total_row("results/backbone/extraction_time.csv", dev)
        rows.append(("extraction", "Method 2 DeiT-S backbone (384 features)", dev, bb["ms_per_image"], None, None,
                     bb["memory_MB_all_splits"], bb["hardware"]))
    bv = total_row("results/bovw/extraction_time.csv")
    rows.append(("extraction", "Method 3 BoVW (100 words), one-off = k-means fit", "cpu", bv["ms_per_image"],
                 bv["kmeans_fit_s_one_off"], None, bv["memory_MB_all_splits"], bv["hardware"]))

    for _, r in pd.read_csv("results/mrmr/table_1_4_mrmr.csv").iterrows():
        rows.append(("mRMR", f"k={r['k']} on ALL, then K-NN K={r['knn_K']} {r['knn_distance']}", "cpu", None,
                     r["selection_s"], r["prediction_ms_per_image"], r["memory_MB_train"], r["hardware"]))

    knn = pd.read_csv("results/knn/prediction_time.csv")
    for _, r in knn[knn["feature_set"] == "all"].iterrows():
        rows.append(("K-NN", f"K={r['K']} {r['distance']} on ALL (2712 features)", "cpu", None, None,
                     r["ms_per_query"], r["train_matrix_MB"], r["hardware"]))

    cols = ["component", "setting", "device", "extraction_ms_per_image", "one_off_s",
            "prediction_ms_per_image", "memory_MB", "hardware"]
    table = pd.DataFrame(rows, columns=cols)
    table.insert(7, "memory_scope", table["component"].map(
        {"extraction": "feature matrix, all 3 splits", "mRMR": "TRAIN matrix (selected columns)",
         "K-NN": "TRAIN matrix"}))
    table.to_csv("results/table_1_5_cost.csv", index=False)
    print(table.drop(columns="hardware").to_string(index=False))


if __name__ == "__main__":
    main()
