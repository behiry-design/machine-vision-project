"""
extract_backbone.py  —  CSE480 Milestone 1, Method 2 (frozen pretrained ViT features)

1. Runs frozen DeiT-S (src/backbone.py) on every TRAIN, VAL and TEST image, in the row
   order of data/splits/*.csv (so rows line up with every other method).
2. Saves  features/backbone/X_{train,val,test}.npy (n x 384, float32), y_{...}.npy,
          families.json and feature_dictionary.json (same schema as Method 1)
3. Saves  results/backbone/extraction_time.csv  (ms per image: decode, preprocess,
          forward on GPU and on CPU; memory; hardware)
          results/backbone/model_info.json      (network, weights, parameters, versions)
          results/backbone/quick_1nn_val.csv    (sanity check only, NOT Table 1.2)

The vectors are cached: if the .npy files already exist the script stops, unless --force.

Usage (repo root):
    python src/extract_backbone.py
    python src/extract_backbone.py --limit 200      # quick test on a few images
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backbone as bb                                  # noqa: E402
from preprocessing import load_rgb                     # noqa: E402
from probe import standardize, one_nn_predict          # noqa: E402

SPLITS = ("train", "val", "test")
SEED = 42


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def extract_split(df, data_dir, model, device, batch_size):
    """Returns features (n, 384) and total seconds for decode, preprocess, forward."""
    t = {"decode": 0.0, "preprocess": 0.0, "forward": 0.0}
    feats, batch = [], []

    def flush():
        x = torch.stack(batch)
        sync(device); t0 = time.perf_counter()
        feats.append(bb.embed(model, x, device))
        sync(device); t["forward"] += time.perf_counter() - t0
        batch.clear()

    for k, p in enumerate(df["image_path"]):
        t0 = time.perf_counter()
        img = load_rgb(os.path.join(data_dir, p))
        t1 = time.perf_counter()
        batch.append(bb.preprocess(img))
        t2 = time.perf_counter()
        t["decode"] += t1 - t0
        t["preprocess"] += t2 - t1
        if len(batch) == batch_size:
            flush()
        if (k + 1) % 1000 == 0:
            print(f"    {k + 1}/{len(df)}")
    if batch:
        flush()
    return np.concatenate(feats).astype(np.float32), t


def time_forward(model, device, batch_size, n_batches):
    """Forward time per image on random input, after one warm-up batch."""
    x = torch.randn(batch_size, 3, bb.INPUT_SIZE, bb.INPUT_SIZE)
    bb.embed(model, x, device)                         # warm-up (not timed)
    sync(device); t0 = time.perf_counter()
    for _ in range(n_batches):
        bb.embed(model, x, device)
    sync(device)
    return 1000 * (time.perf_counter() - t0) / (batch_size * n_batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/oxford-iiit-pet")
    ap.add_argument("--splits_dir", default="data/splits")
    ap.add_argument("--features_dir", default="features/backbone")
    ap.add_argument("--results_dir", default="results/backbone")
    ap.add_argument("--handcrafted_dir", default="features/handcrafted",
                    help="used only to check that the labels line up")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="re-extract even if cached")
    args = ap.parse_args()

    if args.limit:      # quick tests go to cache/ (git-ignored), never to features/ or results/
        args.features_dir = f"cache/backbone_limit{args.limit}/features"
        args.results_dir = f"cache/backbone_limit{args.limit}/results"
    cached = all(os.path.exists(os.path.join(args.features_dir, f"X_{s}.npy")) for s in SPLITS)
    if cached and not args.force:
        print(f"Features already cached in {args.features_dir}/ (use --force to re-extract).")
        return
    os.makedirs(args.features_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # Reproducibility: fixed seed, full fp32 (no TF32), deterministic cuDNN.
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    model = bb.load_model(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_trainable == 0, "backbone must be frozen"
    print(f"{bb.MODEL_NAME}: {n_params:,} parameters (all frozen), device = {args.device}\n")
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        time_forward(model, args.device, args.batch_size, 1)   # warm up CUDA before timing

    feats, labels, ids, times, counts = {}, {}, {}, {}, {}
    for s in SPLITS:
        print(f"Extracting {s.upper()} ...")
        df = pd.read_csv(os.path.join(args.splits_dir, f"{s}.csv"))
        if args.limit:
            df = df.groupby("label", group_keys=False).head(max(1, args.limit // 37))
        feats[s], times[s] = extract_split(df, args.data_dir, model, args.device, args.batch_size)
        labels[s], ids[s], counts[s] = df["label"].to_numpy(), df["image"].to_numpy().astype(str), len(df)
        assert np.isfinite(feats[s]).all(), f"non-finite values in {s}"
        n_unique = len(np.unique(feats[s], axis=0))
        if n_unique != len(feats[s]):
            print(f"  WARNING: {len(feats[s]) - n_unique} duplicate feature rows in {s}")

        hc_y = os.path.join(args.handcrafted_dir, f"y_{s}.npy")
        if args.limit:
            pass
        elif os.path.exists(hc_y):
            assert np.array_equal(np.load(hc_y), labels[s]), f"{s}: labels differ from Method 1"
        else:
            print(f"  WARNING: {hc_y} not found, cannot check label alignment with Method 1")

    # ---- save matrices
    dim = feats["train"].shape[1]
    for s in SPLITS:
        np.save(os.path.join(args.features_dir, f"X_{s}.npy"), feats[s])
        np.save(os.path.join(args.features_dir, f"y_{s}.npy"), labels[s])
        np.save(os.path.join(args.features_dir, f"ids_{s}.npy"), ids[s])   # image names, row order
        print(f"  saved X_{s}.npy  {feats[s].shape}")
    fd = bb.feature_dictionary(dim)
    with open(os.path.join(args.features_dir, "families.json"), "w") as f:
        json.dump(fd["families"], f, indent=2)

    # ---- feature dictionary (same schema as features/handcrafted/feature_dictionary.json)
    with open(os.path.join(args.features_dir, "feature_dictionary.json"), "w") as f:
        json.dump(fd, f, indent=1)
    print(f"  saved feature_dictionary.json ({dim} features)")

    # ---- timing / memory
    n_all = sum(counts.values())
    ms = {k: 1000 * sum(times[s][k] for s in SPLITS) / n_all for k in ("decode", "preprocess", "forward")}
    cpu_threads = torch.get_num_threads()
    cpu_ms = time_forward(model.to("cpu"), "cpu", 32, 10)        # 320 images after 1 warm-up batch
    gpu = torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "none"
    hardware = (f"CPU {cpu_name()} ({os.cpu_count()} logical cores, torch uses {cpu_threads} threads) | GPU {gpu} | "
                f"{platform.system()} | Python {platform.python_version()} | torch {torch.__version__}")
    mem_mb = round(dim * 4 * n_all / 2 ** 20, 2)
    rows = [
        {"step": "decode (JPEG read, not counted below)", "device": "cpu", "ms_per_image": ms["decode"]},
        {"step": "preprocess (resize 224 + ImageNet norm)", "device": "cpu", "ms_per_image": ms["preprocess"]},
        {"step": f"forward incl. host<->device copies (batch {args.batch_size}, real images)",
         "device": args.device, "ms_per_image": ms["forward"]},
        {"step": f"forward (batch 32, 320 random inputs, {cpu_threads} threads)", "device": "cpu",
         "ms_per_image": cpu_ms},
        {"step": f"TOTAL = preprocess + forward ({args.device})", "device": args.device,
         "ms_per_image": ms["preprocess"] + ms["forward"]},
        {"step": "TOTAL = preprocess + forward (cpu)", "device": "cpu",
         "ms_per_image": ms["preprocess"] + cpu_ms},
    ]
    tdf = pd.DataFrame(rows)
    tdf["ms_per_image"] = tdf["ms_per_image"].round(3)
    tdf["n_features"] = dim
    tdf["memory_MB_all_splits"] = mem_mb
    tdf["memory_MB_train"] = round(dim * 4 * counts["train"] / 2 ** 20, 2)
    tdf["hardware"] = hardware
    tdf.to_csv(os.path.join(args.results_dir, "extraction_time.csv"), index=False)
    print("\n" + tdf.drop(columns="hardware").to_string(index=False))

    import timm
    import PIL
    info = {
        "network": "DeiT-Small, patch 16, 224x224 (12 transformer blocks, width 384, 6 heads)",
        "weights": bb.MODEL_NAME, "weights_source": "Hugging Face hub timm/" + bb.MODEL_NAME,
        "pretrained_on": "ImageNet-1k", "output": "CLS token after final LayerNorm, head removed",
        "feature_dim": dim, "n_parameters": n_params, "n_trainable_parameters": n_trainable,
        "model_size_MB_fp32": round(n_params * 4 / 2 ** 20, 2),
        "peak_gpu_memory_MB": (round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
                               if args.device.startswith("cuda") else None),
        "batch_size": args.batch_size, "precision": "fp32 (TF32 off)",
        "seed": f"{SEED} (extraction is deterministic; the seed only affects the random timing input)",
        "n_images": counts,
        "versions": {"torch": torch.__version__, "timm": timm.__version__, "numpy": np.__version__,
                     "pillow": PIL.__version__, "cuda": torch.version.cuda},
        "pretrained_cfg": {k: (list(v) if isinstance(v, tuple) else v)
                           for k, v in model.pretrained_cfg.items()},
        "hardware": hardware,
    }
    with open(os.path.join(args.results_dir, "model_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    # ---- quick sanity check: 1-NN on VAL (NOT the final Table 1.2)
    a, b = standardize(feats["train"], feats["val"])
    acc = float((one_nn_predict(a, labels["train"], b) == labels["val"]).mean())
    pd.DataFrame([{"feature_set": "backbone", "n_features": dim, "val_acc_1nn": round(acc, 4)}]).to_csv(
        os.path.join(args.results_dir, "quick_1nn_val.csv"), index=False)
    print(f"\nQuick 1-NN VAL check (sanity only): backbone {dim} features, VAL acc = {acc:.4f}")


if __name__ == "__main__":
    main()
