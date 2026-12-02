"""
extract_backbone.py  —  CSE480 Milestone 1, Method 2 (frozen DeiT-S features, see src/backbone.py)

Runs the frozen network once on every TRAIN, VAL and TEST image, in the row order of
data/splits/*.csv, and saves
    features/backbone/X_{split}.npy (n x 384), y_{split}.npy, ids_{split}.npy,
                      families.json, feature_dictionary.json
    results/backbone/extraction_time.csv   (ms per image on GPU and CPU, memory, hardware)
The vectors are cached: if they exist the script stops (use --force to re-extract / re-time).

Usage (repo root):
    python src/extract_backbone.py [--force] [--limit 200]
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
import backbone as bb                    # noqa: E402
from preprocessing import load_rgb       # noqa: E402

SPLITS = ("train", "val", "test")


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            return next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()        # GPU work is asynchronous: wait before reading the clock


def extract_split(df, data_dir, model, device, batch_size):
    """Features (n, 384) plus total seconds spent preprocessing and in the forward pass."""
    feats, batch, t_pre, t_fwd = [], [], 0.0, 0.0
    for k, p in enumerate(df["image_path"]):
        img = load_rgb(os.path.join(data_dir, p))            # JPEG decode: not timed
        t0 = time.perf_counter()
        batch.append(bb.preprocess(img))
        t_pre += time.perf_counter() - t0
        if len(batch) == batch_size or k == len(df) - 1:
            sync(device); t0 = time.perf_counter()
            feats.append(bb.embed(model, torch.stack(batch), device))
            sync(device); t_fwd += time.perf_counter() - t0
            batch = []
    return np.concatenate(feats), t_pre, t_fwd


def forward_ms(model, device, batch_size=32, n_batches=10):
    """Forward time per image on random input, after one untimed warm-up batch."""
    x = torch.randn(batch_size, 3, bb.INPUT_SIZE, bb.INPUT_SIZE)
    bb.embed(model, x, device)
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
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true", help="re-extract even if cached")
    ap.add_argument("--limit", type=int, default=None, help="quick test, ~limit images per split")
    args = ap.parse_args()
    if args.limit:      # quick tests go to cache/ (git-ignored), never to features/ or results/
        args.features_dir = args.results_dir = f"cache/backbone_limit{args.limit}"
    if not args.force and os.path.exists(os.path.join(args.features_dir, "X_test.npy")):
        print(f"Features already cached in {args.features_dir}/ (use --force to re-extract).")
        return
    os.makedirs(args.features_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    # Full fp32 on the GPU (TF32 off) so the features are reproducible to ~1e-5.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    model = bb.load_model(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{bb.MODEL_NAME}: {n_params:,} parameters (all frozen), device = {args.device}")
    forward_ms(model, args.device, n_batches=1)          # warm up the device before timing

    n_img, t_pre, t_fwd = {}, 0.0, 0.0
    for s in SPLITS:
        df = pd.read_csv(os.path.join(args.splits_dir, f"{s}.csv"))
        if args.limit:
            df = df.groupby("label", group_keys=False).head(max(1, args.limit // 37))
        X, tp, tf = extract_split(df, args.data_dir, model, args.device, args.batch_size)
        assert np.isfinite(X).all()
        y = df["label"].to_numpy()
        hc = f"features/handcrafted/y_{s}.npy"
        if not args.limit and os.path.exists(hc):
            assert np.array_equal(np.load(hc), y), f"{s}: rows do not line up with Method 1"
        np.save(os.path.join(args.features_dir, f"X_{s}.npy"), X)
        np.save(os.path.join(args.features_dir, f"y_{s}.npy"), y)
        np.save(os.path.join(args.features_dir, f"ids_{s}.npy"), df["image"].to_numpy().astype(str))
        print(f"  {s}: {X.shape}")
        n_img[s], t_pre, t_fwd = len(df), t_pre + tp, t_fwd + tf

    fd = bb.feature_dictionary(X.shape[1])
    with open(os.path.join(args.features_dir, "families.json"), "w") as f:
        json.dump(fd["families"], f, indent=2)
    with open(os.path.join(args.features_dir, "feature_dictionary.json"), "w") as f:
        json.dump(fd, f, indent=1)

    # ---- cost: per image, preprocessing + forward, on the GPU and on the CPU
    n = sum(n_img.values())
    pre_ms, gpu_ms = 1000 * t_pre / n, 1000 * t_fwd / n
    cpu_ms = forward_ms(model.to("cpu"), "cpu")
    gpu = torch.cuda.get_device_name(0) if args.device == "cuda" else "none"
    rows = [("preprocess (resize 224 + ImageNet norm)", "cpu", pre_ms),
            (f"forward, batch {args.batch_size}", args.device, gpu_ms),
            ("forward, batch 32", "cpu", cpu_ms),
            ("TOTAL per image", args.device, pre_ms + gpu_ms),
            ("TOTAL per image", "cpu", pre_ms + cpu_ms)]
    tdf = pd.DataFrame(rows, columns=["step", "device", "ms_per_image"]).round(3)
    tdf["n_features"] = X.shape[1]
    tdf["n_parameters"] = n_params
    tdf["memory_MB_all_splits"] = round(X.shape[1] * 4 * n / 2 ** 20, 2)
    tdf["memory_MB_train"] = round(X.shape[1] * 4 * n_img["train"] / 2 ** 20, 2)
    tdf["hardware"] = (f"CPU {cpu_name()} | GPU {gpu} | {platform.system()} | Python "
                       f"{platform.python_version()} | torch {torch.__version__}")
    tdf.to_csv(os.path.join(args.results_dir, "extraction_time.csv"), index=False)
    print(tdf.drop(columns="hardware").to_string(index=False))


if __name__ == "__main__":
    main()
