"""
m2_semseg.py  —  CSE480 Milestone 2, Part C: semantic segmentation (Table 2.2).

U-Net with an ImageNet-pretrained ResNet-34 encoder (segmentation_models_pytorch) predicts the
three trimap classes (pet, background, border) for every pixel of the 256x256 images.
Pixel-wise cross-entropy, AdamW, 1-epoch warm-up + cosine schedule, bf16. The learning rate and
the epoch are chosen on VAL mean IoU; the chosen model is evaluated once on TEST.
IoU per class, mean IoU and pixel accuracy come from a pixel confusion matrix over the whole split.

Usage (repo root):
    python src/m2_semseg.py
    python src/m2_semseg.py --limit 64      # quick test (writes to cache/m2/smoke)
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_common import (SegmentData, loader, seed_everything, warmup_cosine, confusion, seg_scores,   # noqa: E402
                       n_params, size_mb, inference_ms, hardware, load_split)

LR_GRID = [1e-4, 3e-4, 1e-3]
EPOCHS, BATCH = 30, 16
CLASSES = ["pet", "background", "border"]
DEVICE = "cuda"


def build(pretrained=True):
    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, classes=3)


@torch.inference_mode()
def predict(model, data_loader, keep=False):
    """Pixel confusion matrix, mean loss, and (optionally) all predicted masks as uint8."""
    model.eval()
    conf, loss_sum, n, preds = torch.zeros(3, 3, dtype=torch.long), 0.0, 0, []
    for x, y in data_loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
        loss_sum += F.cross_entropy(out.float(), y).item() * len(y)
        n += len(y)
        pred = out.argmax(1)
        conf += confusion(pred, y)
        if keep:
            preds.append(pred.to(torch.uint8).cpu())
    return conf, loss_sum / n, (torch.cat(preds).numpy() if keep else None)


def train(lr, limit=None):
    seed_everything()
    model = build().to(DEVICE)
    train_dl = loader(SegmentData("train", True, limit), BATCH, True)
    val_dl = loader(SegmentData("val", False, limit), 32, False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = warmup_cosine(opt, len(train_dl), EPOCHS * len(train_dl))
    history, best, t0 = [], None, time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            seen += len(y)
        conf, val_loss, _ = predict(model, val_dl)
        iou, miou, pix = seg_scores(conf)
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "val_loss": val_loss, "val_miou": miou,
                        "val_pixel_acc": pix, **{f"val_iou_{c}": v for c, v in zip(CLASSES, iou)}})
        if best is None or (miou, -val_loss) > (best["val_miou"], -best["val_loss"]):
            best = {**history[-1], "state": copy.deepcopy(model.state_dict())}
    train_s = time.perf_counter() - t0
    model.load_state_dict(best.pop("state"))
    return model, history, best, train_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out = "cache/m2/smoke" if args.limit else "results/m2"
    ckpt = f"{out}/ckpt" if args.limit else "cache/m2/ckpt"
    os.makedirs(out, exist_ok=True)
    os.makedirs(ckpt, exist_ok=True)
    for s in ("train", "val", "test"):
        load_split(s)

    trials, history, best_key = [], [], None
    for lr in LR_GRID:
        model, hist, best, train_s = train(lr, args.limit)
        trials.append({"lr": lr, "best_epoch": best["epoch"], "val_miou": round(best["val_miou"], 4),
                       "val_loss": round(best["val_loss"], 4), "train_time_s": round(train_s, 1)})
        history += [{"lr": lr, **h} for h in hist]
        print(f"  lr={lr:g}: VAL mIoU {best['val_miou']:.4f} (epoch {best['epoch']}, {train_s:.0f} s)", flush=True)
        if best_key is None or (best["val_miou"], -best["val_loss"]) > best_key:
            best_key = (best["val_miou"], -best["val_loss"])
            torch.save(model.state_dict(), f"{ckpt}/unet.pt")
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(history).to_csv(f"{out}/history_semseg.csv", index=False)

    table = pd.DataFrame(trials)
    chosen = table.sort_values(["val_miou", "val_loss"], ascending=[False, True]).index[0]
    table["chosen"] = table.index == chosen
    model = build(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(f"{ckpt}/unet.pt"))
    for split in ("val", "test"):                                      # chosen model; TEST once
        conf, _, pred = predict(model, loader(SegmentData(split, False, args.limit), 32, False), keep=(split == "test"))
        iou, miou, pix = seg_scores(conf)
        table.loc[chosen, [f"{split}_iou_{c}" for c in CLASSES]] = [round(v, 4) for v in iou]
        table.loc[chosen, [f"{split}_miou", f"{split}_pixel_acc"]] = [round(miou, 4), round(pix, 4)]
        if split == "test":
            np.save(f"{out}/confusion_semseg_test.npy", conf.numpy())
            np.save(f"{ckpt}/semseg_test_pred.npy", pred)           # used by the Mask R-CNN comparison
    x = torch.randn(32, 3, 256, 256, device=DEVICE)
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ms = inference_ms(model, x)
    table.loc[chosen, ["params_M", "size_MB", "infer_ms_per_img_b32"]] = [round(n_params(model) / 1e6, 2),
                                                                         round(size_mb(model), 1), round(ms, 3)]
    table["hardware"] = hardware()
    table.to_csv(f"{out}/table_2_2_semseg.csv", index=False)
    print(table.drop(columns="hardware").to_string(index=False))


if __name__ == "__main__":
    main()
