"""
m2_maskrcnn.py  —  CSE480 Milestone 2, Part D: instance segmentation (Table 2.3) and the
pet-IoU comparison with the U-Net on the same TEST images.

torchvision Mask R-CNN R50-FPN (v1) with COCO weights; with pretrained weights its backbone
BatchNorm is frozen. Box and mask predictors are replaced for 2 classes (pet + background).
Targets come from the trimap: instance mask = pet pixels (border not merged), box = its tight
box, label 1. Images are the same 256x256 images as the U-Net's (min_size = max_size = 256, so
torchvision does not rescale them). Built-in multi-task loss, SGD, warm-up + cosine, fp32.
The learning rate and epoch are chosen on VAL mask AP@[.5:.95]; TEST is evaluated once.
AP: torchmetrics MeanAveragePrecision with the pycocotools backend, all detections kept.

Usage (repo root):
    python src/m2_maskrcnn.py
    python src/m2_maskrcnn.py --limit 64     # quick test (writes to cache/m2/smoke)
"""
import argparse
import copy
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_common import DetectData, has_pet, loader, seed_everything, warmup_cosine, n_params, size_mb, \
    inference_ms, hardware, load_split, confusion, seg_scores, PET, BORDER   # noqa: E402

LR_GRID = [0.005, 0.01]
EPOCHS, BATCH, EVAL_EVERY = 8, 8, 2
SCORE, MASK_P = 0.5, 0.5            # thresholds for the pet mask used in the IoU comparison (not for AP)
DEVICE = "cuda"


def build():
    """Always built from the COCO weights, so the backbone keeps its frozen BatchNorm layers
    (also when a fine-tuned checkpoint is loaded on top)."""
    model = maskrcnn_resnet50_fpn(weights="COCO_V1",
                                  trainable_backbone_layers=3, min_size=256, max_size=256)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    # mask head: 256 input channels from the RoI features, 256 hidden channels, 2 classes (background, pet)
    model.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, 2)
    return model


def collate(batch):
    return tuple(zip(*batch))


@torch.inference_mode()
def evaluate(model, data_loader, keep=False):
    """COCO box and mask AP (all detections kept) and, optionally, one pet mask per image:
    the union of detections with score >= 0.5, mask probability >= 0.5 (empty if none)."""
    model.eval()
    metric = MeanAveragePrecision(iou_type=("bbox", "segm"), backend="pycocotools")
    pets = []
    for imgs, targets in data_loader:
        outs = model([i.to(DEVICE) for i in imgs])
        preds = [{"boxes": o["boxes"].cpu(), "scores": o["scores"].cpu(), "labels": o["labels"].cpu(),
                  "masks": (o["masks"][:, 0] >= MASK_P).cpu()} for o in outs]
        gts = [{"boxes": t["boxes"], "labels": t["labels"], "masks": t["masks"].bool()} for t in targets]
        metric.update(preds, gts)
        if keep:
            for p in preds:
                sel = p["masks"][p["scores"] >= SCORE]
                pets.append(sel.any(0) if len(sel) else torch.zeros(256, 256, dtype=torch.bool))
    r = metric.compute()
    ap = {k: round(r[k].item(), 4) for k in ("bbox_map", "bbox_map_50", "segm_map", "segm_map_50")}
    return ap, (torch.stack(pets).numpy() if keep else None)


def train(lr, limit=None):
    seed_everything()
    model = build().to(DEVICE)
    train_dl = loader(DetectData("train", True, limit), BATCH, True, collate)
    val_dl = loader(DetectData("val", False, limit), BATCH, False, collate)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    sched = warmup_cosine(opt, len(train_dl), EPOCHS * len(train_dl))
    history, best, t0 = [], None, time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        loss_sum, seen = 0.0, 0
        for imgs, targets in train_dl:
            imgs = [i.to(DEVICE) for i in imgs]
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
            loss = sum(model(imgs, targets).values())              # built-in multi-task loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(imgs)
            seen += len(imgs)
        row = {"epoch": epoch, "train_loss": loss_sum / seen}
        if epoch % EVAL_EVERY == 0:
            ap, _ = evaluate(model, val_dl)
            row.update({f"val_{k}": v for k, v in ap.items()})
            if best is None or (ap["segm_map"], ap["bbox_map"]) > (best["val_segm_map"], best["val_bbox_map"]):
                best = {**row, "state": copy.deepcopy(model.state_dict())}
        history.append(row)
    train_s = time.perf_counter() - t0
    model.load_state_dict(best.pop("state"))
    return model, history, best, train_s


def iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 1.0


def shade(mask):
    """Class mask -> grey image for plotting: pet white, border grey, background black."""
    return (mask == PET) * 1.0 + (mask == BORDER) * 0.5


def compare(pred_mrcnn, out, ckpt, limit):
    """Pet IoU of Mask R-CNN vs U-Net on the same TEST images (ground truth = trimap pet),
    skipping the images with a broken (pet-free) trimap, exactly as DetectData does."""
    images, masks, _ = load_split("test")
    keep = has_pet(masks[:limit])
    images, gt3 = images[:limit][keep], masks[:limit][keep]
    gt = gt3 == PET
    unet3 = np.load(f"{ckpt}/semseg_test_pred.npy")[:limit][keep]
    unet, mr = unet3 == PET, pred_mrcnn
    _, unet_miou, _ = seg_scores(confusion(torch.from_numpy(unet3).long(), torch.from_numpy(gt3).long()))
    per = pd.DataFrame({"unet": [iou(p, g) for p, g in zip(unet, gt)], "maskrcnn": [iou(p, g) for p, g in zip(mr, gt)]})
    summary = {
        "n_images": len(gt),
        "unet_test_miou_same_images": round(unet_miou, 4),
        "unet_dataset_iou": round((unet & gt).sum() / (unet | gt).sum(), 4),
        "maskrcnn_dataset_iou": round((mr & gt).sum() / (mr | gt).sum(), 4),
        "unet_mean_iou": round(per.unet.mean(), 4), "maskrcnn_mean_iou": round(per.maskrcnn.mean(), 4),
        "unet_median_iou": round(per.unet.median(), 4), "maskrcnn_median_iou": round(per.maskrcnn.median(), 4),
        "mean_difference_maskrcnn_minus_unet": round((per.maskrcnn - per.unet).mean(), 4),
        "maskrcnn_wins_share": round((per.maskrcnn > per.unet).mean(), 4),
        "maskrcnn_empty_predictions": int((mr.sum((1, 2)) == 0).sum()),
    }
    pd.DataFrame([summary]).to_csv(f"{out}/seg_comparison.csv", index=False)
    print(pd.Series(summary).to_string())

    order = (per.unet + per.maskrcnn).sort_values().index           # worst, median, best by mean IoU
    picks = [("worst", order[0]), ("median", order[len(order) // 2]), ("best", order[-1])]
    fig, ax = plt.subplots(3, 4, figsize=(12, 9.5))
    for r, (tag, i) in enumerate(picks):
        panels = [(images[i], f"{tag} TEST case"), (shade(gt3[i]), "ground truth trimap"),
                  (shade(unet3[i]), f"U-Net, pet IoU {per.unet[i]:.2f}"),
                  (mr[i], f"Mask R-CNN pet, IoU {per.maskrcnn[i]:.2f}")]
        for c, (im, title) in enumerate(panels):
            ax[r, c].imshow(im, cmap=None if c == 0 else "gray", vmin=0, vmax=1)
            ax[r, c].set_title(title, fontsize=10)
            ax[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(f"{out}/fig_seg_comparison.png", dpi=120)
    plt.close(fig)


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
        trials.append({"lr": lr, "best_epoch": best["epoch"], **{k: v for k, v in best.items() if k.startswith("val_")},
                       "train_time_s": round(train_s, 1)})
        history += [{"lr": lr, **h} for h in hist]
        print(f"  lr={lr:g}: VAL mask AP {best['val_segm_map']:.4f} (epoch {best['epoch']}, {train_s:.0f} s)", flush=True)
        if best_key is None or (best["val_segm_map"], best["val_bbox_map"]) > best_key:
            best_key = (best["val_segm_map"], best["val_bbox_map"])
            torch.save(model.state_dict(), f"{ckpt}/maskrcnn.pt")
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(history).to_csv(f"{out}/history_maskrcnn.csv", index=False)

    table = pd.DataFrame(trials)
    chosen = table.sort_values(["val_segm_map", "val_bbox_map"], ascending=False).index[0]
    table["chosen"] = table.index == chosen
    model = build().to(DEVICE)
    model.load_state_dict(torch.load(f"{ckpt}/maskrcnn.pt"))
    test_ap, pets = evaluate(model, loader(DetectData("test", False, args.limit), BATCH, False, collate), keep=True)
    for k, v in test_ap.items():                                                     # TEST once
        table.loc[chosen, f"test_{k}"] = v
    test_data = DetectData("test", False, args.limit)
    batch = [test_data[i][0].to(DEVICE) for i in range(BATCH)]          # real images, so the heads do real work
    model.eval()
    table.loc[chosen, ["params_M", "size_MB", "infer_ms_per_img_b8"]] = [
        round(n_params(model) / 1e6, 2), round(size_mb(model), 1), round(inference_ms(model, batch), 3)]
    table["precision"] = "fp32"
    table["hardware"] = hardware()
    table.to_csv(f"{out}/table_2_3_maskrcnn.csv", index=False)
    print(table.drop(columns="hardware").to_string(index=False))
    compare(pets, out, ckpt, args.limit)


if __name__ == "__main__":
    main()
