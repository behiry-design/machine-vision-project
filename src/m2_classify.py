"""
m2_classify.py  —  CSE480 Milestone 2: fine-tuned classifiers (Part A, Table 2.1) and the
random search on the best one (Part B, Table 2.4).

Three ImageNet-pretrained networks, all loaded with timm and given a new 37-way head:
    resnet50    resnet50.tv2_in1k               (CNN; the torchvision V2 weights)
    vit_b16     deit_base_patch16_224.fb_in1k   (transformer: ViT-B/16, ImageNet-1k weights)
    convnext_t  convnext_tiny.fb_in1k           (modern CNN)
Identical rules for all: the same augmentation, AdamW, 1-epoch warm-up + cosine schedule,
cross-entropy with label smoothing, bf16, epoch budget, and early stopping on VAL accuracy
(best epoch restored; ties: lower VAL loss). TEST is evaluated once per chosen model.

Usage (repo root):
    python src/m2_classify.py --part A                 # 3 models x 4 learning rates
    python src/m2_classify.py --part B --trials 20     # random search on the best model
    python src/m2_classify.py --part A --limit 200     # quick test (writes to cache/m2/smoke)
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_common import (ClassifyData, loader, seed_everything, warmup_cosine, n_params, size_mb,   # noqa: E402
                       inference_ms, hardware, load_split, SEED)
from knn import accuracy, macro_f1                                                              # noqa: E402

MODELS = {"resnet50": "resnet50.tv2_in1k", "vit_b16": "deit_base_patch16_224.fb_in1k",
          "convnext_t": "convnext_tiny.fb_in1k"}
LR_GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
DEFAULT = dict(lr=1e-4, weight_decay=0.05, batch=64, label_smoothing=0.1, drop_path=0.0,
               crop_scale=0.5, frozen_stages=0, epochs=15, patience=4)
# parameter-name prefixes frozen for "1 stage" and additionally for "2 stages"
FROZEN = {"resnet50": [("conv1", "bn1", "layer1."), ("layer2.",)],
          "convnext_t": [("stem", "stages.0."), ("stages.1.",)],
          "vit_b16": [("patch_embed", "cls_token", "pos_embed", "blocks.0.", "blocks.1.", "blocks.2.", "blocks.3."),
                     ("blocks.4.", "blocks.5.", "blocks.6.", "blocks.7.")]}
DEVICE = "cuda"
CKPT = "cache/m2/ckpt"


def frozen_prefixes(name, stages):
    return tuple(p for group in FROZEN[name][:stages] for p in group)


def train_mode(model, prefixes):
    """Train mode, but frozen parts (and their BatchNorm statistics) stay in eval mode."""
    model.train()
    for mod_name, mod in model.named_modules():
        if prefixes and mod_name.startswith(prefixes):
            mod.eval()


@torch.inference_mode()
def predict(model, data_loader):
    model.eval()
    logits = []
    for x, _ in data_loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits.append(model(x.to(DEVICE, non_blocking=True)).float().cpu())
    return torch.cat(logits)


def train(name, cfg, limit=None):
    """Fine-tune one model with one configuration. Returns the model at its best VAL epoch,
    the per-epoch history and the training time (seconds, including the VAL passes)."""
    seed_everything()
    model = timm.create_model(MODELS[name], pretrained=True, num_classes=37, drop_path_rate=cfg["drop_path"])
    prefixes = frozen_prefixes(name, cfg["frozen_stages"])
    for p_name, p in model.named_parameters():
        p.requires_grad = not (prefixes and p_name.startswith(prefixes))
    model.to(DEVICE)
    train_dl = loader(ClassifyData("train", True, cfg["crop_scale"], limit), cfg["batch"], True)
    val_dl = loader(ClassifyData("val", False, limit=limit), 128, False)
    y_val = val_dl.dataset.y
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = warmup_cosine(opt, len(train_dl), cfg["epochs"] * len(train_dl))

    history, best, bad, t0 = [], None, 0, time.perf_counter()
    for epoch in range(1, cfg["epochs"] + 1):
        train_mode(model, prefixes)
        loss_sum, correct, seen = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
                loss = F.cross_entropy(out, y, label_smoothing=cfg["label_smoothing"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        val_logits = predict(model, val_dl)
        val_loss = F.cross_entropy(val_logits, y_val).item()
        val_acc = (val_logits.argmax(1) == y_val).float().mean().item()
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": correct / seen,
                        "val_loss": val_loss, "val_acc": val_acc})
        if best is None or (val_acc, -val_loss) > (best["val_acc"], -best["val_loss"]):
            best = {**history[-1], "state": copy.deepcopy(model.state_dict())}
            bad = 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    train_s = time.perf_counter() - t0
    model.load_state_dict(best.pop("state"))
    return model, history, best, train_s


def evaluate(model, split, limit=None):
    """Logits and labels for a whole split (VAL or TEST)."""
    dl = loader(ClassifyData(split, False, limit=limit), 128, False)
    return predict(model, dl), dl.dataset.y


def cost(model):
    x = torch.randn(64, 3, 224, 224, device=DEVICE)
    model.eval()
    fwd = lambda b: model(b)                                                        # noqa: E731
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ms64 = inference_ms(fwd, x)
        ms1 = inference_ms(fwd, x[:1], runs=50)
    return {"params_M": round(n_params(model) / 1e6, 2), "size_MB": round(size_mb(model), 1),
            "infer_ms_per_img_b64": round(ms64, 3), "latency_ms_b1": round(ms1, 2)}


def final_eval(model, tag, out, limit):
    """VAL and the single TEST evaluation of a chosen model; TEST logits are saved."""
    row = {}
    for split in ("val", "test"):
        logits, y = evaluate(model, split, limit)
        pred = logits.argmax(1).numpy()
        row[f"{split}_acc"] = round(accuracy(y.numpy(), pred), 4)
        row[f"{split}_f1"] = round(macro_f1(y.numpy(), pred, 37), 4)
        np.save(f"{out}/{split}_logits_{tag}.npy", logits.numpy().astype(np.float16))
    return row


def part_a(out, ckpt, limit):
    trials, history = [], []
    for name in MODELS:
        best_acc = None
        for lr in LR_GRID:
            cfg = {**DEFAULT, "lr": lr}
            model, hist, best, train_s = train(name, cfg, limit)
            trials.append({"model": name, "lr": lr, "best_epoch": best["epoch"], "epochs_run": len(hist),
                           "val_acc": best["val_acc"], "val_loss": best["val_loss"], "train_time_s": round(train_s, 1)})
            history += [{"model": name, "lr": lr, **h} for h in hist]
            print(f"  {name} lr={lr:g}: VAL acc {best['val_acc']:.4f} (epoch {best['epoch']}, {train_s:.0f} s)", flush=True)
            if best_acc is None or (best["val_acc"], -best["val_loss"]) > best_acc:
                best_acc = (best["val_acc"], -best["val_loss"])
                torch.save(model.state_dict(), f"{ckpt}/cls_{name}.pt")
            del model
            torch.cuda.empty_cache()
    trials = pd.DataFrame(trials)
    trials.round(4).to_csv(f"{out}/trials_classifiers.csv", index=False)
    pd.DataFrame(history).to_csv(f"{out}/history_classifiers.csv", index=False)

    rows = []
    for name in MODELS:                       # the chosen trial of each model, TEST once
        t = trials[trials.model == name].sort_values(["val_acc", "val_loss"], ascending=[False, True]).iloc[0]
        model = timm.create_model(MODELS[name], pretrained=False, num_classes=37)
        model.load_state_dict(torch.load(f"{ckpt}/cls_{name}.pt"))
        model.to(DEVICE)
        rows.append({"model": name, "weights": MODELS[name], "chosen_lr": t.lr, "best_epoch": t.best_epoch,
                     **final_eval(model, name, out, limit), **cost(model),
                     "train_time_chosen_s": t.train_time_s,
                     "train_time_all_trials_s": round(trials[trials.model == name].train_time_s.sum(), 1),
                     "precision": "bf16", "hardware": hardware()})
        del model
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(f"{out}/table_2_1_classifiers.csv", index=False)
    print(pd.DataFrame(rows).drop(columns=["weights", "hardware"]).to_string(index=False))


def sample_config(rng):
    return dict(lr=float(10 ** rng.uniform(-5, -3)), weight_decay=float(10 ** rng.uniform(-4, -1)),
                batch=int(rng.choice([32, 64])), label_smoothing=float(rng.choice([0.0, 0.05, 0.1, 0.2])),
                drop_path=float(rng.choice([0.0, 0.1, 0.2])), crop_scale=float(rng.choice([0.25, 0.5, 0.8])),
                frozen_stages=int(rng.choice([0, 1, 2])), epochs=DEFAULT["epochs"], patience=DEFAULT["patience"])


def part_b(out, ckpt, n_trials, limit):
    a = pd.read_csv(f"{out}/trials_classifiers.csv")
    best_a = a.sort_values(["val_acc", "val_loss"], ascending=[False, True]).iloc[0]
    name = best_a.model
    print(f"Best Part A model on VAL: {name} (lr {best_a.lr:g}, VAL {best_a.val_acc:.4f})")
    rng = np.random.default_rng(SEED)
    configs = [{**DEFAULT, "lr": float(best_a.lr)}] + [sample_config(rng) for _ in range(n_trials - 1)]
    rows, history, best_key = [], [], None
    for i, cfg in enumerate(configs, start=1):
        model, hist, best, train_s = train(name, cfg, limit)
        keep = {k: cfg[k] for k in ("lr", "weight_decay", "batch", "label_smoothing", "drop_path",
                                    "crop_scale", "frozen_stages")}
        rows.append({"trial": i, **keep, "best_epoch": best["epoch"], "epochs_run": len(hist),
                     "val_acc": best["val_acc"], "val_loss": best["val_loss"], "train_time_s": round(train_s, 1)})
        history += [{"trial": i, **h} for h in hist]
        print(f"  trial {i:2d}: VAL acc {best['val_acc']:.4f}  {keep}", flush=True)
        if best_key is None or (best["val_acc"], -best["val_loss"]) > best_key:
            best_key = (best["val_acc"], -best["val_loss"])
            torch.save(model.state_dict(), f"{ckpt}/cls_{name}_tuned.pt")
        del model
        torch.cuda.empty_cache()
    table = pd.DataFrame(rows)
    chosen = table.sort_values(["val_acc", "val_loss"], ascending=[False, True]).iloc[0].trial
    table["chosen"] = table.trial == chosen
    model = timm.create_model(MODELS[name], pretrained=False, num_classes=37)
    model.load_state_dict(torch.load(f"{ckpt}/cls_{name}_tuned.pt"))
    model.to(DEVICE)
    final = final_eval(model, f"{name}_tuned", out, limit)                            # TEST once
    for k, v in final.items():
        table.loc[table.chosen, k] = v
    table.insert(0, "model", name)
    table.round(4).to_csv(f"{out}/table_2_4_tuning.csv", index=False)
    pd.DataFrame(history).to_csv(f"{out}/history_tuning.csv", index=False)
    print(table[table.chosen].to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B"], required=True)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None, help="quick test on the first N images of each split")
    args = ap.parse_args()
    out = "cache/m2/smoke" if args.limit else "results/m2"
    ckpt = f"{out}/ckpt" if args.limit else CKPT
    os.makedirs(out, exist_ok=True)
    os.makedirs(ckpt, exist_ok=True)
    for s in ("train", "val", "test"):
        load_split(s)                                     # build / load the image cache once
    if args.part == "A":
        part_a(out, ckpt, args.limit)
    else:
        part_b(out, ckpt, args.trials, args.limit)


if __name__ == "__main__":
    main()
