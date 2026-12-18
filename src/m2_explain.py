"""
m2_explain.py  —  CSE480 Milestone 2: where the classifiers look, and what improved since Milestone 1.

1. Grad-CAM (Selvaraju et al., 2017) for the three chosen classifiers on a few TEST images:
   the gradient of the predicted class score with respect to the last feature map gives one
   weight per channel; the weighted sum of channels, after ReLU, is the heat-map.
   Layers: ResNet-50 layer4, ConvNeXt-T stages[3], ViT-B/16 last block's norm1 (its 196 patch
   tokens are reshaped to a 14x14 grid; the CLS token is dropped).
2. Per-breed TEST recall of the best Milestone 1 K-NN (frozen DeiT-S features) against the
   tuned Milestone 2 classifier, plus the look-alike confusions that Milestone 1 made most often.

Usage (repo root, after m2_classify.py):
    python src/m2_explain.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m2_common import ClassifyData, load_split                     # noqa: E402
from m2_classify import MODELS, CKPT                                # noqa: E402
from knn import confusion_matrix                                    # noqa: E402
from m2_figures import m1_predictions                               # noqa: E402

R = "results/m2"
CLASSES = json.load(open("data/splits/classes.json"))
DEVICE = "cuda"


def target_layer(name, model):
    if name == "resnet50":
        return model.layer4
    if name == "convnext_t":
        return model.stages[-1]
    return model.blocks[-1].norm1                                   # vit_b16


def to_map(t):
    """Feature map as (B, C, H, W); ViT tokens (B, 1 + 196, C) become (B, C, 14, 14)."""
    if t.dim() == 3:
        t = t[:, 1:]
        s = int(t.shape[1] ** 0.5)
        t = t.transpose(1, 2).reshape(t.shape[0], -1, s, s)
    return t


def gradcam(model, layer, x):
    """Heat-map (224x224, 0..1) for the predicted class of one image, and that class."""
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.update(act=o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.update(grad=go[0]))
    out = model(x)
    cls = out.argmax(1).item()
    model.zero_grad()
    out[0, cls].backward()
    h1.remove(); h2.remove()
    act, grad = to_map(store["act"]), to_map(store["grad"])
    cam = F.relu((grad.mean((2, 3), keepdim=True) * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return (cam / (cam.max() + 1e-8)).detach().cpu().numpy(), cls


def gradcam_figure():
    data = ClassifyData("test", train=False)
    images = load_split("test")[0]
    y = data.y.numpy()
    picks = [int(np.where(y == CLASSES.index(b))[0][0]) for b in ("Ragdoll", "Bengal", "pug", "american_pit_bull_terrier")]
    names = list(MODELS)
    fig, ax = plt.subplots(len(picks), len(names) + 1, figsize=(3.2 * (len(names) + 1), 3.3 * len(picks)))
    for c, name in enumerate(names, start=1):
        model = timm.create_model(MODELS[name], pretrained=False, num_classes=37)
        model.load_state_dict(torch.load(f"{CKPT}/cls_{name}.pt"))
        model.to(DEVICE).eval()
        layer = target_layer(name, model)
        for r, i in enumerate(picks):
            cam, cls = gradcam(model, layer, data[i][0][None].to(DEVICE))
            ax[r, c].imshow(Image.fromarray(images[i]).resize((224, 224)))      # what the network saw
            ax[r, c].imshow(cam, cmap="jet", alpha=0.45)
            ax[r, c].set_title(f"{name}: {CLASSES[cls]}", fontsize=8, color="black" if cls == y[i] else "tab:red")
            ax[r, c].axis("off")
        del model
        torch.cuda.empty_cache()
    for r, i in enumerate(picks):
        ax[r, 0].imshow(images[i]); ax[r, 0].set_title(f"TEST image: {CLASSES[y[i]]}", fontsize=8); ax[r, 0].axis("off")
    fig.suptitle("Grad-CAM: where each Part A classifier looks (title = prediction; red = wrong)")
    fig.tight_layout()
    fig.savefig(f"{R}/fig_gradcam.png", dpi=120)
    plt.close(fig)


def per_breed():
    y = load_split("test")[2]
    tuned = [f.removeprefix("test_logits_").removesuffix(".npy") for f in os.listdir(R)
             if f.startswith("test_logits_") and f.endswith("_tuned.npy")][0]
    m2 = np.load(f"{R}/test_logits_{tuned}.npy").argmax(1)
    m1 = m1_predictions(y)
    cm1, cm2 = confusion_matrix(y, m1, 37), confusion_matrix(y, m2, 37)
    rec1, rec2 = np.diag(cm1) / cm1.sum(1), np.diag(cm2) / cm2.sum(1)
    breeds = pd.DataFrame({"breed": CLASSES, "recall_m1": rec1.round(3), "recall_m2": rec2.round(3),
                           "change": (rec2 - rec1).round(3)}).sort_values("change")
    breeds.to_csv(f"{R}/per_breed_m1_vs_m2.csv", index=False)

    off = cm1.copy()
    np.fill_diagonal(off, 0)
    top = np.argsort(-off.ravel())[:8]
    pairs = pd.DataFrame([{"true": CLASSES[i], "predicted": CLASSES[j], "m1_count": int(cm1[i, j]), "m2_count": int(cm2[i, j])}
                          for i, j in zip(*np.unravel_index(top, off.shape))])
    pairs.to_csv(f"{R}/lookalike_pairs_m1_vs_m2.csv", index=False)
    print(pairs.to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 10))
    pos = np.arange(len(breeds))
    ax.barh(pos - 0.2, 100 * breeds.recall_m1, height=0.4, label="M1: frozen DeiT-S + K-NN")
    ax.barh(pos + 0.2, 100 * breeds.recall_m2, height=0.4, label=f"M2: {tuned}")
    ax.set_yticks(pos); ax.set_yticklabels(breeds.breed, fontsize=7)
    ax.set_xlabel("TEST recall (%)"); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Per-breed TEST recall, Milestone 1 vs Milestone 2 (sorted by change)")
    fig.tight_layout()
    fig.savefig(f"{R}/fig_per_breed_m1_vs_m2.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    gradcam_figure()
    per_breed()
    print(f"Written to {R}/")
