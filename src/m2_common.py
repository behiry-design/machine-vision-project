"""
m2_common.py  —  CSE480 Milestone 2: shared data, metrics and timing helpers.

Every image is read once, converted to RGB and squash-resized to 256x256 (bilinear; the
trimap with nearest neighbour, so labels stay 1/2/3), then cached in cache/m2/. The
classifiers crop/resize these to 224x224; the U-Net and Mask R-CNN use them at 256x256, so
both segmentation models see exactly the same pixels.

Trimap labels 1 pet, 2 background, 3 border are mapped to classes 0, 1, 2.
"""
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features_io import cpu_name  # noqa: E402

DATA = "data/oxford-iiit-pet"
CACHE = "cache/m2"
SIZE = 256
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet statistics (all our weights use them)
PET, BACKGROUND, BORDER = 0, 1, 2
SEED = 42


# --------------------------------------------------------------------------- reproducibility
def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def worker_init(worker_id):
    """Give every DataLoader worker its own, reproducible random state."""
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def loader(dataset, batch, train, collate=None):
    g = torch.Generator().manual_seed(SEED)
    return torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=train, drop_last=train, num_workers=8,
                                       pin_memory=True, persistent_workers=True, generator=g,
                                       worker_init_fn=worker_init, collate_fn=collate)


# --------------------------------------------------------------------------- cached data
_CACHE = {}


def load_split(split):
    """uint8 images (N,256,256,3), class masks (N,256,256) in {0,1,2}, labels (N,). Built once."""
    if split in _CACHE:
        return _CACHE[split]
    path = f"{CACHE}/{split}_{SIZE}.npz"
    if not os.path.exists(path):
        df = pd.read_csv(f"data/splits/{split}.csv")
        images = np.empty((len(df), SIZE, SIZE, 3), np.uint8)
        masks = np.empty((len(df), SIZE, SIZE), np.uint8)
        for i, (ip, mp) in enumerate(zip(df.image_path, df.mask_path)):
            with Image.open(os.path.join(DATA, ip)) as im:
                images[i] = np.asarray(im.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
            with Image.open(os.path.join(DATA, mp)) as m:
                masks[i] = np.asarray(m.resize((SIZE, SIZE), Image.NEAREST)) - 1
        os.makedirs(CACHE, exist_ok=True)
        np.savez(path, images=images, masks=masks, labels=df.label.to_numpy())
    d = np.load(path)
    _CACHE[split] = (d["images"], d["masks"], d["labels"])
    return _CACHE[split]


def to_input(img):
    """uint8 CHW image -> float, ImageNet-normalised."""
    return T.Normalize(MEAN, STD)(T.ToDtype(torch.float32, scale=True)(img))


class ClassifyData(torch.utils.data.Dataset):
    """(224x224 normalised image, breed label). Train: random crop, flip, colour jitter."""

    def __init__(self, split, train, crop_scale=0.5, limit=None):
        images, _, labels = load_split(split)
        self.x = torch.from_numpy(images[:limit]).permute(0, 3, 1, 2)
        self.y = torch.from_numpy(labels[:limit]).long()
        if train:
            self.tf = T.Compose([T.RandomResizedCrop(224, scale=(crop_scale, 1.0), antialias=True),
                                 T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2)])
        else:
            self.tf = T.Resize((224, 224), antialias=True)        # squash, as in Milestone 1

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return to_input(self.tf(self.x[i])), self.y[i]


class SegmentData(torch.utils.data.Dataset):
    """(256x256 normalised image, class mask). Train: joint flip, colour jitter on the image."""

    def __init__(self, split, train, limit=None):
        images, masks, _ = load_split(split)
        self.x = torch.from_numpy(images[:limit]).permute(0, 3, 1, 2)
        self.m = torch.from_numpy(masks[:limit])
        self.train = train

    def __len__(self):
        return len(self.m)

    def __getitem__(self, i):
        img, mask = tv_tensors.Image(self.x[i]), tv_tensors.Mask(self.m[i])
        if self.train:
            img, mask = T.RandomHorizontalFlip()(img, mask)
            img = T.ColorJitter(0.2, 0.2, 0.2)(img)
        return to_input(img), mask.long()


def has_pet(masks):
    """Boolean per image: does the trimap contain any pet pixel? (False = broken annotation.)"""
    return (masks == PET).any(axis=(1, 2))


def mask_to_box(mask):
    """Tight box [x1, y1, x2, y2] around the True pixels of a (H, W) mask."""
    ys, xs = torch.where(mask)
    return torch.tensor([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=torch.float32)


class DetectData(torch.utils.data.Dataset):
    """(256x256 image in 0..1, Mask R-CNN target). One instance per image: the pet pixels
    (trimap = pet; border pixels are not merged), its tight box, label 1.
    Images whose trimap has no pet pixel at all (annotation errors, 7 TRAIN + 7 TEST) are skipped."""

    def __init__(self, split, train, limit=None):
        images, masks, _ = load_split(split)
        self.keep = has_pet(masks[:limit])
        self.x = torch.from_numpy(images[:limit][self.keep]).permute(0, 3, 1, 2)
        self.m = torch.from_numpy(masks[:limit][self.keep])
        self.train = train

    def __len__(self):
        return len(self.m)

    def __getitem__(self, i):
        img, pet = self.x[i], self.m[i] == PET
        if self.train and random.random() < 0.5:
            img, pet = img.flip(-1), pet.flip(-1)
        target = {"boxes": mask_to_box(pet), "labels": torch.ones(1, dtype=torch.int64),
                  "masks": pet[None].to(torch.uint8)}
        return img.float() / 255, target


# --------------------------------------------------------------------------- metrics
def confusion(pred, true, n=3):
    """n x n pixel confusion matrix, rows = true class."""
    return torch.bincount(true.flatten() * n + pred.flatten(), minlength=n * n).reshape(n, n).cpu()


def seg_scores(conf):
    """IoU per class, mean IoU and pixel accuracy from a confusion matrix."""
    conf = conf.double()
    tp = conf.diag()
    iou = tp / (conf.sum(0) + conf.sum(1) - tp)
    return iou.tolist(), iou.mean().item(), (tp.sum() / conf.sum()).item()


# --------------------------------------------------------------------------- training and cost helpers
def warmup_cosine(optimizer, warmup_steps, total_steps):
    """Linear warm-up, then cosine decay to 0 (updated every step)."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return 0.5 * (1 + np.cos(np.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def size_mb(model):
    return sum(t.numel() * 4 for t in model.state_dict().values()) / 2 ** 20     # as fp32


@torch.inference_mode()
def inference_ms(forward, batch, runs=10):
    """GPU time per image of forward(batch), after a warm-up call, with CUDA synchronisation."""
    forward(batch)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        forward(batch)
    torch.cuda.synchronize()
    n = len(batch)
    return 1000 * (time.perf_counter() - t0) / (runs * n)


def hardware():
    import segmentation_models_pytorch, timm, torchmetrics, torchvision
    libs = ", ".join(f"{m.__name__} {m.__version__}" for m in (torch, torchvision, timm, segmentation_models_pytorch,
                                                                torchmetrics))
    return f"{cpu_name()} | {torch.cuda.get_device_name(0)} | {libs}"
