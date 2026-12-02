"""
backbone.py  —  CSE480 Milestone 1, Method 2: frozen pretrained Vision Transformer

Network : DeiT-Small, patch 16, 224x224 (Touvron et al., 2021)
Weights : timm "deit_small_patch16_224.fb_in1k"  (ImageNet-1k, official Facebook weights,
          Hugging Face hub id timm/deit_small_patch16_224.fb_in1k)
Output  : one 384-D vector per image = the CLS token after the final LayerNorm
          (timm global_pool="token"); the 1000-class head is removed (num_classes=0).

The network is a frozen feature extractor: eval() mode (dropout off), every parameter has
requires_grad=False, and inference runs under torch.inference_mode(). Nothing is trained.

Input preprocessing (as the project asks):
    original image -> RGB -> resize to 224 x 224 (aspect ratio not kept, bicubic, the
    interpolation these weights were trained with) -> scale to 0..1 ->
    ImageNet normalisation (mean 0.485/0.456/0.406, std 0.229/0.224/0.225).
These are the original images, NOT the 64x64 preprocessed images used by Method 1.
"""
import numpy as np
import torch
from PIL import Image

MODEL_NAME = "deit_small_patch16_224.fb_in1k"
INPUT_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_model(device="cpu", pretrained=True):
    """DeiT-S without its classification head, frozen, in eval mode."""
    import timm
    model = timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=0)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device)


def preprocess(img):
    """RGB uint8 (H, W, 3) of any size -> float32 tensor (3, 224, 224), ImageNet-normalised."""
    im = Image.fromarray(img).resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BICUBIC)
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())         # HWC -> CHW


@torch.inference_mode()
def embed(model, batch, device="cpu"):
    """(B, 3, 224, 224) tensor -> (B, 384) float32 NumPy array (CLS token)."""
    return model(batch.to(device)).float().cpu().numpy()


def feature_names(dim):
    return [f"vit_dim{i:03d}" for i in range(dim)]


def describe(i):
    return (f"Dimension {i} of the CLS-token embedding of frozen DeiT-S/16 ({MODEL_NAME}), "
            "taken after the final LayerNorm (model.norm) that follows transformer block 12; "
            "classification head removed, no training or fine-tuning")


PREPROCESSING_NAME = "rgb|resize224_bicubic|imagenet_norm"
PREPROCESSING = {"size": INPUT_SIZE, "interpolation": "bicubic", "aspect_ratio_kept": False,
                 "scale": "0..1", "mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist(),
                 "source_images": "original (not the Method 1 64x64 preprocessing)"}


def feature_dictionary(dim):
    """Same schema as features/handcrafted/feature_dictionary.json."""
    entries = [{"index": i, "name": n, "method": "backbone", "family": "backbone",
                "computation": describe(i), "preprocessing": PREPROCESSING_NAME,
                "resolution": f"{INPUT_SIZE}x{INPUT_SIZE}"}
               for i, n in enumerate(feature_names(dim))]
    return {"method": "backbone", "n_features": dim, "network": MODEL_NAME,
            "preprocessing": PREPROCESSING, "families": {"backbone": [0, dim]}, "features": entries}
