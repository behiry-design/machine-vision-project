"""Tests for the Milestone 2 helpers (src/m2_common.py, src/m2_classify.py). CPU only, no downloads."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
pytest.importorskip("timm")
import m2_common as mc  # noqa: E402
import m2_classify as m2c  # noqa: E402

HAS_CACHE = os.path.exists(f"{mc.CACHE}/val_{mc.SIZE}.npz")


def test_mask_to_box():
    m = torch.zeros(10, 12, dtype=torch.bool)
    m[2:5, 3:9] = True
    box = mc.mask_to_box(m)
    assert box.shape == (1, 4) and box[0].tolist() == [3, 2, 9, 5]       # x1, y1, x2, y2 (x2/y2 exclusive)


def test_confusion_and_scores_hand_example():
    true = torch.tensor([0, 0, 1, 1, 2, 2])
    pred = torch.tensor([0, 1, 1, 1, 2, 0])
    conf = mc.confusion(pred, true)
    assert conf.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    iou, miou, pix = mc.seg_scores(conf)
    assert np.allclose(iou, [1 / 3, 2 / 3, 1 / 2])            # tp / (row + col - tp)
    assert np.isclose(miou, np.mean([1 / 3, 2 / 3, 1 / 2]))
    assert np.isclose(pix, 4 / 6)


def test_warmup_then_cosine_to_zero():
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    sched = mc.warmup_cosine(opt, warmup_steps=4, total_steps=12)
    lrs = []
    for _ in range(12):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert np.allclose(lrs[:4], [0.25, 0.5, 0.75, 1.0])          # linear warm-up
    assert lrs[4] == pytest.approx(1.0) and lrs[-1] < 0.05        # then cosine down towards 0
    assert all(a >= b for a, b in zip(lrs[4:], lrs[5:]))


def test_frozen_stages_resnet():
    import timm
    model = timm.create_model("resnet50", pretrained=False, num_classes=37)
    prefixes = m2c.frozen_prefixes("resnet50", 2)
    for name, p in model.named_parameters():
        p.requires_grad = not name.startswith(prefixes)
    frozen = {n.split(".")[0] for n, p in model.named_parameters() if not p.requires_grad}
    assert frozen == {"conv1", "bn1", "layer1", "layer2"}
    m2c.train_mode(model, prefixes)
    assert not model.layer1[0].bn1.training and model.layer3[0].bn1.training   # frozen BN stays in eval mode
    assert m2c.frozen_prefixes("resnet50", 0) == ()


def test_vit_prefixes_do_not_overmatch():
    prefixes = m2c.frozen_prefixes("vit_b16", 1)
    assert "blocks.1.attn.qkv.weight".startswith(prefixes)
    assert not "blocks.10.attn.qkv.weight".startswith(prefixes)       # "blocks.1." must not match block 10


@pytest.mark.skipif(not HAS_CACHE, reason="image cache not built")
def test_cached_masks_and_datasets():
    images, masks, labels = mc.load_split("val")
    assert images.shape[1:] == (256, 256, 3) and masks.shape[1:] == (256, 256)
    assert set(np.unique(masks[:50])) <= {mc.PET, mc.BACKGROUND, mc.BORDER}
    x, y = mc.ClassifyData("val", train=False, limit=4)[0]
    assert x.shape == (3, 224, 224) and x.dtype == torch.float32
    img, mask = mc.SegmentData("val", train=True, limit=4)[0]
    assert img.shape == (3, 256, 256) and mask.shape == (256, 256) and mask.dtype == torch.long
    img, target = mc.DetectData("val", train=False, limit=4)[0]
    assert img.max() <= 1 and target["masks"].shape == (1, 256, 256)
    assert torch.equal(target["masks"][0].bool(), torch.from_numpy(masks[0] == mc.PET))
