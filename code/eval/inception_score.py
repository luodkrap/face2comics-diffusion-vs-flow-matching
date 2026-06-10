# 02-code/eval/inception_score.py — 2026-05-01
# Inception Score via torchmetrics.image.inception.InceptionScore.
#
# Why torchmetrics:
#   torchmetrics IS matches the original Salimans et al. (2016) implementation
#   (softmax split estimator, 10 splits by default), uses InceptionV3 pool3 features,
#   and is actively maintained. It accepts uint8 tensors directly.
#
# Usage:
#   is_mean, is_std = compute_is(image_dir="/path/to/generated", device="cuda")

from __future__ import annotations

import os
import torch
from pathlib import Path
from typing import Tuple


def _load_images_as_uint8(image_dir: str, batch_size: int = 64) -> list:
    """Load all images from a flat directory as uint8 NCHW tensors (batched)."""
    from PIL import Image
    import torchvision.transforms.functional as TF

    image_dir = Path(image_dir)
    paths = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if len(paths) == 0:
        raise ValueError(f"No images found in {image_dir}")

    def _check_uniform_size(b):
        sizes = {(t.shape[1], t.shape[2]) for t in b}
        if len(sizes) > 1:
            raise ValueError(
                f"InceptionScore requires uniform H×W within a batch in {image_dir}; "
                f"got mixed sizes {sizes}. Resize images to a common resolution before "
                f"calling compute_is (the t-018 sweep saves all generated images at 512×512)."
            )

    batches = []
    buf = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        t = TF.to_tensor(img)                 # float32 [0,1]
        t = (t * 255).clamp(0, 255).byte()    # uint8
        buf.append(t)
        if len(buf) == batch_size:
            _check_uniform_size(buf)
            batches.append(torch.stack(buf))
            buf = []
    if buf:
        _check_uniform_size(buf)
        batches.append(torch.stack(buf))
    return batches


def compute_is(
    image_dir: str | Path,
    device: str | None = None,
    splits: int = 10,
    batch_size: int = 64,
) -> Tuple[float, float]:
    """Compute Inception Score (mean, std) for images in image_dir.

    Parameters
    ----------
    image_dir  : directory of generated images (.jpg / .png).
    device     : "cuda" | "cpu" | None (auto).
    splits     : number of splits for IS estimation (default 10).
    batch_size : images per forward pass.

    Returns
    -------
    (is_mean, is_std) — IS mean and std across splits.

    Expected range on face2comics val (200 samples, SD1.5 baseline):
        CFG=1  → ~2–4   (low quality / diversity)
        CFG=7.5 → ~4–8  (typical IS for style-transfer outputs)
        CFG=12 → ~3–6   (over-guidance may collapse diversity)
    Fill actual values after Colab run. # TODO: fill after running
    """
    try:
        from torchmetrics.image.inception import InceptionScore
    except ImportError as e:
        raise ImportError(
            "torchmetrics not installed. Run: pip install torchmetrics[image]"
        ) from e

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    image_dir = Path(image_dir).expanduser().resolve()
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Directory not found: {image_dir}")

    metric = InceptionScore(splits=splits).to(device)
    metric.reset()

    for batch in _load_images_as_uint8(str(image_dir), batch_size=batch_size):
        batch = batch.to(device)
        metric.update(batch)

    is_mean, is_std = metric.compute()
    return float(is_mean), float(is_std)
