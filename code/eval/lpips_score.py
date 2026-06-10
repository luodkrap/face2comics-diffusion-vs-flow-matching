# 02-code/eval/lpips_score.py — 2026-05-01
# LPIPS using the official lpips package, AlexNet backbone.
#
# Why AlexNet (net='alex') instead of VGG:
#   The task instruction specifies net='alex' to match the LPIPS paper default
#   (Zhang et al. CVPR 2018). AlexNet LPIPS is faster to compute than VGG LPIPS
#   and is the most widely cited variant in image-translation benchmarks.
#   However: the task brief says "(matches LPIPS paper default)" — note that the
#   LPIPS paper actually evaluates several nets; 'alex' is the best-performing one
#   per their Table 1. We pin net='alex' throughout for consistency.
#
# Usage:
#   lpips_mean, lpips_std = compute_lpips(gen_dir, ref_dir, device="cuda")
#   Expects matched filenames: gen_dir/0001.jpg <-> ref_dir/0001.jpg

from __future__ import annotations

import os
import torch
import numpy as np
from pathlib import Path
from typing import Tuple


def _load_pair_as_tensor(path: Path) -> torch.Tensor:
    """Load a single image as float32 CHW tensor in [-1, 1]."""
    from PIL import Image
    import torchvision.transforms.functional as TF
    img = Image.open(path).convert("RGB").resize((256, 256))
    t = TF.to_tensor(img)          # [0, 1] float32
    return t * 2.0 - 1.0           # [-1, 1] as required by lpips


def compute_lpips(
    gen_dir: str | Path,
    ref_dir: str | Path,
    device: str | None = None,
    net: str = "alex",
    batch_size: int = 32,
) -> Tuple[float, float]:
    """Compute per-sample LPIPS between matched image pairs in gen_dir and ref_dir.

    Images are matched by sorted filename order. Both directories must contain the
    same number of images with matching names (or at least matching sort order).

    Parameters
    ----------
    gen_dir    : directory of generated images.
    ref_dir    : directory of reference (target) comic images.
    device     : "cuda" | "cpu" | None (auto).
    net        : LPIPS backbone; "alex" (default, fastest) | "vgg" | "squeeze".
    batch_size : image pairs per forward pass.

    Returns
    -------
    (lpips_mean, lpips_std) — mean and std of per-sample LPIPS distances.

    Expected range on face2comics val (200 samples, SD1.5 baseline):
        CFG=1  → ~0.55–0.70  (low fidelity)
        CFG=7.5 → ~0.35–0.55 (moderate perceptual match)
        CFG=12 → ~0.40–0.60  (over-saturation hurts perceptual match)
    Fill actual values after Colab run. # TODO: fill after running
    """
    try:
        import lpips as lpips_lib
    except ImportError as e:
        raise ImportError(
            "lpips not installed. Run: pip install lpips"
        ) from e

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    gen_dir = Path(gen_dir).expanduser().resolve()
    ref_dir = Path(ref_dir).expanduser().resolve()

    for d in (gen_dir, ref_dir):
        if not d.is_dir():
            raise FileNotFoundError(f"Directory not found: {d}")

    ext = {".jpg", ".jpeg", ".png"}
    gen_paths = sorted(p for p in gen_dir.iterdir() if p.suffix.lower() in ext)
    ref_paths = sorted(p for p in ref_dir.iterdir() if p.suffix.lower() in ext)

    if len(gen_paths) != len(ref_paths):
        raise ValueError(
            f"gen_dir has {len(gen_paths)} images but ref_dir has {len(ref_paths)} images. "
            "Dirs must contain the same number of matched pairs."
        )
    if len(gen_paths) == 0:
        raise ValueError(f"No images found in {gen_dir}")

    loss_fn = lpips_lib.LPIPS(net=net).to(device)
    loss_fn.eval()

    scores = []
    for i in range(0, len(gen_paths), batch_size):
        batch_gen = torch.stack(
            [_load_pair_as_tensor(p) for p in gen_paths[i : i + batch_size]]
        ).to(device)
        batch_ref = torch.stack(
            [_load_pair_as_tensor(p) for p in ref_paths[i : i + batch_size]]
        ).to(device)
        with torch.no_grad():
            d = loss_fn(batch_gen, batch_ref)   # shape: (B, 1, 1, 1)
        scores.extend(d.squeeze().cpu().tolist())

    scores_arr = np.array(scores, dtype=np.float64)
    return float(scores_arr.mean()), float(scores_arr.std(ddof=1))
