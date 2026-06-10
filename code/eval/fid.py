# 02-code/eval/fid.py — 2026-05-01
# Wrapper around clean-fid (PyPI: clean-fid, import: cleanfid; pinned 0.1.35).
#
# Why cleanfid over pytorch_fid:
#   clean-fid fixes the Inception resize filter (lanczos vs. bilinear in pytorch_fid),
#   which causes ~10 FID units of discrepancy on standard benchmarks.
#   See Parmar et al. "On Aliased Resizing and Surprising Subtleties in GAN Evaluation"
#   (CVPR 2022). Using cleanfid makes our numbers directly comparable to published
#   SD1.5 and flow-matching results that also use cleanfid.
#
# Usage:
#   fid = compute_fid(gen_dir="/path/to/generated", ref_dir="/path/to/real",
#                     device="cuda")
#
# Both dirs must contain .jpg or .png files only — no subdirectory traversal.

from __future__ import annotations

import os
import torch
from pathlib import Path


def compute_fid(
    gen_dir: str | Path,
    ref_dir: str | Path,
    device: str | None = None,
    num_workers: int = 4,
    batch_size: int = 64,
    mode: str = "clean",
    model_name: str = "inception_v3",
) -> float:
    """Compute FID between generated images (gen_dir) and reference images (ref_dir).

    Parameters
    ----------
    gen_dir : path to directory of generated images (.jpg / .png).
    ref_dir : path to directory of reference (real) images.
    device  : "cuda" | "cpu" | None (auto-detect).
    num_workers : DataLoader workers.
    batch_size  : Inception feature extraction batch size.
    mode    : "clean" uses cleanfid's anti-aliased Lanczos resize (recommended).
    model_name  : "inception_v3" (default); cleanfid also supports "clip_vit_b_32".

    Returns
    -------
    float — FID score (lower is better; real-vs-real ≈ 0 on same dataset).

    Expected range on face2comics val (200 samples, SD1.5 baseline):
        CFG=1  → ~80–120   (mode drop / under-guidance)
        CFG=7.5 → ~30–60  (literature SD1.5 style transfer)
        CFG=12 → ~50–80   (over-saturation artefacts)
    These are rough priors from LDM/IP2P literature — fill actual after Colab run.
    """
    try:
        from cleanfid import fid as cleanfid_module
    except ImportError as e:
        raise ImportError(
            "cleanfid not installed. Run: pip install clean-fid==0.1.35"
        ) from e

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    gen_dir = str(Path(gen_dir).expanduser().resolve())
    ref_dir = str(Path(ref_dir).expanduser().resolve())

    for d in (gen_dir, ref_dir):
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Directory not found: {d}")

    score = cleanfid_module.compute_fid(
        fdir1=gen_dir,
        fdir2=ref_dir,
        mode=mode,
        model_name=model_name,
        num_workers=num_workers,
        batch_size=batch_size,
        device=torch.device(device),
        verbose=True,
    )
    return float(score)
