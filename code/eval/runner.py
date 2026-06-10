# 02-code/eval/runner.py — 2026-05-01
# CLI runner: consumes gen_dir + ref_dir + JSONL → appends one CSV row.
#
# Output CSV schema (one row per (model, cfg_scale, seed) cell):
#   model,cfg_scale,seed,n_samples,fid,is_mean,is_std,
#   lpips_mean,lpips_std,nfe_mean,latency_s_mean,latency_s_std
#
# Usage (CLI):
#   python -m eval.runner \
#       --gen_dir  outputs/sd15_cfg7.5_s0/images \
#       --ref_dir  data/face2comics/val/comics \
#       --jsonl    outputs/sd15_cfg7.5_s0/sd15-cfg7.5-seed0.jsonl \
#       --out_csv  results/cfg_sweep.csv \
#       --model    sd15 \
#       --cfg_scale 7.5 \
#       --seed     0
#
# Or import and call run_eval() programmatically from the Colab orchestrator.

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

from .fid import compute_fid
from .inception_score import compute_is
from .lpips_score import compute_lpips
from .nfe import parse_nfe
from .latency import parse_latency

# CSV header — order is fixed; do not change between runs to keep files appendable.
CSV_HEADER = [
    "model",
    "cfg_scale",
    "seed",
    "n_samples",
    "fid",
    "is_mean",
    "is_std",
    "lpips_mean",
    "lpips_std",
    "nfe_mean",
    "latency_s_mean",
    "latency_s_std",
]


def run_eval(
    gen_dir: str,
    ref_dir: str,
    jsonl_path: str,
    out_csv: str,
    model: str,
    cfg_scale: float,
    seed: int,
    device: str | None = None,
    fid_batch_size: int = 64,
    is_batch_size: int = 64,
    lpips_batch_size: int = 32,
    dry_run: bool = False,
) -> dict:
    """Evaluate one (model, cfg_scale, seed) cell and append result to out_csv.

    Parameters
    ----------
    gen_dir      : directory of generated images (flat, .jpg/.png).
    ref_dir      : directory of reference images (same filenames / same sort order).
    jsonl_path   : JSONL log from the inference notebook.
    out_csv      : path to output CSV; created with header if it does not exist,
                   appended if it already exists (header NOT re-written).
    model        : "sd15" | "rf" | any string identifying the model family.
    cfg_scale    : guidance scale used for this cell.
    seed         : random seed used for this cell.
    device       : "cuda" | "cpu" | None (auto).
    fid_batch_size, is_batch_size, lpips_batch_size : per-metric batch sizes.
    dry_run      : if True, skip heavy metrics (FID/IS/LPIPS) and return dummy values.
                   Useful to verify the pipeline end-to-end before the full sweep.

    Returns
    -------
    dict matching CSV_HEADER keys.
    """
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\n[runner] Evaluating: model={model}, cfg_scale={cfg_scale}, seed={seed}")
    print(f"  gen_dir  : {gen_dir}")
    print(f"  ref_dir  : {ref_dir}")
    print(f"  jsonl    : {jsonl_path}")
    print(f"  device   : {device}")
    print(f"  dry_run  : {dry_run}")

    # --- NFE (always; fast) ---
    nfe_stats = parse_nfe(jsonl_path, strict=True)
    nfe_mean = nfe_stats["nfe_mean"]
    n_samples = nfe_stats["n_samples"]
    print(f"  NFE      : {nfe_mean:.2f} (n={n_samples})")

    # --- Latency (always; fast) ---
    lat_stats = parse_latency(jsonl_path, exclude_warmup=True, strict=True)
    lat_mean = lat_stats["latency_s_mean"]
    lat_std = lat_stats["latency_s_std"]
    print(f"  Latency  : {lat_mean:.3f} ± {lat_std:.3f} s/sample")

    if dry_run:
        print("  [DRY RUN] Skipping FID / IS / LPIPS — returning -1.0 placeholders.")
        fid_val = -1.0
        is_mean, is_std = -1.0, -1.0
        lpips_mean, lpips_std = -1.0, -1.0
    else:
        # --- FID ---
        print("  Computing FID ...")
        fid_val = compute_fid(
            gen_dir, ref_dir, device=device, batch_size=fid_batch_size
        )
        print(f"  FID      : {fid_val:.4f}")

        # --- IS ---
        print("  Computing IS ...")
        is_mean, is_std = compute_is(
            gen_dir, device=device, batch_size=is_batch_size
        )
        print(f"  IS       : {is_mean:.4f} ± {is_std:.4f}")

        # --- LPIPS ---
        print("  Computing LPIPS ...")
        lpips_mean, lpips_std = compute_lpips(
            gen_dir, ref_dir, device=device, net="alex", batch_size=lpips_batch_size
        )
        print(f"  LPIPS    : {lpips_mean:.4f} ± {lpips_std:.4f}")

    row = {
        "model": model,
        "cfg_scale": cfg_scale,
        "seed": seed,
        "n_samples": n_samples,
        "fid": round(fid_val, 6),
        "is_mean": round(is_mean, 6),
        "is_std": round(is_std, 6),
        "lpips_mean": round(lpips_mean, 6),
        "lpips_std": round(lpips_std, 6),
        "nfe_mean": round(nfe_mean, 6),
        "latency_s_mean": round(lat_mean, 6),
        "latency_s_std": round(lat_std, 6),
    }

    # --- Write CSV ---
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists()
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"  Appended to {out_csv}")
    return row


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate one (model, cfg_scale, seed) cell → append to CSV."
    )
    p.add_argument("--gen_dir",   required=True, help="Directory of generated images")
    p.add_argument("--ref_dir",   required=True, help="Directory of reference images")
    p.add_argument("--jsonl",     required=True, help="Inference JSONL log path")
    p.add_argument("--out_csv",   required=True, help="Output CSV path (appended)")
    p.add_argument("--model",     required=True, help="Model identifier: sd15 | rf")
    p.add_argument("--cfg_scale", required=True, type=float, help="Guidance scale")
    p.add_argument("--seed",      required=True, type=int,   help="Random seed")
    p.add_argument("--device",    default=None,  help="cuda | cpu (default: auto)")
    p.add_argument("--dry_run",   action="store_true", help="Skip heavy metrics")
    return p


if __name__ == "__main__":
    args = _build_parser().parse_args()
    result = run_eval(
        gen_dir=args.gen_dir,
        ref_dir=args.ref_dir,
        jsonl_path=args.jsonl,
        out_csv=args.out_csv,
        model=args.model,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
        device=args.device,
        dry_run=args.dry_run,
    )
    print("\nResult row:")
    for k, v in result.items():
        print(f"  {k}: {v}")
