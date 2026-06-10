# 02-code/eval — Evaluation Package for CFG Sweep (t-015)

## Purpose

Computes FID, IS, LPIPS, NFE, and latency for each (model, cfg_scale, seed) cell in
the CFG sweep. Reads JSONL inference logs written by t-013 (SD1.5) and t-014 (RF),
then emits a single CSV row per cell.

## Library choices and pinned versions

| Library | Version | Reason |
|---|---|---|
| `cleanfid` | 0.1.35 | Fixes the Inception anti-alias resize bug (Parmar et al., CVPR 2022); makes FID directly comparable to published SD1.5/flow-matching results that also use cleanfid. Do NOT use `pytorch_fid` — it uses bilinear resize, which inflates FID by ~10 units. |
| `torchmetrics[image]` | ≥1.3 | InceptionScore matches the original Salimans et al. (2016) split estimator; actively maintained; accepts uint8 tensors directly. |
| `lpips` | ≥0.1.4 | Official Zhang et al. (CVPR 2018) implementation; `net='alex'` is the best-performing backbone per their Table 1 and the de-facto standard in image-translation benchmarks. |
| `torch` | ≥2.0 | CUDA synchronize API for wall-clock latency. |
| `Pillow` | any | Image loading. |
| `torchvision` | ≥0.15 | `transforms.functional` for tensor conversions. |

## How to install (Colab)

```bash
pip install clean-fid==0.1.35 torchmetrics[image] lpips torch torchvision Pillow
```

## Module overview

| File | Responsibility |
|---|---|
| `fid.py` | `compute_fid(gen_dir, ref_dir)` → float |
| `inception_score.py` | `compute_is(image_dir)` → (mean, std) |
| `lpips_score.py` | `compute_lpips(gen_dir, ref_dir)` → (mean, std) |
| `nfe.py` | `parse_nfe(jsonl_path)` → dict with `nfe_mean` |
| `latency.py` | `parse_latency(jsonl_path)` → dict with `latency_s_mean`, `latency_s_std` |
| `runner.py` | CLI + `run_eval()` — orchestrates all metrics, appends CSV row |

## Output CSV schema

```
model,cfg_scale,seed,n_samples,fid,is_mean,is_std,lpips_mean,lpips_std,nfe_mean,latency_s_mean,latency_s_std
```

One row per (model, cfg_scale, seed) cell. CSV is append-safe — runner writes the
header only if the file does not already exist.

## JSONL row schema (written by inference notebooks)

Each `.jsonl` row must contain at minimum:

```json
{
  "sample_idx": 0,
  "model": "sd15",
  "cfg_scale": 7.5,
  "seed": 42,
  "nfe": 20,
  "latency_s": 1.34,
  "gen_path": "/content/outputs/sd15_cfg7.5_s42/images/0000.jpg",
  "warmup": false
}
```

`nfe` is REQUIRED and validated by `nfe.py` (raises ValueError if missing).
`warmup: true` marks the first 3 samples as throw-away; latency.py excludes them.

## NFE counting convention

This package does NOT re-derive NFE — it reads the `nfe` field written by the
inference notebook. The inference notebooks follow these conventions:

- SD1.5 Img2Img: `nfe = num_inference_steps * strength`
  (only the noised fraction of the schedule is denoised; e.g., steps=50, strength=0.8 → NFE=40)
- RF multi-step Euler: `nfe = num_steps`
- RF multi-step Heun:  `nfe = num_steps * 2`
  (Heun corrects each step with an extra function evaluation)

## CLI usage

```bash
# From project root (02-code as PYTHONPATH):
python -m eval.runner \
    --gen_dir  outputs/sd15_cfg7.5_s42/images \
    --ref_dir  data/face2comics/val/comics \
    --jsonl    outputs/sd15_cfg7.5_s42/sd15-cfg7.5-seed42.jsonl \
    --out_csv  results/cfg_sweep.csv \
    --model    sd15 \
    --cfg_scale 7.5 \
    --seed     42

# Dry-run (skip FID/IS/LPIPS, verify pipeline):
python -m eval.runner ... --dry_run
```

## Programmatic usage (Colab)

```python
import sys
sys.path.insert(0, '/content/meu4400-orchestra-2026s/02-code')
from eval.runner import run_eval

row = run_eval(
    gen_dir='/content/outputs/sd15_cfg7.5_s42/images',
    ref_dir='/content/face2comics/val/comics',
    jsonl_path='/content/outputs/sd15_cfg7.5_s42/sd15-cfg7.5-seed42.jsonl',
    out_csv='/content/results/cfg_sweep.csv',
    model='sd15',
    cfg_scale=7.5,
    seed=42,
)
print(row)
```
