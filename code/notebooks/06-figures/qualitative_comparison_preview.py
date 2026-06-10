"""Qualitative comparison figure — preview build (no GT comic column).

Produces a 3-row × 4-col preview matrix for §IV §C of the final paper:

    rows = three representative validation samples (val sample_idx ∈ {0, 2, 3})
    cols = [Input Face | SD1.5 (w=5, best) | SD1.5 (w=12, over-guidance)
            | RF InstaFlow (NFE=2, 1-step, best)]

The RF column uses the NFE=2 (effective 1-step) ablation grid, which is RF's
best operating point (FID 218.90) and InstaFlow's native single-step regime.
The earlier multi-step sweep grid (NFE=18, cfg=7.5) diverges to RGB noise from
over-integrating the velocity field, so it misrepresents RF; we show the
under-stylization (near-identity passthrough) failure that occurs at RF's best.

The GT comic column is appended later by `qualitative_comparison.ipynb` running
inside Colab (where the face2comics dataset is available). This script runs
locally because it only depends on the cached sweep grid PNGs in
`02-code/notebooks/04-sweep/outputs/`.

Sample selection rationale (sourced from sample-inventory.csv):
  idx 0 — SD1.5 cfg=5 acceptable / cfg=12 structural_artifact          (row 1)
  idx 2 — SD1.5 cfg=5 acceptable / cfg=12 structural_artifact          (row 2)
  idx 3 — SD1.5 all-CFG identity_drift / RF cfg=7.5 structural_artifact (row 3)

Run:
    python 02-code/notebooks/06-figures/qualitative_comparison_preview.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
SWEEP_OUT = REPO / "02-code/notebooks/04-sweep/outputs"
FIG_OUT = REPO / "02-code/notebooks/06-figures/outputs"
FIG_OUT.mkdir(parents=True, exist_ok=True)

# Grid PNG geometry (auto-measured 2026-05-15; cfg-sweep-harness save_visual_grid)
COL_BOUNDS = [(10, 227), (257, 474), (504, 721), (751, 968), (998, 1215)]
ROW_FACE = (45, 261)
ROW_GEN = (268, 485)

SAMPLE_PLAN = [
    {"sample_idx": 0, "caption": "Sample 1 — acceptable"},
    {"sample_idx": 2, "caption": "Sample 2 — SD1.5 over-guidance"},
    {"sample_idx": 3, "caption": "Sample 3 — SD1.5 identity drift / RF under-stylization"},
]

COL_DEFS = [
    {"key": "face",   "label": "Input Face",                "grid": "sd15-cfg5-seed42-grid.png",   "row": "face"},
    {"key": "sd_w5",  "label": "SD1.5 ($w=5$, best)",       "grid": "sd15-cfg5-seed42-grid.png",   "row": "gen"},
    {"key": "sd_w12", "label": "SD1.5 ($w=12$, over-guide)", "grid": "sd15-cfg12-seed42-grid.png",  "row": "gen"},
    {"key": "rf_nfe2", "label": "RF InstaFlow (NFE=2, 1-step, best)", "grid": "rf-nfe2-cfg7p5-seed42-grid.png", "row": "gen"},
]


def crop_sample(im_arr: np.ndarray, sample_idx: int, row: str) -> np.ndarray:
    r0, r1 = ROW_GEN if row == "gen" else ROW_FACE
    c0, c1 = COL_BOUNDS[sample_idx]
    return im_arr[r0:r1, c0:c1, :]


def load_grid(name: str) -> np.ndarray:
    return np.array(Image.open(SWEEP_OUT / name).convert("RGB"))


def main() -> None:
    grids = {col["grid"]: load_grid(col["grid"]) for col in COL_DEFS}
    print(f"loaded {len(grids)} source grids")

    n_rows, n_cols = len(SAMPLE_PLAN), len(COL_DEFS)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.4, n_rows * 3.0))
    for r, sample in enumerate(SAMPLE_PLAN):
        for c, col in enumerate(COL_DEFS):
            ax = axes[r, c]
            patch = crop_sample(grids[col["grid"]], sample["sample_idx"], col["row"])
            ax.imshow(patch)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col["label"], fontsize=9.5)
            if c == 0:
                ax.text(-0.08, 0.5, sample["caption"], transform=ax.transAxes,
                        ha="right", va="center", fontsize=10)
    fig.suptitle(
        "Qualitative comparison preview (no GT column) — §IV §C, N=200, seed=42",
        fontsize=12, y=1.01,
    )
    fig.subplots_adjust(left=0.18, wspace=0.05, hspace=0.05)
    out = FIG_OUT / "qualitative_comparison_preview.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}  ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
