"""NFE × CFG heatmap (FID / IS / LPIPS).

Input  : 02-code/notebooks/04-sweep/ablation_results.csv (22 rows, single-seed
         block + 3-seed variance block — single-seed seed=42 rows used here).
Output : 02-code/notebooks/04-sweep/outputs/
           nfe_cfg_heatmap.png         (combined 2×3, both models stacked)
           nfe_cfg_heatmap_sd15.png    (1×3, SD1.5 only)
           nfe_cfg_heatmap_rf.png      (1×3, RF only)

NFE 축은 requested num_inference_steps (실측 nfe_mean 은 annotation 으로 표기).
CFG 축은 w ∈ {3, 5, 7.5}. seed=42 single-seed cells 만 사용 (variance block 은
별도 점 표시 없음 — variance 는 paper §IV §E 본문에 보고).

Run:
    python 02-code/notebooks/04-sweep/plot_nfe_cfg_heatmap.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
CSV = REPO / "02-code/notebooks/04-sweep/ablation_results.csv"
OUT_DIR = REPO / "02-code/notebooks/04-sweep/outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SD15_NFE = [25, 50, 100]
RF_NFE = [2, 4, 10]
CFG = [3.0, 5.0, 7.5]


def pivot(df: pd.DataFrame, model: str, nfe_axis: list[int], metric: str) -> np.ndarray:
    """rows=nfe, cols=cfg, values=metric (seed=42)."""
    sub = df[(df["model"] == model) & (df["seed"] == 42)]
    grid = np.full((len(nfe_axis), len(CFG)), np.nan)
    for i, n in enumerate(nfe_axis):
        for j, c in enumerate(CFG):
            sel = sub[(sub["nfe_steps"] == n) & (sub["cfg_scale"] == c)]
            if len(sel) == 1:
                grid[i, j] = sel.iloc[0][metric]
    return grid


def nfe_mean_grid(df: pd.DataFrame, model: str, nfe_axis: list[int]) -> np.ndarray:
    """rows=nfe, cols=cfg, values=실측 nfe_mean (정수)."""
    sub = df[(df["model"] == model) & (df["seed"] == 42)]
    grid = np.full((len(nfe_axis), len(CFG)), np.nan)
    for i, n in enumerate(nfe_axis):
        for j, c in enumerate(CFG):
            sel = sub[(sub["nfe_steps"] == n) & (sub["cfg_scale"] == c)]
            if len(sel) == 1:
                grid[i, j] = sel.iloc[0]["nfe_mean"]
    return grid


def best_mask(grid: np.ndarray, lower_is_better: bool) -> np.ndarray:
    """Mark the single best cell (NaN-safe)."""
    flat = grid.flatten()
    if np.isnan(flat).all():
        return np.zeros_like(grid, dtype=bool)
    target = np.nanmin(flat) if lower_is_better else np.nanmax(flat)
    return grid == target


def draw_heatmap(ax, grid, nfe_axis, title, cmap, lower_is_better, value_fmt, nfe_actual=None):
    # For "lower is better" metrics (FID, LPIPS) we use a *_r colormap so that
    # the best (minimum) cell lands on the dark end — keeps the bold-white
    # annotation readable on the best cell across all three metrics.
    im = ax.imshow(grid, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(CFG)))
    ax.set_xticklabels([f"{c:g}" for c in CFG])
    ax.set_yticks(range(len(nfe_axis)))
    ax.set_yticklabels([str(n) for n in nfe_axis])
    ax.set_xlabel(r"CFG scale $w$")
    ax.set_ylabel("NFE (requested)")
    ax.set_title(title, fontsize=11)
    best = best_mask(grid, lower_is_better)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            v = grid[i, j]
            if np.isnan(v):
                continue
            label = value_fmt.format(v)
            if nfe_actual is not None:
                a = nfe_actual[i, j]
                if not np.isnan(a):
                    label = f"{label}\n(nfe={int(a)})"
            color = "white" if best[i, j] else "black"
            weight = "bold" if best[i, j] else "normal"
            ax.text(j, i, label, ha="center", va="center", color=color,
                    fontsize=9, fontweight=weight)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def plot_model(df, model, nfe_axis, out_path, suptitle):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fid = pivot(df, model, nfe_axis, "fid")
    is_m = pivot(df, model, nfe_axis, "is_mean")
    lpips = pivot(df, model, nfe_axis, "lpips_mean")
    nfe_a = nfe_mean_grid(df, model, nfe_axis)
    draw_heatmap(axes[0], fid, nfe_axis, "FID ↓", "Reds_r", True, "{:.2f}", nfe_a)
    draw_heatmap(axes[1], is_m, nfe_axis, "IS ↑", "Greens", False, "{:.2f}")
    draw_heatmap(axes[2], lpips, nfe_axis, "LPIPS ↓", "Blues_r", True, "{:.3f}")
    fig.suptitle(suptitle, fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_combined(df, out_path):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    for row, (model, nfe_axis, label) in enumerate([
        ("sd15", SD15_NFE, "SD1.5 (score-CFG)"),
        ("rf",   RF_NFE,   "RF InstaFlow-0.9B (velocity-CFG)"),
    ]):
        fid = pivot(df, model, nfe_axis, "fid")
        is_m = pivot(df, model, nfe_axis, "is_mean")
        lpips = pivot(df, model, nfe_axis, "lpips_mean")
        nfe_a = nfe_mean_grid(df, model, nfe_axis)
        draw_heatmap(axes[row, 0], fid, nfe_axis, f"{label} — FID ↓", "Reds_r", True, "{:.2f}", nfe_a)
        draw_heatmap(axes[row, 1], is_m, nfe_axis, f"{label} — IS ↑", "Greens", False, "{:.2f}")
        draw_heatmap(axes[row, 2], lpips, nfe_axis, f"{label} — LPIPS ↓", "Blues_r", True, "{:.3f}")
    fig.suptitle("NFE x CFG ablation (N=200, seed=42, A100 fp16). "
                 "Bold cell = best per panel. (nfe=...) = NFECounter actual mean.",
                 fontsize=12, y=1.005)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    df = pd.read_csv(CSV)
    print(f"loaded {len(df)} rows from {CSV.relative_to(REPO)}")
    paths = []
    paths.append(plot_model(df, "sd15", SD15_NFE,
                            OUT_DIR / "nfe_cfg_heatmap_sd15.png",
                            "SD1.5 (score-CFG) — NFE × CFG ablation, seed=42, N=200"))
    paths.append(plot_model(df, "rf", RF_NFE,
                            OUT_DIR / "nfe_cfg_heatmap_rf.png",
                            "RF InstaFlow-0.9B (velocity-CFG) — NFE × CFG ablation, seed=42, N=200"))
    paths.append(plot_combined(df, OUT_DIR / "nfe_cfg_heatmap.png"))
    for p in paths:
        size_kb = p.stat().st_size / 1024
        print(f"  wrote {p.relative_to(REPO)}  ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
