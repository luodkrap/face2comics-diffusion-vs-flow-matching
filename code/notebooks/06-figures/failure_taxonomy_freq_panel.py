"""Failure-mode frequency panel — §IV §D / §V Discussion supporting figure.

Two-panel quantitative summary of `sample-inventory.csv` (N=50 stratified
validation pairs):

  Panel A — CFG × primary_label heatmap (SD1.5 only, n=25)
            Visualizes how the SD1.5 failure profile changes with guidance
            strength; complements §IV §B U-curve / §D narrative on cfg=12
            structural_artifact spike.

  Panel B — Model × primary_label stacked bar (SD1.5 vs RF, n=25 each)
            Direct juxtaposition: SD1.5's diverse acceptable / drift /
            artifact mix vs RF's mono-failure (25/25 structural_artifact).

The notebook-style 5×2 triplet panel from figure-template.md §1-A would
require GT comic images and a 3-up per cell, which is deferred to the
Colab-side qualitative_comparison.ipynb workflow. This script produces the
quantitative companion piece that lives alongside the §IV §C qualitative
figure.

Run:
    python 02-code/notebooks/06-figures/failure_taxonomy_freq_panel.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
CSV = REPO / "01-research/experiments/failure-taxonomy/sample-inventory.csv"
OUT = REPO / "02-code/notebooks/06-figures/outputs"
OUT.mkdir(parents=True, exist_ok=True)

LABEL_ORDER = [
    "acceptable",
    "identity_drift",
    "structural_artifact",
    "color_desat",
    "line_style_mismatch",
    "background_corruption",
]
LABEL_DISPLAY = {
    "acceptable":            "acceptable",
    "identity_drift":        "identity\ndrift",
    "structural_artifact":   "structural\nartifact",
    "color_desat":           "color\ndesat",
    "line_style_mismatch":   "line\nstyle mis.",
    "background_corruption": "background\ncorruption",
}
LABEL_COLORS = {
    "acceptable":            "#4daf4a",   # green
    "identity_drift":        "#ff7f00",   # orange
    "structural_artifact":   "#e41a1c",   # red
    "color_desat":           "#984ea3",   # purple
    "line_style_mismatch":   "#a65628",   # brown
    "background_corruption": "#377eb8",   # blue
}
CFG_ORDER = ["1", "3", "5", "7.5", "12"]


def panel_a(ax, df: pd.DataFrame) -> None:
    sd = df[df["model"] == "sd15"]
    table = sd.pivot_table(
        index="cfg", columns="primary_label", values="row_id",
        aggfunc="count", fill_value=0,
    )
    # Force full label / cfg axes (some columns may be missing entirely)
    for lab in LABEL_ORDER:
        if lab not in table.columns:
            table[lab] = 0
    table = table.reindex(index=CFG_ORDER)[LABEL_ORDER].fillna(0).astype(int)

    im = ax.imshow(table.values, cmap="Reds", aspect="auto", vmin=0, vmax=5)
    ax.set_xticks(range(len(LABEL_ORDER)))
    ax.set_xticklabels([LABEL_DISPLAY[l] for l in LABEL_ORDER], fontsize=9)
    ax.set_yticks(range(len(CFG_ORDER)))
    ax.set_yticklabels([f"cfg={c}" for c in CFG_ORDER])
    ax.set_title("Panel A — SD1.5: CFG × primary_label count (n=25)",
                 fontsize=11)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = int(table.values[i, j])
            color = "white" if v >= 3 else "black"
            ax.text(j, i, str(v), ha="center", va="center",
                    fontsize=10, color=color,
                    fontweight="bold" if v == 5 else "normal")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def panel_b(ax, df: pd.DataFrame) -> None:
    counts = (
        df.groupby(["model", "primary_label"]).size().unstack(fill_value=0)
    )
    for lab in LABEL_ORDER:
        if lab not in counts.columns:
            counts[lab] = 0
    counts = counts[LABEL_ORDER]
    models = ["sd15", "rf"]
    counts = counts.reindex(models).fillna(0).astype(int)
    bottoms = np.zeros(len(models))
    for lab in LABEL_ORDER:
        vals = counts[lab].values
        ax.bar(models, vals, bottom=bottoms,
               label=LABEL_DISPLAY[lab].replace("\n", " "),
               color=LABEL_COLORS[lab], edgecolor="white")
        # Annotate non-zero segments
        for i, v in enumerate(vals):
            if v > 0:
                ax.text(i, bottoms[i] + v / 2, str(v), ha="center", va="center",
                        fontsize=10, color="white", fontweight="bold")
        bottoms += vals
    display_names = {"sd15": "SD1.5", "rf": "RF InstaFlow"}
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([f"{display_names[m]}\n(n={int(counts.loc[m].sum())})"
                        for m in models])
    ax.set_ylabel("primary_label count")
    ax.set_ylim(0, 28)
    ax.set_title("Panel B — Model × primary_label (n=25 per model)", fontsize=11)
    ax.legend(loc="upper right", fontsize=8, ncol=1, framealpha=0.95)


def main() -> None:
    df = pd.read_csv(CSV, dtype={"cfg": str})
    print(f"loaded {len(df)} rows from {CSV.relative_to(REPO)}")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5),
                             gridspec_kw={"width_ratios": [1.4, 1.0]})
    panel_a(axes[0], df)
    panel_b(axes[1], df)
    fig.suptitle(
        "Failure-mode frequency panel — N=50 stratified val subset (5 CFG × 2 models × 5 samples)",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    out = OUT / "failure_taxonomy_freq_panel.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}  ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
