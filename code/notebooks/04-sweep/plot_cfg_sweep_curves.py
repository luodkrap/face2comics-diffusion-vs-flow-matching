"""CFG sweep response curves — standalone FID version + IS version.

Addresses TA Phase 3 feedback (2026-06-01): the CFG sweep explanation should
come with a figure; provide a FID version AND a separate IS version (TA: "This
version is FID score, please consider another version for IS score, because you
mentioned it in the report").

Input  : 02-code/notebooks/04-sweep/sweep_results.csv
         (10 rows = {sd15, rf} × CFG {1, 3, 5, 7.5, 12}, seed=42, N=200).
Output : 02-code/notebooks/04-sweep/outputs/
           cfg_vs_fid.png   (FID vs w, both models, best cell marked)
           cfg_vs_is.png    (IS vs w, both models, is_std error bars)

SD1.5 (score-CFG) = solid; RF InstaFlow (velocity-CFG) = dashed.
The existing 3-panel cfg_vs_metrics.png (FID/IS/LPIPS combined) is retained for
§IV §B; these two single-metric figures follow the TA-proposed format.

Run:
    python 02-code/notebooks/04-sweep/plot_cfg_sweep_curves.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
CSV = REPO / "02-code/notebooks/04-sweep/sweep_results.csv"
OUT_DIR = REPO / "02-code/notebooks/04-sweep/outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SD_COLOR = "#1f4e79"  # score-based (SD1.5)
RF_COLOR = "#9e2a2b"  # velocity-based (RF)


def _series(df: pd.DataFrame, model: str, metric: str):
    sub = df[df["model"] == model].sort_values("cfg_scale")
    return sub["cfg_scale"].to_numpy(), sub[metric].to_numpy()


def plot_fid(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for model, color, ls, label in [
        ("sd15", SD_COLOR, "-", "SD1.5 (score-CFG)"),
        ("rf", RF_COLOR, "--", "RF InstaFlow (velocity-CFG)"),
    ]:
        w, fid = _series(df, model, "fid")
        ax.plot(w, fid, color=color, linestyle=ls, marker="o", lw=2, label=label)
        # mark best (min) cell
        i = fid.argmin()
        ax.scatter([w[i]], [fid[i]], s=140, facecolors="none",
                   edgecolors=color, linewidths=2.2, zorder=5)
        ax.annotate(f"{fid[i]:.1f}", (w[i], fid[i]),
                    textcoords="offset points", xytext=(6, 8),
                    color=color, fontweight="bold", fontsize=9)
    ax.set_xlabel("CFG scale  $w$")
    ax.set_ylabel("FID  (lower is better)")
    ax.set_title("CFG sweep — FID response")
    ax.set_xticks([1, 3, 5, 7.5, 12])
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = OUT_DIR / "cfg_vs_fid.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_is(df: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for model, color, ls, label in [
        ("sd15", SD_COLOR, "-", "SD1.5 (score-CFG)"),
        ("rf", RF_COLOR, "--", "RF InstaFlow (velocity-CFG)"),
    ]:
        w, is_mean = _series(df, model, "is_mean")
        _, is_std = _series(df, model, "is_std")
        ax.errorbar(w, is_mean, yerr=is_std, color=color, linestyle=ls,
                    marker="s", lw=2, capsize=3, label=label)
    # mode-collapse reference line at IS = 1
    ax.axhline(1.0, color="grey", lw=1, ls=":", alpha=0.7)
    ax.annotate("IS = 1 (mode collapse)", (12, 1.0),
                textcoords="offset points", xytext=(-4, 6),
                ha="right", color="grey", fontsize=8)
    ax.set_xlabel("CFG scale  $w$")
    ax.set_ylabel("Inception Score  (higher is better)")
    ax.set_title("CFG sweep — IS response")
    ax.set_xticks([1, 3, 5, 7.5, 12])
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = OUT_DIR / "cfg_vs_is.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    df = pd.read_csv(CSV)
    fid_path = plot_fid(df)
    is_path = plot_is(df)
    print(f"wrote {fid_path.relative_to(REPO)}")
    print(f"wrote {is_path.relative_to(REPO)}")


if __name__ == "__main__":
    main()
