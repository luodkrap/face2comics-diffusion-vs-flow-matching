"""
plot_cfg_sweep_qualitative.py — SD1.5 CFG sweep 정성 변화 패널 (발표 슬라이드 추가용).

대표 샘플 2개(sample_idx ∈ {0, 2})를 SD1.5 w∈{1,3,5,7.5,12}로 배열.
score-CFG U자형(w=5 best 강조, w=12 over-guidance artifact)을 이미지로 직접 확인.
Slide 7/8 정량 곡선(cfg_vs_fid/is)의 정성 대응.

RF 는 제외: CFG sweep grid 는 RF 기본 NFE=18 이라 전 w RGB 노이즈(과적분 발산)로,
Slide 13(RF best NFE=2, under-stylization)과 표현이 충돌하기 때문. RF 정성은
Slide 13·14 에서 다룬다.

※ 실측 CFG sweep grid(04-sweep/outputs, seed=42)에서 추출 — 데이터 조작 없음.
출력: outputs/cfg_sweep_qualitative.png (투명 배경, 다크 슬라이드용)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from PIL import Image

FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
fp = fm.FontProperties(fname=FONT)
fp_b = fm.FontProperties(fname=FONT, weight="bold")

REPO = Path(__file__).resolve().parents[3]
SWEEP = REPO / "02-code/notebooks/04-sweep/outputs"
OUT = REPO / "02-code/notebooks/06-figures/outputs"
OUT.mkdir(parents=True, exist_ok=True)

COL_BOUNDS = [(10, 227), (257, 474), (504, 721), (751, 968), (998, 1215)]
ROW_FACE = (45, 261)
ROW_GEN = (268, 485)

SAMPLE_LIST = [0, 2]
W_LIST = [("1", "cfg1"), ("3", "cfg3"), ("5", "cfg5"), ("7.5", "cfg7p5"), ("12", "cfg12")]
BEST_W_IDX = 2  # w=5

C_TEXT = "#E5E7EB"
C_SCORE = "#34D399"
C_BORDER = "#374151"


def grid(name):
    return np.array(Image.open(SWEEP / name).convert("RGB"))


def crop(arr, sample, row):
    r0, r1 = ROW_GEN if row == "gen" else ROW_FACE
    c0, c1 = COL_BOUNDS[sample]
    return arr[r0:r1, c0:c1, :]


# 미리 grid 로드 (w별 1회)
sd_grids = {c: grid(f"sd15-{c}-seed42-grid.png") for _, c in W_LIST}
face_grid = grid("sd15-cfg5-seed42-grid.png")

nrow, ncol = len(SAMPLE_LIST), 1 + len(W_LIST)  # 2 × 6
fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.2, nrow * 2.5))

for r, sidx in enumerate(SAMPLE_LIST):
    # col 0 = 입력 얼굴
    ax = axes[r, 0]
    ax.imshow(crop(face_grid, sidx, "face"))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#6B7280"); s.set_linewidth(0.8)
    if r == 0:
        ax.set_title("입력 얼굴", fontproperties=fp, fontsize=11, color=C_TEXT)
    ax.text(-0.16, 0.5, f"샘플 {r + 1}", transform=ax.transAxes, ha="right",
            va="center", fontproperties=fp_b, fontsize=11, color=C_TEXT)
    # col 1.. = SD1.5 w별 출력
    for c, (wlab, ckey) in enumerate(W_LIST):
        ax = axes[r, c + 1]
        ax.imshow(crop(sd_grids[ckey], sidx, "gen"))
        ax.set_xticks([]); ax.set_yticks([])
        if r == 0:
            ax.set_title(f"$w={wlab}$", fontsize=11, color=C_TEXT)
        is_best = (c == BEST_W_IDX)
        col = C_SCORE if is_best else C_BORDER
        lw = 3.2 if is_best else 0.8
        for s in ax.spines.values():
            s.set_color(col); s.set_linewidth(lw)
        if is_best and r == 0:
            ax.text(0.5, -0.10, "best (U자형 최저 FID)", transform=ax.transAxes,
                    ha="center", va="top", fontproperties=fp_b, fontsize=8.5,
                    color=C_SCORE)

fig.subplots_adjust(left=0.10, right=0.99, top=0.91, bottom=0.05,
                    wspace=0.06, hspace=0.10)
out = OUT / "cfg_sweep_qualitative.png"
fig.savefig(out, dpi=160, bbox_inches="tight", transparent=True)
plt.close(fig)
print("saved:", out, f"({out.stat().st_size / 1024:.1f} KB)")
