"""
plot_trajectory_diagram.py — Slide 5 (이론 Framework) 개념 도식.

velocity field 직선 궤적(RF, π0→π1) vs score 곡선 궤적(SD1.5) 대비.
※ 개념(schematic) 도식이며 실측 데이터 plot 이 아니다. 두 모델군의
   생성 궤적 형태 차이(velocity = 1회 직선 적분 vs score = 다단계 곡선 적분)를
   직관적으로 보여주기 위한 발표용 시각자료.

출력: outputs/trajectory_velocity_vs_score.png (투명 배경, 다크 테마 슬라이드용)
색상: Slide 4 타임라인과 일관 — score=녹(#34D399), velocity=적(#F87171).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

# --- 한글 폰트 (macOS) ---
FONT_PATH = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
fp = fm.FontProperties(fname=FONT_PATH)
fp_b = fm.FontProperties(fname=FONT_PATH, weight="bold")

# --- 색상 (다크 테마 대비) ---
C_SCORE = "#34D399"   # SD1.5 (score) — 곡선
C_VEL = "#F87171"     # RF (velocity) — 직선
C_TEXT = "#E5E7EB"
C_MUTED = "#9CA3AF"
C_NODE_EDGE = "#6B7280"

OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

fig, ax = plt.subplots(figsize=(11, 3.1))
ax.set_xlim(-0.18, 1.18)
ax.set_ylim(0.05, 1.05)
ax.axis("off")

x0, x1 = 0.0, 1.0
ymid = 0.42

# --- 노드: π0 (얼굴) / π1 (만화) ---
def node(x, pi_label, kr_label):
    box = FancyBboxPatch((x - 0.075, ymid - 0.075), 0.15, 0.15,
                         boxstyle="round,pad=0.012,rounding_size=0.03",
                         linewidth=1.4, edgecolor=C_NODE_EDGE,
                         facecolor="#111827", alpha=0.9, zorder=5)
    ax.add_patch(box)
    ax.text(x, ymid + 0.005, pi_label, ha="center", va="center",
            fontsize=15, color=C_TEXT, zorder=6)  # mathtext
    ax.text(x, ymid - 0.155, kr_label, ha="center", va="center",
            fontsize=11, color=C_MUTED, fontproperties=fp, zorder=6)

node(x0, r"$\pi_0$", "얼굴 사진")
node(x1, r"$\pi_1$", "만화")

# --- velocity 직선 궤적 (RF) ---
ax.annotate("", xy=(x1 - 0.085, ymid), xytext=(x0 + 0.085, ymid),
            arrowprops=dict(arrowstyle="-|>", color=C_VEL, lw=2.6,
                            shrinkA=0, shrinkB=0), zorder=4)
ax.text(0.5, ymid - 0.075, "RF (velocity): 직선 궤적 · 1-step 적분",
        ha="center", va="top", fontsize=10.5, color=C_VEL,
        fontproperties=fp_b, zorder=6)

# --- score 곡선 궤적 (SD1.5) ---
t = np.linspace(0.0, 1.0, 300)
# 양끝(π0,π1)에서 ymid, 중간은 위로 부풀며 잔물결 (다단계 적분의 곡선성)
yc = ymid + 0.40 * np.sin(np.pi * t) + 0.055 * np.sin(5 * np.pi * t)
# 노드 박스와 겹치지 않도록 양끝 약간 잘라 그림
mask = (t > 0.06) & (t < 0.94)
ax.plot(t[mask], yc[mask], color=C_SCORE, lw=2.6, zorder=3,
        solid_capstyle="round")
# 곡선 진행 방향 화살표 (정점 직후 하강 구간)
ia = int(len(t) * 0.62)
ax.annotate("", xy=(t[ia + 6], yc[ia + 6]), xytext=(t[ia], yc[ia]),
            arrowprops=dict(arrowstyle="-|>", color=C_SCORE, lw=2.6),
            zorder=4)
ax.text(0.5, 0.5 + 0.40 + 0.10, "SD1.5 (score): 곡선 궤적 · 다단계 적분",
        ha="center", va="bottom", fontsize=10.5, color=C_SCORE,
        fontproperties=fp_b, zorder=6)

# --- t 축 라벨 ---
ax.text(x0, 0.12, r"$t=0$", ha="center", va="center", fontsize=11, color=C_MUTED)
ax.text(x1, 0.12, r"$t=1$", ha="center", va="center", fontsize=11, color=C_MUTED)
ax.annotate("", xy=(1.13, 0.12), xytext=(-0.13, 0.12),
            arrowprops=dict(arrowstyle="-|>", color="#4B5563", lw=1.0), zorder=1)
ax.text(1.15, 0.12, "t", ha="left", va="center", fontsize=10,
        color=C_MUTED, style="italic")

out_path = os.path.join(OUT_DIR, "trajectory_velocity_vs_score.png")
fig.savefig(out_path, dpi=200, bbox_inches="tight", pad_inches=0.12,
            transparent=True)
print("saved:", out_path)
