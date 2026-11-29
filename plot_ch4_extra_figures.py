"""Extra figures for report chapter 4 (reads existing CSV outputs only; no retraining).

Outputs (new files, existing figures are not overwritten):
  figures/coverage_calibration_nominal.png  nominal vs actual coverage, y axis from 30%
  figures/ensemble_coverage_paired.png      Bootstrap vs MC dropout 90% coverage, paired by split
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs"
FIG = OUT / "figures"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#8a8a85",
    "axes.labelcolor": "#2b2b28",
    "xtick.color": "#55554f",
    "ytick.color": "#55554f",
})

INK, MUTED, GRID = "#2b2b28", "#8a8a85", "#e6e5e0"
# Fixed categorical order (validated: adjacent CVD dE >= 9; markers/line styles give secondary encoding)
LOSSES = [("mse", "均方误差基线", "#2a78d6", "o", "-"),
          ("gaussian", "高斯", "#eb6834", "s", "-"),
          ("laplace", "拉普拉斯", "#1baf7a", "^", "--"),
          ("student_t", "Student-t", "#eda100", "D", "-.")]
DATASETS = [("diabetes", "糖尿病"), ("california_housing", "加州房价")]
STRUCTS = [("linear", "线性模型"), ("mlp", "神经网络")]
LEVELS = [0.50, 0.80, 0.90, 0.95]


def calibration():
    r = pd.read_csv(OUT / "base_results.csv")
    r = r[r.split == "test"]
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.6), sharex=True, sharey=True)
    for i, (st, st_name) in enumerate(STRUCTS):
        for j, (ds, ds_name) in enumerate(DATASETS):
            ax = axes[i, j]
            ax.plot([0.3, 1.0], [0.3, 1.0], color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
            ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
            for key, name, color, mk, ls in LOSSES:
                g = r[(r.dataset == ds) & (r.structure == st) & (r.loss == key)]
                ys = [g[f"coverage_{int(l*100)}"].mean() for l in LEVELS]
                ax.plot(LEVELS, ys, color=color, lw=2, ls=ls, marker=mk, ms=7,
                        mec="white", mew=1.2, label=name, zorder=3)
                if ds == "diabetes" and st == "mlp" and key == "laplace":
                    ax.annotate(f"{ys[0]*100:.1f}%", xy=(0.5, ys[0]), xytext=(0.56, 0.33),
                                color=INK, fontsize=9,
                                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
            ax.set_title(f"{ds_name} · {st_name}", color=INK, fontsize=11)
            ax.set_xlim(0.45, 0.98); ax.set_ylim(0.30, 1.0)
            ax.set_xticks(LEVELS); ax.set_xticklabels([f"{int(l*100)}%" for l in LEVELS])
            ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
            ax.set_yticklabels([f"{int(v*100)}%" for v in ax.get_yticks()])
            if i == 1: ax.set_xlabel("标称覆盖率")
            if j == 0: ax.set_ylabel("实际覆盖率")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "coverage_calibration_nominal.png", dpi=200)
    plt.close(fig)


def paired():
    b = pd.read_csv(OUT / "bootstrap_summary.csv")
    m = pd.read_csv(OUT / "mc_dropout_summary.csv")
    x = b[b.structure == "mlp"][["dataset", "seed", "coverage_90"]].merge(
        m[["dataset", "seed", "coverage_90"]], on=["dataset", "seed"], suffixes=("_b", "_m"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    for ax, (ds, ds_name) in zip(axes, DATASETS):
        g = x[x.dataset == ds].sort_values("seed")
        ax.axhline(0.90, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(-0.42, 0.90, "标称90%", va="bottom", ha="left", fontsize=9, color=MUTED)
        for _, row in g.iterrows():
            ax.plot([0, 1], [row.coverage_90_b, row.coverage_90_m], color="#b9b8b1", lw=1.4, zorder=2)
            ax.scatter([0, 1], [row.coverage_90_b, row.coverage_90_m], s=36, color="#8a8a85",
                       edgecolor="white", linewidth=1, zorder=3)
        mb, mm = g.coverage_90_b.mean(), g.coverage_90_m.mean()
        # seed labels on the right, spread vertically so they never collide
        ys = sorted([(row.coverage_90_m, int(row.seed)) for _, row in g.iterrows()])
        span = (max(g.coverage_90_b.max(), g.coverage_90_m.max(), 0.9) - min(g.coverage_90_b.min(), g.coverage_90_m.min(), 0.9))
        gap = span * 0.07; placed = []
        for y, sd in ys:
            yy = y if not placed or y - placed[-1] >= gap else placed[-1] + gap
            placed.append(yy)
            ax.text(1.06, yy, str(sd), va="center", fontsize=8, color=MUTED)
        ax.plot([0, 1], [mb, mm], color="#2a78d6", lw=2.5, zorder=4)
        ax.scatter([0, 1], [mb, mm], s=70, color="#2a78d6", edgecolor="white", linewidth=1.5, zorder=5,
                   label="四次划分均值")
        ax.text(-0.08, mb, f"{mb*100:.1f}%", ha="right", va="center", fontsize=10, color=INK, fontweight="bold")
        ax.annotate(f"{mm*100:.1f}%", xy=(1, mm), xytext=(1.30, mm), ha="left", va="center",
                    fontsize=10, color=INK, fontweight="bold")
        ax.set_xlim(-0.45, 1.75); ax.set_xticks([0, 1]); ax.set_xticklabels(["Bootstrap", "MC dropout"])
        lo = min(g.coverage_90_b.min(), g.coverage_90_m.min()); hi = max(g.coverage_90_b.max(), g.coverage_90_m.max())
        pad = 0.012
        ax.set_ylim(min(lo, 0.90) - pad, max(hi, 0.90) + pad)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
        ax.grid(True, axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.set_title(f"{ds_name}（神经网络）", color=INK, fontsize=11)
        ax.set_ylabel("90%区间实际覆盖率")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="#b9b8b1", marker="o", mfc="#8a8a85", mec="white", lw=1.4))
    l.append("单次划分（右侧数字为随机种子）")
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "ensemble_coverage_paired.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    calibration()
    paired()
    print("saved", FIG / "coverage_calibration_nominal.png", FIG / "ensemble_coverage_paired.png")
