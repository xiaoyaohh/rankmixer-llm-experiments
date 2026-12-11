"""Rebuild the best verified validation AUC for the two RankMixer searches."""

from pathlib import Path
import json
import os

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MultipleLocator


HERE = Path(__file__).resolve().parent


def main():
    runs = json.loads((HERE.parent / "results/trajectory.json").read_text(encoding="utf-8"))
    if runs[0]["baseline"] != runs[1]["baseline"]:
        raise ValueError("The runs used different baseline AUCs")
    font_path = os.environ.get("RANKMIXER_FONT")
    regular = FontProperties(fname=font_path) if font_path else FontProperties(family=["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"])
    bold = regular.copy()
    bold.set_weight("bold")
    plt.rcParams.update({"figure.facecolor": "#fcfdfe", "axes.facecolor": "#fcfdfe",
                         "font.size": 10, "text.color": "#1d2833", "axes.unicode_minus": False})
    fig, (ax, rug) = plt.subplots(2, 1, figsize=(11.8, 6.4), sharex=True,
                                  gridspec_kw={"height_ratios": [4.7, 0.72], "hspace": 0.10})
    fig.subplots_adjust(left=0.105, right=0.894, top=0.785, bottom=0.195)
    fig.text(0.105, 0.935, "两套 Agent 的 RankMixer 搜索轨迹", fontproperties=bold, fontsize=23)
    fig.text(0.105, 0.887, "Criteo-5M 公开验证集  ·  50 万条样本  ·  训练种子 2024  ·  每组预算 6 小时",
             fontproperties=regular, fontsize=11, color="#546271")
    baseline = runs[0]["baseline"]
    ax.axhline(baseline, color="#6b7581", linewidth=1.25, linestyle=(0, (5, 4)), zorder=1)
    ax.annotate("原版  0.788228", (0, baseline), (6, -12), textcoords="offset points",
                color="#566473", fontproperties=regular, fontsize=10)

    for index, run in enumerate(runs):
        records = run["records"]
        minutes, scores, _ = zip(*records)
        stroke, marker = run["color"], ("s" if index == 0 else "o")
        ax.step([minutes[0], *minutes, run["duration"]], [baseline, *scores, scores[-1]],
                where="post", color=stroke, linewidth=2.35, zorder=3, label=run["name"])
        ax.scatter(minutes, scores, marker=marker, c=stroke, s=24, edgecolors="white", linewidth=0.55, zorder=4)
        ax.annotate(f"{scores[-1]:.6f}", (run["duration"], scores[-1]),
                    (7 if index == 0 else 10, -12 if index == 0 else 6),
                    textcoords="offset points", color=stroke, fontweight="semibold", fontsize=10,
                    annotation_clip=False)
        track = index
        rug.eventplot([run["completed"]], lineoffsets=track, linelengths=0.59,
                      linewidths=1.25, colors=[stroke], alpha=0.74)
        rug.annotate(f"{len(run['completed'])} 次", (360, track), (5, 0), textcoords="offset points",
                     va="center", fontsize=10, color=stroke, fontproperties=regular,
                     annotation_clip=False)

    codex = runs[1]
    for idx, label, offset in ((0, "24 分钟 · 带符号对数变换", (12, 13)),
                               (-1, "222 分钟 · AdamW 学习率降至 0.0005", (-27, 14))):
        minute, score, _ = codex["records"][idx]
        ax.annotate(label, (minute, score), offset, textcoords="offset points", fontsize=9,
                    fontproperties=regular, color=codex["color"],
                    arrowprops={"arrowstyle": "-", "color": codex["color"], "lw": 0.84})
    runner = runs[0]
    minute, score, _ = next(point for point in runner["records"] if point[2] == "trial_031")
    ax.annotate("287 分钟 · 拼接门控最大值", (minute, score), (12, -39),
                textcoords="offset points", fontsize=9, fontproperties=regular, color=runner["color"],
                arrowprops={"arrowstyle": "-", "color": runner["color"], "lw": 0.84})

    legend = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.014), ncol=2, frameon=False,
                       handlelength=2.8, columnspacing=1.7, borderpad=0, fontsize=10.5)
    legend.set_zorder(10)
    ax.set(xlim=(0, 360), ylim=(0.78765, 0.7946))
    ax.set_ylabel("截至当时的最佳验证 AUC", fontproperties=regular, labelpad=11)
    ax.set_yticks([0.788, 0.789, 0.790, 0.791, 0.792, 0.793, 0.794])
    ax.yaxis.set_major_formatter("{x:.3f}")
    ax.grid(axis="both", color="#e1e7ec", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=7, colors="#465463")
    ax.tick_params(axis="x", which="both", bottom=False)
    rug.set_yticks([0, 1], labels=["runner.py", "Codex CLI"])
    rug.set_ylim(-0.53, 1.53)
    rug.tick_params(axis="y", length=0, pad=8, colors="#465463", labelsize=9)
    rug.tick_params(axis="x", length=0, pad=7, colors="#465463")
    rug.xaxis.set_major_locator(MultipleLocator(60))
    rug.xaxis.set_minor_locator(MultipleLocator(30))
    rug.tick_params(which="minor", axis="x", length=3, color="#b9c5cf")
    rug.grid(axis="x", color="#e1e7ec", linewidth=0.8)
    rug.set_xlabel("从实验启动起算的时间（分钟）", fontproperties=regular, labelpad=10)
    for axis in (ax, rug):
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color("#c5cfd8")
    fig.text(0.105, 0.075, "阶梯线在完整复评刷新最佳时上升。下方每条短竖线代表一次完成的完整复评。",
             fontproperties=regular, fontsize=9, color="#546271")
    fig.text(0.105, 0.043, "时间根据秒级启动记录和复评事件时间戳计算。两条线均截至各自实际结束时间。",
             fontproperties=regular, fontsize=9, color="#546271")
    fig.savefig(HERE.parent / "docs/rankmixer_trajectory.png", dpi=240)
    for run in runs:
        first, best = run["records"][0], run["records"][-1]
        print(f"{run['name']}: {len(run['completed'])} full, {len(run['records'])} improvements, "
              f"first improvement {first[0]:.3f} min, best {best[1]:.9f} at {best[0]:.3f} min")


if __name__ == "__main__":
    main()
