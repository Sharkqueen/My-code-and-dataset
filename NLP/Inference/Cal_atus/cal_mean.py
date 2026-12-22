# -*- coding: utf-8 -*-
"""
按年份计算 UsualHours / distance_to_work / actseq 的均值与标准差，并绘制趋势图
输入: E:\AUTS\atus_2003_2025_data_final_v2.csv
输出: E:\AUTS\yearly_stats_2003_2025.csv + 三张趋势图 PNG
"""

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

IN_CSV  = r"E:\AUTS\atus_2003_2025_data_final_attention_v0.csv"
OUT_CSV = r"E:\AUTS\yearly_stats_2003_2025_attention_v0.csv"
OUT_PNG = r"E:\AUTS\yearly_trend_{col}_attention_v0.png"

TARGET_COLS = ["UsualHours", "distance_to_work", "actseq"]
CN_LABELS = {
    "UsualHours":       "Usual working hours (h/week)",
    "distance_to_work": "Distance to work (cosine radius)",
    "actseq":           "Actseq (activity-sequence metric)",
}

# ---------- 1. 分年统计 ----------
df = pd.read_csv(IN_CSV, encoding="utf-8-sig")

stats = (
    df.groupby("Year")[TARGET_COLS]
      .agg(["mean", "std", "count"])
)
stats.columns = [f"{c}_{s}" for c, s in stats.columns]
stats = stats.reset_index()

for c in TARGET_COLS:
    stats[f"{c}_mean(sd)"] = stats[f"{c}_mean"].round(5).astype(str) \
                             + " (" + stats[f"{c}_std"].round(5).astype(str) + ")"

stats.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print(stats[["Year"] + [f"{c}_mean(sd)" for c in TARGET_COLS]].to_string(index=False))
print(f"\n-> {OUT_CSV}")

# ---------- 2. 趋势图（均值线 + 标准差阴影带） ----------
plt.rcParams["font.family"] = "SimHei"      # 中文标签；报错可改 "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

for col in TARGET_COLS:
    fig, ax = plt.subplots(figsize=(8, 4.5))

    m, s = stats[f"{col}_mean"], stats[f"{col}_std"].fillna(0)
    x = stats["Year"]

    ax.plot(x, m, marker="o", ms=4, lw=1.8, color="#1f77b4", label="yearly mean")
    ax.fill_between(x, m - s, m + s, color="#1f77b4", alpha=0.18, label="±1 SD")

    # 线性趋势参考线（对应论文“逐年收紧/加速”的判断）
    z = np = __import__("numpy")
    coef = z.polyfit(x, m, deg=1)
    ax.plot(x, z.polyval(coef, x), ls="--", lw=1.2, color="#d62728",
            label=f"trend: slope={coef[0]:.2e}")

    ax.set_title(f"{CN_LABELS[col]} — yearly trend 2003–2025")
    ax.set_xlabel("Year")
    ax.set_ylabel(CN_LABELS[col])
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out = OUT_PNG.format(col=col)
    fig.savefig(out, dpi=200)
    print("图已保存 ->", out)

# ---------- 3. 三合一对比图（可选，直接看三指标同框） ----------
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True)
for ax, col in zip(axes, TARGET_COLS):
    m, s = stats[f"{col}_mean"], stats[f"{col}_std"].fillna(0)
    ax.plot(stats["Year"], m, marker="o", ms=3, lw=1.6, color="#1f77b4")
    ax.fill_between(stats["Year"], m - s, m + s, color="#1f77b4", alpha=0.18)
    ax.set_title(CN_LABELS[col], fontsize=10)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Yearly mean")
fig.suptitle("Pace-of-life indicators, 2003–2025", y=1.02)
fig.tight_layout()
fig.savefig(r"E:\AUTS\yearly_trend_combined.png", dpi=200, bbox_inches="tight")
print("图已保存 -> E:\\AUTS\\yearly_trend_combined.png")