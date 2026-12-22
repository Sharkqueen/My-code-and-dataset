# -*- coding: utf-8 -*-
"""
论文式分层回归（线性混合效应模型, MLM）
参照: Weaving Behavioral Cocoons in Modern Life (2003-2020) Table 2

设计（按你的要求调整）：
- 三个结局变量各建一个模型: UsualHours / distance_to_work / actseq
- Level-1（个人层）: Age, Education, Income(直接用 HUFAMINC 数值), Female(PESEX),
                     Employed(PEMLR), 5 个媒体使用变量
- Level-2（年份层）: 失业率、CPI（来自两张外部表，按年合并）
- 跨层交互: 5 媒体 × 失业率 + 5 媒体 × CPI（成分变量总均值中心化）
- 分组: 按年份随机截距（日记嵌套于年份）
- 论文中的 Asian/Black/Hispanic 未提供，不加入
- Income-low / Income-medium 不再分组，直接用 HUFAMINC 数值列

依赖: pip install pandas numpy statsmodels
"""

import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# ============ 路径 ============
MAIN_CSV = r"E:\AUTS\atus_2003_2025_data_final_attention_v0 - 副本.csv"
UNEMP_CSV = r"E:\AUTS\Unemployed rate of US2003-2025.csv"
CPI_CSV  = r"E:\AUTS\CPI of US2003-2025.csv"
OUT_CSV  = r"E:\AUTS\mlm_results_2003_2025.csv"

# ============ 1. 读入个人层数据 ============
df = pd.read_csv(MAIN_CSV, encoding="utf-8-sig")

# 媒体使用列重命名为可读名（单位：当天分钟）
MEDIA_COLS = {
    "t020904": "EmailHousework",     # 家务发邮件
    "t150101": "CompVolunteer",      # 志愿用电脑
    "t120303": "TVLeisure",          # 休闲看电视
    "t120305": "RadioLeisure",       # 休闲听广播
    "t120308": "CompLeisure",        # 休闲用电脑
}
df = df.rename(columns=MEDIA_COLS)
media_vars = list(MEDIA_COLS.values())

# ---- 个人层协变量 ----
df["Age"]       = pd.to_numeric(df["PRTAGE"], errors="coerce")
df["Education"] = pd.to_numeric(df["PEEDUCA"], errors="coerce")   # 31-46 有序码，直接当连续用
df["Income"]    = pd.to_numeric(df["HUFAMINC"], errors="coerce")  # ★ 按你的要求直接用数值
# PESEX 取值 0/1：若你的重编码是 1=女性，则下方系数即“女性效应”；如相反请翻转
df["Female"]    = pd.to_numeric(df["PESEX"], errors="coerce")
# PEMLR: 1=在职工人 2=有工作但未上班 → 在职；其余(失业/非劳动力)=0
df["Employed"]  = df["PEMLR"].isin([1, 2]).astype(int)

# ---- 缺失处理：PEHRUSLT = -1 表示缺失 → UsualHours 置 NaN，各模型各自 dropna ----
df["UsualHours"] = df["UsualHours"].where(df["UsualHours"] > 0)

# ============ 2. 读入并合并年份层变量 ============
unemp = pd.read_csv(UNEMP_CSV, encoding="utf-8-sig")
unemp["year"] = unemp["year"].astype(int)
# 失业率形如 "6%" → 数值 6.0
unemp["UnemploymentRate"] = (unemp["Unemployed rate"].astype(str)
                             .str.replace("%", "", regex=False)
                             .str.strip().astype(float))

cpi = pd.read_csv(CPI_CSV, encoding="utf-8-sig")
cpi = cpi.rename(columns={"year": "year", "CPI": "CPI"})
cpi["year"] = pd.to_numeric(cpi["year"], errors="coerce").astype("Int64")
cpi["CPI"] = pd.to_numeric(cpi["CPI"], errors="coerce")
cpi = cpi[["year", "CPI"]].dropna()

df = df.merge(unemp[["year", "UnemploymentRate"]], left_on="Year", right_on="year", how="left")
df = df.merge(cpi, left_on="Year", right_on="year", how="left", suffixes=("", "_cpi"))
df = df.drop(columns=["year", "year_cpi"], errors="ignore")

# ============ 3. 中心化与标准化（交互项成分，论文的做法） ============
# 个人层与媒体变量：总均值中心化
CENTER_VARS = ["Age", "Education", "Income"] + media_vars
for v in CENTER_VARS:
    df[v + "_c"] = df[v] - df[v].mean()

# 年份层变量：z 标准化（中心化 + 除以标准差）
# ★ 原因：失业率/CPI 是年份层常量，原始量纲大、与年份随机截距近共线，
#   容易导致个别系数的 SE 算不出（NaN）。标准化后数值条件大幅改善。
for v in ["UnemploymentRate", "CPI"]:
    df[v + "_c"] = (df[v] - df[v].mean()) / df[v].std()

# 共线诊断：两个宏观序列的相关性（|r|>0.7 时主效应解释要谨慎）
r_macro = df[["UnemploymentRate", "CPI"]].dropna().corr().iloc[0, 1]
print(f"[诊断] 失业率与 CPI 的年份序列相关系数 r = {r_macro:.3f}")

# ============ 4. 组装公式（跨层交互 = 5媒体 × 失业率 + 5媒体 × CPI） ============
LEVEL1 = ["Age_c", "Education_c", "Income_c", "Female", "Employed"] + [m + "_c" for m in media_vars]
LEVEL2 = ["UnemploymentRate_c", "CPI_c"]
INTERACT = ([f"{m}_c:UnemploymentRate_c" for m in media_vars]
            + [f"{m}_c:CPI_c" for m in media_vars])

OUTCOMES = ["UsualHours", "distance_to_work", "actseq"]

# ============ 5. 手动选择要跑的模型 ============
# 三种选择方式：
#   a) 命令行参数:  python mlm_regression_model.py 2 3     （跑第2、3个模型）
#   b) 运行时输入:  提示输入编号，逗号分隔，直接回车 = 全部
#   c) 改这里:      OUTCOMES_TO_RUN = ["distance_to_work"]  （写死指定）
OUTCOMES_TO_RUN = None   # None = 走命令行/交互输入

if OUTCOMES_TO_RUN is None:
    if len(sys.argv) > 1:
        picked = sys.argv[1:]
    else:
        print("可跑的模型: 1=UsualHours, 2=distance_to_work, 3=actseq")
        picked = input("输入要跑的模型编号（逗号分隔，回车=全部）: ").split(",")
    picked = [p.strip() for p in picked if p.strip()]
    if picked and all(p.isdigit() and 1 <= int(p) <= 3 for p in picked):
        OUTCOMES_TO_RUN = [OUTCOMES[int(p) - 1] for p in picked]
    else:
        OUTCOMES_TO_RUN = OUTCOMES
print(f"\n本次运行模型: {OUTCOMES_TO_RUN}")

# ============ 6. 拟合混合效应模型（带 NaN-SE 自动重试） ============
def fit_mlm(formula, sub):
    """拟合 + 诊断；若出现 NaN 标准误，自动换优化器重试一次。"""
    model = smf.mixedlm(formula, data=sub, groups=sub["Year"], re_formula="1")
    fit = model.fit(method="lbfgs", maxiter=2000, disp=False)
    n_nan = int((~np.isfinite(fit.bse)).sum())
    if n_nan > 0:
        print(f"  [重试] lbfgs 结果有 {n_nan} 个 NaN 标准误，换 bfgs 重新拟合...")
        model = smf.mixedlm(formula, data=sub, groups=sub["Year"], re_formula="1")
        fit2 = model.fit(method="bfgs", maxiter=5000, disp=False)
        n_nan2 = int((~np.isfinite(fit2.bse)).sum())
        if n_nan2 < n_nan:
            fit = fit2
    return fit

def valid_terms(sub, terms):
    """剔除在当前子样本内无变异(常数)的项；交互项的两个成分都要有变异。"""
    keep, dropped = [], []
    for t in terms:
        comps = t.split(":")
        if all(sub[c].nunique(dropna=True) > 1 for c in comps):
            keep.append(t)
        else:
            dropped.append(t)
    return keep, dropped


results = []
for outcome in OUTCOMES_TO_RUN:
    sub = df.dropna(subset=[outcome] + LEVEL1 + LEVEL2).copy()

    # ★ 关键修复：剔除子样本内为常数的项。
    #   原因：本数据中所有非在职者的 UsualHours 均为 0（无工时数据），
    #   Model 1 dropna 后 Employed ≡ 1 → 与截距完全共线 → 奇异矩阵 → 系数发散(4e18)。
    l1, d1 = valid_terms(sub, LEVEL1)
    l2, d2 = valid_terms(sub, LEVEL2)
    it, d3 = valid_terms(sub, INTERACT)
    dropped = d1 + d2 + d3
    if dropped:
        print(f"[诊断] 以下项在 {outcome} 子样本内无变异，已自动剔除: {dropped}")

    formula = (f"{outcome} ~ " + " + ".join(l1 + l2 + it))
    print(f"\n===== Model: {outcome}  (N={len(sub)}, 年份数={sub['Year'].nunique()}) =====")

    fit = fit_mlm(formula, sub)
    print(f"[诊断] 收敛: {fit.converged}")
    se_nan = [t for t in fit.fe_params.index if not np.isfinite(fit.bse[t])]
    if se_nan:
        print(f"[诊断] 以下系数 SE 为 NaN（该系数不可靠识别）: {se_nan}")
        print("[诊断] 备选处理：把 LEVEL2 或 INTERACT 里与之共线的项去掉再跑")
    print(fit.summary())

    for term in fit.fe_params.index:      # 固定效应专用视图，天然不含随机效应行
        results.append({
            "Model": outcome, "Term": term,
            "Coef": fit.params[term],
            "SE": fit.bse[term],
            "p": fit.pvalues[term],
        })

res = pd.DataFrame(results)
# sig 列显式标注 NaN，不再留空白
res["sig"] = np.where(res["p"].isna(), "NaN",
             np.where(res["p"] < .001, "***",
             np.where(res["p"] < .01, "**",
             np.where(res["p"] < .05, "*", ""))))
# ★ 合并写入：保留此前已跑的其他模型结果，只替换本次运行的模型
import os
if os.path.exists(OUT_CSV):
    old = pd.read_csv(OUT_CSV, encoding="utf-8-sig")
    old = old[~old["Model"].isin(OUTCOMES_TO_RUN)]
    res = pd.concat([old, res], ignore_index=True)
res = res.sort_values(["Model", "Term"]).reset_index(drop=True)
res.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
print(f"\n固定效应汇总 -> {OUT_CSV}")
print(res.to_string(index=False, max_rows=100))