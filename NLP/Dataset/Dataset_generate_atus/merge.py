# -*- coding: utf-8 -*-
"""
ATUS 数据批量处理程序 (整合版, 仅输出最终融合总表)

流程 (全部在内存中完成, 不落盘中间表):
1. atuscps (人口统计/花名册): 逐年读取 -> 按规则筛选转换 -> 各年按年份纵向合并
   规则:
   1) 保留 TUCASEID 列
   2) 保留 PESEX 列, 2 -> 1, 1 -> 0
   3) 保留 HUFAMINC 列, 删除值 <1 或 >20 的行
   4) 保留 PEEDUCA 列, 删除值 <31 或 >85 的行
   5) 保留 PRTAGE 列, 删除值 <15 或 >85 的行
   6) PEMLR: 删除值 -1 的行 (15 岁以下/现役军人),
      然后 1,2 -> 1 (就业), 3,4,5,6,7 -> 0 (失业/非劳动力)
   7) 工时变量改用 TEHRUSLT (每周通常工作小时数, 连续值):
      就业者 (PEMLR=1) 删除 TEHRUSLT <0 或 >99 的行;
      非就业者的 TEHRUSLT=-1 是正常缺失 (不在调查范围), 不因此删行,
      另建派生列 UsualHours, 非就业者记 0 小时 (建模假设, 需在论文中注明)
   其余列全部丢弃。

2. atussum (活动汇总): 逐年读取 -> 只保留指定列 -> 各年按年份纵向合并
   保留列: TUCASEID, t020904, t150101, t120303, t120305, t120308

3. 按 TUCASEID 将 atussum 合并表与 atuscps 合并表融合 (内连接):
   人口统计列匹配不上的行 (被筛选规则删掉的成员) 直接删除, 不保留空值行。

4. 按 TUCASEID 融合 atusactcal 汇总表, distance_to_work 为空值的行删除,
   并对所有关键列做最终空值清洗。

最终仅保存一个输出文件: E:\AUTS\atus_2003_2025_data_final_v2.csv
"""

import pandas as pd
import os

# ============================== 路径配置, 按需修改 ==============================
BASE_DIR    = r'E:\AUTS'                                  # 数据根目录
CPS_YEARS   = range(2003, 2026)                           # atuscps 覆盖年份 (缺文件自动跳过)
SUM_YEARS   = range(2003, 2026)                           # atussum 覆盖年份

ACT_FILE    = os.path.join(BASE_DIR, 'atusactcal_all_a.csv')             # 活动数据表
FINAL_V2    = os.path.join(BASE_DIR, 'atus_2003_2025_data_final_attention_v0.csv') # 唯一输出: 最终融合总表
DROP_COL    = 'distance_to_work'                                         # 空值删除依据列
# ================================================================================

CPS_KEEP_COLS = ["TUCASEID", "PESEX", "HUFAMINC", "PEEDUCA", "PEHRUSLT", "PEMLR", "PRTAGE"]
SUM_KEEP_COLS = ["TUCASEID", "t020904", "t150101", "t120303", "t120305", "t120308"]

# 最终空值清洗的关键列: 除 TUCASEID 外的人口统计列 + 活动列 + distance_to_work
KEY_COLS = CPS_KEEP_COLS[1:] + SUM_KEEP_COLS[1:] + [DROP_COL]


# ============================== 第一步: atuscps (逐年处理, 返回 DataFrame) ==============================
def CpsProcess(input_path: str, year: int) -> pd.DataFrame:
    df = pd.read_csv(input_path)

    missing = [c for c in CPS_KEEP_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"输入文件缺少列: {missing}")

    # 只保留指定列
    df = df[CPS_KEEP_COLS].copy()

    # PESEX: 2 -> 1, 1 -> 0 (一次性映射, 避免替换顺序影响)
    df["PESEX"] = df["PESEX"].replace({2: 1, 1: 0})

    # PEMLR: 先删除 -1 (15 岁以下/现役军人), 再编码 1,2 -> 1, 3-7 -> 0
    before = len(df)
    df = df[df["PEMLR"] != -1]
    df["PEMLR"] = df["PEMLR"].replace({1: 1, 2: 1, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0})

    # TEHRUSLT: 只对就业者 (PEMLR=1) 应用 (0,99); 非就业者的 -1 为正常缺失, 保留行
    mask_emp = df["PEMLR"] == 1
    df = df[(~mask_emp) | ((df["PEHRUSLT"] >= 0) & (df["PEHRUSLT"] <= 99))]

    # 其余列按范围过滤
    df = df[(df["PEEDUCA"] >= 31) & (df["PEEDUCA"] <= 85)]
    df = df[(df["HUFAMINC"] >= 1) & (df["HUFAMINC"] <= 20)]
    df = df[(df["PRTAGE"] >= 15) & (df["PRTAGE"] <= 85)]

    # 派生工时列: 非就业者记 0 小时 (建模假设), 就业者用 TEHRUSLT 原值
    df["UsualHours"] = df["PEHRUSLT"].where(mask_emp.loc[df.index], 0)

    after = len(df)
    print(f"[atuscps] {year} 年: 原始 {before} 行 -> 保留 {after} 行")
    return df


def CpsMerge() -> pd.DataFrame:
    """逐年处理 atuscps 并按年份纵向合并 (仅内存, 缺文件的年份自动跳过)"""
    dfs = []
    years = []
    for i in CPS_YEARS:
        INPUT_FILE = os.path.join(BASE_DIR, str(i), f'atuscps_{i}', f'atuscps_{i}.csv')  # 输入 CSV 文件路径
        if not os.path.exists(INPUT_FILE):
            print(f"[atuscps] 警告: 未找到 {INPUT_FILE}, 跳过 {i} 年")
            continue
        dfs.append(CpsProcess(INPUT_FILE, i))
        years.append(i)
    merged = pd.concat(dfs, ignore_index=True)
    print(f"[atuscps] 合并完成: 共 {len(merged)} 行, 覆盖 {min(years)}-{max(years)} 年")
    return merged


# ============================== 第二步: atussum (逐年处理, 返回 DataFrame) ==============================
def SumProcess(input_path: str, year: int) -> pd.DataFrame:
    df = pd.read_csv(input_path)

    missing = [c for c in SUM_KEEP_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"输入文件缺少列: {missing}")

    # 只保留指定列
    df = df[SUM_KEEP_COLS].copy()

    print(f"[atussum] {year} 年: 共 {len(df)} 行")
    return df


def SumMerge() -> pd.DataFrame:
    """逐年处理 atussum 并按年份纵向合并 (仅内存, 缺文件的年份自动跳过)"""
    dfs = []
    for i in SUM_YEARS:
        INPUT_FILE = os.path.join(BASE_DIR, str(i), f'atussum_{i}', f'atussum_{i}.csv')  # 输入 CSV 文件路径
        if not os.path.exists(INPUT_FILE):
            print(f"[atussum] 警告: 未找到 {INPUT_FILE}, 跳过 {i} 年")
            continue
        df = SumProcess(INPUT_FILE, i)
        df.insert(0, "Year", i)  # 在首列插入年份, 便于按年筛选
        dfs.append(df)
    merged = pd.concat(dfs, ignore_index=True)
    print(f"[atussum] 合并完成: 共 {len(merged)} 行, 覆盖 {merged['Year'].min()}-{merged['Year'].max()} 年")
    return merged


# ============================== 第三步: atussum + atuscps 按 TUCASEID 融合 (内连接) ==============================
def FuseWithCps(summary: pd.DataFrame, cps: pd.DataFrame) -> pd.DataFrame:
    """按 TUCASEID 内连接: 人口统计列匹配不上的行 (被筛选规则删除的成员) 不保留"""
    dup_cps = cps["TUCASEID"].duplicated().sum()
    if dup_cps:
        print(f"[Fuse] 提示: atuscps 合并表中 TUCASEID 有 {dup_cps} 行重复 (户内多名成员), 将按成员逐一匹配")

    # 以 atussum 的 Year 列为准, 丢弃 atuscps 侧的 Year 列, 避免列名冲突
    if "Year" in cps.columns:
        cps = cps.drop(columns=["Year"])

    before = len(summary)
    fused = pd.merge(summary, cps, on="TUCASEID", how="inner", validate="one_to_many")
    print(f"[Fuse] 融合完成: atussum {before} 行, atuscps {len(cps)} 行 -> {len(fused)} 行 "
          f"(删除无人口统计信息的行 {before - len(fused)} 行)")
    return fused


# ============================== 第四步: 融合 atusactcal 并删除空值行 ==============================
def FuseWithAct(final: pd.DataFrame, act_path: str) -> pd.DataFrame:
    act = pd.read_csv(act_path)

    # 检查依据列是否存在
    if DROP_COL not in act.columns:
        raise ValueError(f"输入文件缺少列: {DROP_COL}, 实际列为: {list(act.columns)}")

    # 源表中先删除 distance_to_work 为空值的行
    before = len(act)
    act = act.dropna(subset=[DROP_COL])
    print(f"[Act] 活动表: 原始 {before} 行, 删除 {DROP_COL} 空值行后剩余 {len(act)} 行")

    dup_act = act["TUCASEID"].duplicated().sum()
    if dup_act:
        print(f"[Act] 提示: 活动表中 TUCASEID 有 {dup_act} 行重复, 将产生一对多匹配")

    # 按 TUCASEID 融合 (内连接, 只保留两边都有的记录)
    fused = pd.merge(final, act, on="TUCASEID", how="inner")

    # 最终空值清洗: 关键列 (人口统计列 + 活动列 + distance_to_work) 任一为空白即删除该行
    cols = [c for c in KEY_COLS if c in fused.columns]
    before_fused = len(fused)
    fused = fused.dropna(subset=cols)
    print(f"[Act] 融合后 {before_fused} 行, 关键列空值清洗后剩余 {len(fused)} 行")
    return fused


# ============================== 主流程 ==============================
def main():
    cps = CpsMerge()                                        # 1. atuscps 逐年处理 + 按年份合并
    summary = SumMerge()                                    # 2. atussum 逐年处理 + 按年份合并
    final = FuseWithCps(summary, cps)                       # 3. 按 TUCASEID 融合 (删除无人口统计信息的行)
    final_v2 = FuseWithAct(final, ACT_FILE)                 # 4. 融合 atusactcal, 删除空值行

    # 仅保存最终融合总表
    final_v2.to_csv(FINAL_V2, index=False)
    print(f"最终融合总表: 共 {len(final_v2)} 行, 覆盖 {final_v2['Year'].min()}-{final_v2['Year'].max()} 年, "
          f"已保存到 {FINAL_V2}")
    return None


if __name__ == "__main__":
    main()