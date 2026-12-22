# -*- coding: utf-8 -*-
"""
ATUS 数据融合程序 (基于各年 _filtered 筛选表, 按 TUCASEID 逐年融合, 仅输出最终总表)

数据源:
1. atuscps 筛选表:    E:\AUTS\{年}\atuscps_{年}\atus{年}_data_filtered.csv
2. atussum 筛选表:    E:\AUTS\{年}\atussum_{年}\atussum{年}_data_filtered.csv
3. atusactcal 全量表: E:\AUTS\atusactcal_all_a.csv (原 _a 版, 只对通勤者有 distance_to_work)

处理要求:
- 各表按 TUCASEID 清洗重复 ID (每人只保留一行);
- 最终总表只保存有 distance_to_work 值的行。

流程: 对每一年, 按 TUCASEID 依次融合 atussum + atuscps + atusactcal (均内连接),
首列附加 Year; 各年结果纵向合并为最终总表。

最终仅保存一个输出文件: E:\AUTS\atus_2003_2025_data_final_v2.csv
"""

import pandas as pd
import os

# ============================== 路径配置, 按需修改 ==============================
BASE_DIR    = r'E:\AUTS'                                  # 数据根目录
YEARS       = range(2003, 2026)                           # 覆盖年份 (缺文件自动跳过)

ACT_ALL     = os.path.join(BASE_DIR, 'atusactcal_all_a.csv')             # 活动表全量 (_a 版)
FINAL_V2    = os.path.join(BASE_DIR, 'atus_2003_2025_data_final_v2.csv') # 唯一输出: 最终融合总表
DROP_COL    = 'distance_to_work'                                         # 只保留有值的行
# ================================================================================


# ============================== 活动表全量 (_a 版, 载入一次) ==============================
_ACT_ALL_CACHE = None

def LoadActAll() -> pd.DataFrame:
    global _ACT_ALL_CACHE
    if _ACT_ALL_CACHE is None:
        act = pd.read_csv(ACT_ALL)
        if "year" not in act.columns:
            raise ValueError(f"活动表全量缺少 year 列, 实际列为: {list(act.columns)}")
        act["year"] = act["year"].astype(int)

        before = len(act)
        act = act.dropna(subset=[DROP_COL])                              # 只保留有 distance_to_work 值的行
        act = act.drop_duplicates(subset=["TUCASEID"])                   # 清洗重复 ID
        print(f"[Act] {ACT_ALL}: {before} 行 -> 删 {DROP_COL} 空值行 + 去重后 {len(act)} 行, "
              f"覆盖 {act['year'].min()}-{act['year'].max()} 年")
        _ACT_ALL_CACHE = act
    return _ACT_ALL_CACHE


# ============================== 单年: 按 TUCASEID 融合三个表 ==============================
def FuseYear(year: int) -> pd.DataFrame:
    # --- 该年的两个筛选表路径 ---
    CPS_FILE = os.path.join(BASE_DIR, str(year), f'atuscps_{year}', f'atus{year}_data_filtered.csv')
    SUM_FILE = os.path.join(BASE_DIR, str(year), f'atussum_{year}', f'atussum{year}_data_filtered.csv')

    # --- 缺文件保护 ---
    for p in (CPS_FILE, SUM_FILE):
        if not os.path.exists(p):
            print(f"[Year {year}] 警告: 未找到 {p}, 跳过该年")
            return None

    cps = pd.read_csv(CPS_FILE)
    summary = pd.read_csv(SUM_FILE)

    # --- 清洗重复 ID (每表每人只保留一行) ---
    dup_cps = cps["TUCASEID"].duplicated().sum()
    if dup_cps:
        print(f"[Year {year}] atuscps 筛选表有 {dup_cps} 行重复 ID, 已清洗")
        cps = cps.drop_duplicates(subset=["TUCASEID"])
    dup_sum = summary["TUCASEID"].duplicated().sum()
    if dup_sum:
        print(f"[Year {year}] atussum 筛选表有 {dup_sum} 行重复 ID, 已清洗")
        summary = summary.drop_duplicates(subset=["TUCASEID"])

    # --- 该年的活动数据子集 (从 _a 全量表切出, 已删空值行并去重) ---
    act_all = LoadActAll()
    act = act_all[act_all["year"] == year].drop(columns=["year"])
    if len(act) == 0:
        print(f"[Year {year}] 警告: 活动表中没有 {year} 年有 {DROP_COL} 值的记录, 该年不含活动列")
        fused = pd.merge(summary, cps, on="TUCASEID", how="inner", validate="one_to_one")
        fused.insert(0, "Year", year)
        return fused

    # --- atussum + atuscps 按 TUCASEID 内连接 ---
    n_sum = len(summary)
    fused = pd.merge(summary, cps, on="TUCASEID", how="inner", validate="one_to_one")
    print(f"[Year {year}] atussum({n_sum} 行) + atuscps({len(cps)} 行) -> {len(fused)} 行")

    # --- + atusactcal(_a 版) 按 TUCASEID 内连接 ---
    before = len(fused)
    fused = pd.merge(fused, act, on="TUCASEID", how="inner", validate="one_to_one")
    print(f"[Year {year}] + atusactcal({len(act)} 行): {before} 行 -> {len(fused)} 行")

    # --- 只保存有 distance_to_work 值的行 (双保险) ---
    n_before = len(fused)
    fused = fused.dropna(subset=[DROP_COL])
    if len(fused) < n_before:
        print(f"[Year {year}] {DROP_COL} 空值清洗: {n_before} 行 -> {len(fused)} 行")

    # --- 最终保证无重复 ID ---
    fused = fused.drop_duplicates(subset=["TUCASEID"])

    # 在首列附加年份, 便于按年筛选
    fused.insert(0, "Year", year)
    return fused


# ============================== 主流程: 逐年融合, 纵向合并为总表 ==============================
def main():
    results = []
    for y in YEARS:
        df_y = FuseYear(y)
        if df_y is not None and len(df_y) > 0:
            results.append(df_y)

    final = pd.concat(results, ignore_index=True)

    # 仅保存最终融合总表
    final.to_csv(FINAL_V2, index=False)
    print(f"最终融合总表: 共 {len(final)} 行, 覆盖 {final['Year'].min()}-{final['Year'].max()} 年, "
          f"已保存到 {FINAL_V2}")
    return None


if __name__ == "__main__":
    main()