# -*- coding: utf-8 -*-
"""
ATUS 数据融合程序 (基于各年筛选后的输出表, 按 TUCASEID 逐年融合, 仅输出最终总表)

数据源 (均为已筛选文件, 由各 extract 脚本生成, 直接读取不再重复筛选):
1. atuscps 筛选表:    E:\AUTS\{年}\atuscps_{年}\atus{年}_data_filtered.csv
2. atusactcal 筛选表: E:\AUTS\{年}\atusact_{年}\atusactcal{year}_data_filtered.csv
3. atussum 筛选表:    E:\AUTS\{年}\atussum_{年}\atussum{year}_data_filtered.csv
4. atusactcal 全量表: E:\AUTS\atusactcal_all.csv
   (已逐年份验证: 全量表各年子集与逐年活动筛选表完全一致,
    故活动数据优先取逐年表, 逐年表缺失时自动从全量表切出该年子集, 两者不会重复融合)

流程:
对每一年, 按 TUCASEID 依次融合: atussum + atuscps (内连接) + atusactcal (内连接),
在首列附加 Year; 各年结果纵向合并为最终总表。

最终仅保存一个输出文件: E:\AUTS\atus_2003_2025_data_final_v1.csv
"""

import pandas as pd
import os

# ============================== 路径配置, 按需修改 ==============================
BASE_DIR    = r'E:\AUTS'                                  # 数据根目录
YEARS       = range(2003, 2026)                           # 覆盖年份 (缺文件自动跳过)

ACT_ALL     = os.path.join(BASE_DIR, 'atusactcal_all.csv')               # 活动表全量 (兜底数据源)
FINAL_V1    = os.path.join(BASE_DIR, 'atus_2003_2025_data_final_v1.csv') # 唯一输出: 最终融合总表
# ================================================================================


# ============================== 活动表全量 (懒加载, 仅逐年表缺失时使用) ==============================
_ACT_ALL_CACHE = None

def LoadActAll() -> pd.DataFrame:
    global _ACT_ALL_CACHE
    if _ACT_ALL_CACHE is None:
        act = pd.read_csv(ACT_ALL)
        if "year" not in act.columns:
            raise ValueError(f"活动表全量缺少 year 列, 实际列为: {list(act.columns)}")
        act["year"] = act["year"].astype(int)
        _ACT_ALL_CACHE = act
        print(f"[Act] 已载入活动表全量: {len(act)} 行, 覆盖 {act['year'].min()}-{act['year'].max()} 年")
    return _ACT_ALL_CACHE


# ============================== 单年: 按 TUCASEID 融合三个筛选表 ==============================
def FuseYear(year: int) -> pd.DataFrame:
    # --- 该年的三个筛选表路径 ---
    CPS_FILE = os.path.join(BASE_DIR, str(year), f'atuscps_{year}', f'atus{year}_data_filtered.csv')
    SUM_FILE = os.path.join(BASE_DIR, str(year), f'atussum_{year}', f'atussum{year}_data_filtered.csv')
    ACT_FILE = os.path.join(BASE_DIR, str(year), f'atusact_{year}', f'atusactcal{year}_data_filtered.csv')

    # --- 缺文件保护 ---
    for p in (CPS_FILE, SUM_FILE):
        if not os.path.exists(p):
            print(f"[Year {year}] 警告: 未找到 {p}, 跳过该年")
            return None

    cps = pd.read_csv(CPS_FILE)
    summary = pd.read_csv(SUM_FILE)

    # --- atussum + atuscps 按 TUCASEID 内连接 ---
    dup_cps = cps["TUCASEID"].duplicated().sum()
    if dup_cps:
        print(f"[Year {year}] 提示: atuscps 筛选表中 TUCASEID 有 {dup_cps} 行重复 (户内多名成员), 将按成员逐一匹配")
    n_sum = len(summary)
    fused = pd.merge(summary, cps, on="TUCASEID", how="inner", validate="one_to_many")
    print(f"[Year {year}] atussum({n_sum} 行) + atuscps({len(cps)} 行) -> {len(fused)} 行")

    # --- 融合 atusactcal: 优先逐年筛选表, 缺失则从全量表切该年子集 (两者已验证等价) ---
    if os.path.exists(ACT_FILE):
        act = pd.read_csv(ACT_FILE)
        src = "逐年筛选表"
    else:
        act_all = LoadActAll()
        act = act_all[act_all["year"] == year].drop(columns=["year"])
        src = "全量表子集"
    if len(act) == 0:
        print(f"[Year {year}] 警告: 活动数据中没有 {year} 年记录, 该年不含活动列")
    else:
        dup_act = act["TUCASEID"].duplicated().sum()
        if dup_act:
            print(f"[Year {year}] 提示: 活动表中 TUCASEID 有 {dup_act} 行重复, 将产生一对多匹配")
        before = len(fused)
        fused = pd.merge(fused, act, on="TUCASEID", how="inner")
        print(f"[Year {year}] + atusactcal({src}, {len(act)} 行): {before} 行 -> {len(fused)} 行")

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
    final.to_csv(FINAL_V1, index=False)
    print(f"最终融合总表: 共 {len(final)} 行, 覆盖 {final['Year'].min()}-{final['Year'].max()} 年, "
          f"已保存到 {FINAL_V1}")
    return None


if __name__ == "__main__":
    main()
