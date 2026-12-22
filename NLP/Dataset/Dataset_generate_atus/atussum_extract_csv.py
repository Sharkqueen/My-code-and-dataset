# -*- coding: utf-8 -*-
"""
批量读取 CSV 文件，只保留指定列，其余列全部丢弃，结果保存为新 CSV 文件。

保留列: TUCASEID, t020904, t150101, t120303, t120305, t120308

各年处理完成后:
1. 将各年输出表纵向合并为一个大表 (附加 Year 列);
2. 按 TUCASEID 与 atuscps 合并表 (atus_2003_2024_data_merged.csv) 融合,
   得到同时包含人口统计信息和活动时长的最终数据表。
"""

import pandas as pd
import os
import re


KEEP_COLS = ["TUCASEID", "t020904", "t150101", "t120303", "t120305", "t120308"]


def Path():
    outputs = []
    for i in range(2003, 2026):
        INPUT_FILE = os.path.join(r'E:\AUTS', str(i), f'atussum_{i}', f'atussum_{i}.csv')              # 输入 CSV 文件路径
        OUTPUT_FILE = os.path.join(r'E:\AUTS', str(i), f'atussum_{i}', f'atussum{i}_data_filtered.csv') # 输出 CSV 文件路径
        Process(INPUT_FILE, OUTPUT_FILE)
        outputs.append(OUTPUT_FILE)
    merged_path = os.path.join(r'E:\AUTS', 'atussum_2003_2025_data_merged.csv')                        # 各年纵向合并
    Merge(outputs, merged_path)
    FuseWithCps(merged_path,                                                                          # 按 TUCASEID 与 atuscps 合并表融合
                os.path.join(r'E:\AUTS', 'atus_2003_2024_data_merged.csv'),
                os.path.join(r'E:\AUTS', 'atus_2003_2024_data_final.csv'))
    return None


def Process(input_path: str, output_path: str) -> None:
    df = pd.read_csv(input_path)

    missing = [c for c in KEEP_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"输入文件缺少列: {missing}")

    # 只保留指定列
    df = df[KEEP_COLS].copy()

    df.to_csv(output_path, index=False)
    print(f"完成: 共 {len(df)} 行, 结果已保存到 {output_path}")


def Merge(input_paths: list, output_path: str) -> None:
    """纵向合并各年输出表, 自动从文件名解析年份并附加 Year 列"""
    dfs = []
    for path in input_paths:
        year = int(re.search(r"\d{4}", os.path.basename(path)).group())   # 从 atussum{i}_data_filtered.csv 解析年份
        df = pd.read_csv(path)
        df.insert(0, "Year", year)                                       # 在首列插入年份, 便于按年筛选
        dfs.append(df)
        print(f"已读取 {path}: {len(df)} 行 ({year} 年)")

    merged = pd.concat(dfs, ignore_index=True)
    merged.to_csv(output_path, index=False)
    print(f"合并完成: 共 {len(merged)} 行, 覆盖 {merged['Year'].nunique()} 个年份 "
          f"({merged['Year'].min()}-{merged['Year'].max()}), 结果已保存到 {output_path}")


def FuseWithCps(summary_path: str, cps_path: str, output_path: str) -> None:
    """按 TUCASEID 将 atussum 合并表与 atuscps 合并表融合 (内连接)"""
    cps = pd.read_csv(cps_path)
    summary = pd.read_csv(summary_path)

    dup_cps = cps["TUCASEID"].duplicated().sum()
    if dup_cps:
        print(f"提示: atuscps 合并表中 TUCASEID 有 {dup_cps} 行重复 (户内多名成员), 将按成员逐一匹配")

    # Year 列与 atuscps 重复, 融合前丢弃
    if "Year" in summary.columns:
        summary = summary.drop(columns=["Year"])

    fused = pd.merge(cps, summary, on="TUCASEID", how="inner", validate="many_to_one")
    fused.to_csv(output_path, index=False)
    print(f"融合完成: atuscps {len(cps)} 行, atussum {len(summary)} 行 -> {len(fused)} 行, "
          f"结果已保存到 {output_path}")


if __name__ == "__main__":
    Path()