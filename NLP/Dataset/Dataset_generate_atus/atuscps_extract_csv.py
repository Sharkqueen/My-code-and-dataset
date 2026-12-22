# -*- coding: utf-8 -*-
"""
读取 CSV 文件，按规则筛选和转换数据后保存为新 CSV 文件。

规则:
1. 保留 TUCASEID 列
2. 保留 PESEX 列, 2 -> 1, 1 -> 0
3. 保留 HUFAMINC 列, 删除值 <1 或 >20 的行
4. 保留 PEEDUCA 列, 删除值 <31 或 >85 的行
5. 保留 PRTAGE 列, 删除值 <15 或 >85 的行
6. PEMLR: 删除值 -1 的行 (15 岁以下/现役军人),
   然后 1,2 -> 1 (就业), 3,4,5,6,7 -> 0 (失业/非劳动力)
7. 工时变量改用 TEHRUSLT (每周通常工作小时数, 连续值):
   就业者 (PEMLR=1) 删除 TEHRUSLT <0 或 >99 的行;
   非就业者的 TEHRUSLT=-1 是正常缺失 (不在调查范围), 不因此删行,
   另建派生列 UsualHours, 非就业者记 0 小时 (建模假设, 需在论文中注明)
其余列全部丢弃。
"""

import pandas as pd
import os
import re

# 输入 / 输出文件路径, 按需修改
def Path():
    outputs = []
    for i in range(2003, 2026):
        INPUT_FILE = os.path.join(r'E:\AUTS', str(i), f'atuscps_{i}', f'atuscps_{i}.csv')              # 输入 CSV 文件路径
        OUTPUT_FILE = os.path.join(r'E:\AUTS', str(i), f'atuscps_{i}', f'atus{i}_data_filtered.csv')   # 输出 CSV 文件路径
        Process(INPUT_FILE, OUTPUT_FILE)
        outputs.append(OUTPUT_FILE)
    Merge(outputs, os.path.join(r'E:\AUTS', 'atus_2003_2024_data_merged.csv'))
    return None


KEEP_COLS = ["TUCASEID", "PESEX", "HUFAMINC", "PEEDUCA", "PEHRUSLT", "PEMLR", "PRTAGE"]


def Process(input_path: str, output_path: str) -> None:
    df = pd.read_csv(input_path)

    missing = [c for c in KEEP_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"输入文件缺少列: {missing}")

    # 只保留指定列
    df = df[KEEP_COLS].copy()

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

    df.to_csv(output_path, index=False)
    print(f"完成: 原始 {before} 行 -> 保留 {after} 行, 结果已保存到 {output_path}")


def Merge(input_paths: list, output_path: str) -> None:
    """将各年份的输出表合并为一个大表, 自动从文件名解析年份并附加 Year 列"""
    dfs = []
    for path in input_paths:
        year = int(re.search(r"\d{4}", os.path.basename(path)).group())   # 从 atus{i}_data_filtered.csv 解析年份
        df = pd.read_csv(path)
        df.insert(0, "Year", year)                                       # 在首列插入年份, 便于按年筛选
        dfs.append(df)
        print(f"已读取 {path}: {len(df)} 行 ({year} 年)")

    merged = pd.concat(dfs, ignore_index=True)
    merged.to_csv(output_path, index=False)
    print(f"合并完成: 共 {len(merged)} 行, 覆盖 {merged['Year'].nunique()} 个年份 "
          f"({merged['Year'].min()}-{merged['Year'].max()}), 结果已保存到 {output_path}")


if __name__ == "__main__":
    Path()