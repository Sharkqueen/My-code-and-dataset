# -*- coding: utf-8 -*-
"""
批量读取 atusact 筛选结果 (已含 TRCODE_1, 如 t010101),
用 atus_lexicon_<年份>.csv 将 TRCODE_1 还原为活动名称,
按 TUCASEID 分组、按 TUACTIVITY_N 顺序拼接, 生成 atusactcal 表。

输出: TUCASEID, actseq (活动名按顺序空格拼接), timeseq (TUACTDUR 总和)
"""

import pandas as pd
import os


def Path():
    for i in range(2003, 2026):
        ACT_FILE    = os.path.join(r'E:\AUTS', str(i), f'atusact_{i}', f'atusact{i}_data_filtered.csv')  # atusact 筛选结果 (含 TRCODE_1)
        LEX_FILE    = os.path.join(r'E:\AUTS', str(i), f'atus_lexicon_{i}.csv')                          # 当年 lexicon 参照表路径
        OUTPUT_FILE = os.path.join(r'E:\AUTS', str(i), f'atusact_{i}', f'atusactcal_{i}.csv')           # 输出路径
        Process(ACT_FILE, LEX_FILE, OUTPUT_FILE)
    return None


def Process(act_path: str, lex_path: str, output_path: str) -> None:
    # 读取参照表
    lex = pd.read_csv(lex_path)
    lex.columns = [c.strip().lower() for c in lex.columns]
    needed = ["tier3_code", "tier3_name"]
    missing = [c for c in needed if c not in lex.columns]
    if missing:
        raise ValueError(f"lexicon 缺少列 {missing}: {lex_path}")
    code_map = dict(zip(lex["tier3_code"].astype(str).str.strip(), lex["tier3_name"].astype(str)))

    # 读取 atusact 筛选结果
    df = pd.read_csv(act_path)
    act_needed = ["TUCASEID", "TUACTIVITY_N", "TUACTDUR", "TRCODE_1"]
    missing = [c for c in act_needed if c not in df.columns]
    if missing:
        raise ValueError(f"atusact 筛选结果缺少列 {missing}: {act_path}")

    # 编码还原: TRCODE_1 -> tier3_name
    df["tier3_name"] = df["TRCODE_1"].astype(str).str.strip().map(code_map)
    # 匹配不到的保留编码本身, 避免序列中出现 NaN
    df["tier3_name"] = df["tier3_name"].fillna(df["TRCODE_1"].astype(str))

    # 顺序拼接: 每个 TUCASEID 内按 TUACTIVITY_N 排序后用空格连接, 同时汇总 TUACTDUR
    df = df.sort_values(["TUCASEID", "TUACTIVITY_N"], kind="stable")
    atusactcal = (
        df.groupby("TUCASEID", sort=True)
          .agg(
              actseq  =("tier3_name", lambda s: " ".join(s)),
              timeseq =("TUACTDUR",  "sum"),
          )
          .reset_index()
    )

    atusactcal.to_csv(output_path, index=False)
    print(f"完成: {act_path} -> {len(atusactcal)} 个 TUCASEID, 已保存到 {output_path}")


if __name__ == "__main__":
    Path()