# -*- coding: utf-8 -*-
"""
读取 CSV 文件，按规则筛选和转换数据后保存为新 CSV 文件。

规则:
1. 保留 TUCASEID 列
2. 保留 TUACTIVITY_N 列
3. 保留 TUACTDUR 列
4. 保留 TUSTARTTIM 列、TUSTOPTIME 列
5. 将 TUTIER1CODE、TUTIER2CODE、TUTIER3CODE 的值做字符串拼接, 并在前面加 "t",
   生成新列 TRCODE_1 (如 1,02,1 -> "t1021")
6. 时间槽编码: TUSTARTTIM (时:分:秒) 转换为分钟刻度, 除以 10 得到 10 分钟槽
   (144 槽, 0-143), 生成新列 TRTIMECODE
其余列全部丢弃。

注意: 拼接时保持原文件中的前导零 (如 "01"), 因此读取时这三个列按字符串读入。
"""

import pandas as pd
import os


KEEP_COLS = ["TUCASEID", "TUACTIVITY_N", "TUACTDUR", "TUSTARTTIM", "TUSTOPTIME"]
TIER_COLS = ["TUTIER1CODE", "TUTIER2CODE", "TUTIER3CODE"]


def Path():
    for i in range(2003, 2026):
        INPUT_FILE = os.path.join(r'E:\AUTS', str(i), f'atusact_{i}', f'atusact_{i}.dat')               # 输入 CSV 文件路径
        OUTPUT_FILE = os.path.join(r'E:\AUTS', str(i), f'atusact_{i}', f'atusact{i}_data_filtered.csv') # 输出 CSV 文件路径
        Process(INPUT_FILE, OUTPUT_FILE)
    return None


def Process(input_path: str, output_path: str) -> None:
    # 层级编码列按字符串读入, 保留前导零 (如 "01" 不会被读成 1)
    df = pd.read_csv(input_path, dtype={c: str for c in TIER_COLS})

    needed = KEEP_COLS + TIER_COLS
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"输入文件缺少列: {missing}")

    # 清理字符串形式: 若出现 "1.0" 这类浮点写法, 去掉 ".0"; 空值置为空串
    tier_str = df[TIER_COLS].copy()
    for col in TIER_COLS:
        s = tier_str[col].fillna("")
        s = s.str.strip().str.replace(r"\.0$", "", regex=True)
        tier_str[col] = s

    # 字符串拼接: "t" + tier1 + tier2 + tier3, 如 1,01,1 -> "t1011"
    df["TRCODE_1"] = "t" + tier_str[TIER_COLS[0]].str.cat(tier_str[TIER_COLS[1]], sep="").str.cat(tier_str[TIER_COLS[2]], sep="")

    # 时间槽编码: TUSTARTTIM ("HH:MM:SS") -> 分钟刻度 -> 10 分钟槽 (0-143)
    ts = df["TUSTARTTIM"].astype(str).str.strip()
    parts = ts.str.extract(r"^(?P<h>\d{1,2}):(?P<m>\d{1,2}):(?P<s>\d{1,2})$")
    minutes = parts["h"].astype(float) * 60 + parts["m"].astype(float) + parts["s"].astype(float) / 60
    df["TRTIMECODE"] = (minutes // 10).astype("Int64")          # 向下取整, 共 144 槽
    # 越界防护: 24:00 边界归入最后一槽
    df["TRTIMECODE"] = df["TRTIMECODE"].clip(lower=0, upper=143)

    # 只保留指定列
    df = df[KEEP_COLS + ["TRCODE_1", "TRTIMECODE"]].copy()

    df.to_csv(output_path, index=False)
    print(f"完成: 共 {len(df)} 行, 结果已保存到 {output_path}")


if __name__ == "__main__":
    Path()