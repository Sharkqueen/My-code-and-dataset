import pandas as pd
import os


STR_COLS = ["TRCODE_1"]
OUTPUT_FILE = r'E:\AUTS\atusact_2003_2025_merged.csv'


def Merge():
    df_list = []
    for i in range(2003, 2026):
        input_path = os.path.join(r'E:\AUTS', str(i), f'atusact_{i}', f'atusact{i}_data_filtered.csv')
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"缺少文件: {input_path}")

        df = pd.read_csv(input_path, dtype={c: str for c in STR_COLS})
        df_list.append(df)
        print(f"已读取 {i} 年数据: 共 {len(df)} 行")

    merged = pd.concat(df_list, ignore_index=True)
    merged.to_csv(OUTPUT_FILE, index=False)
    print(f"合并完成: 共 {len(merged)} 行, 结果已保存到 {OUTPUT_FILE}")
    return None


if __name__ == "__main__":
    Merge()