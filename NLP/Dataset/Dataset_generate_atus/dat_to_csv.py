# -*- coding: utf-8 -*-
"""
将 ATUS .dat 文件（逗号分隔、含表头的文本文件）转换为 CSV 文件
用法: python dat2csv.py [输入文件.dat] [输出文件.csv]
不带参数时默认转换同目录下的 atusact_2025.dat
"""
import csv
import os
import sys

# 时间列（如 04:00:00），强制以文本写入，避免 Excel 打开时丢失前导零或被识别为时间
TIME_COLUMNS = {"TUSTARTTIM", "TUSTOPTIME"}


def dat_to_csv(dat_path, csv_path=None):
    if csv_path is None:
        csv_path = os.path.splitext(dat_path)[0] + ".csv"

    with open(dat_path, "r", encoding="utf-8", newline="") as fin, \
         open(csv_path, "w", encoding="utf-8-sig", newline="") as fout:
        reader = csv.reader(fin)
        writer = csv.writer(fout)

        header = next(reader)
        writer.writerow(header)
        time_idx = [header.index(c) for c in TIME_COLUMNS if c in header]

        rows = 0
        for row in reader:
            if not row:
                continue
            # 给时间列加前导单引号保护，防止 Excel 改变格式
            for i in time_idx:
                if i < len(row) and row[i] and row[i][0].isdigit() and len(row[i]) < 8:
                    row[i] = "'" + row[i]
            writer.writerow(row)
            rows += 1

    print(f"完成: 共写入 {rows} 行数据 -> {csv_path}")


if __name__ == "__main__":
    for path in range(2016,2026):
        default_dat = os.path.join(r"E:\AUTS",str(path),f'atussum_{path}',f'atussum_{path}.dat')
    #default_dat = os.path.join(os.path.dirname(os.path.abspath(__file__)), r"E:\AUTS\2003\atuscps_2003\atuscps_2003.dat")
        dat_file = sys.argv[1] if len(sys.argv) > 1 else default_dat
        csv_file = sys.argv[2] if len(sys.argv) > 2 else None
        dat_to_csv(dat_file, csv_file)

    #if not os.path.isfile(dat_file):
        #sys.exit(f"找不到文件: {dat_file}")
#"E:\AUTS\2003\atusact_2003\atusact_2003.dat"
