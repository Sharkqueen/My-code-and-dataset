# -*- coding: utf-8 -*-
r"""
ATUS Lexicon PDF -> CSV（批量版，兼容 2003-2025 各年版 lexicon）

原理：
  lexicon PDF 为三列表格（Major Categories | 2nd-tier | 3rd-tier）。
  逐行文本会丢失列归属（如 "01 Sleeping" 在两列各出现一次），
  因此用 pdfplumber 提取每个词的 x 坐标，
  将所有“纯两位数字”代码词的 x0 聚成 3 簇（按自然空隙分组），
  即三列代码位置；再逐行重组，恢复层级结构。
  （各年版 PDF 版式/旋转角不同，坐标法对全部年份通用；
   而基于 pypdf layout 缩进的旧方案只对部分年份有效。）

三级完整代码 = tier1 + tier2 + tier3，前缀 "t"：
    Sleeping -> t010101 ;  Washing, dressing and grooming oneself -> t010201

用法:
    python lexicon_to_csv.py                 # 批量处理 E:\AUTS\2003~2024
    python lexicon_to_csv.py <pdf> <csv>     # 或处理单个文件
"""

import re
import sys
import csv
import os

import pdfplumber

# ============ 批量处理路径（按需修改） ============
BASE = r"E:\AUTS"          # 每个年份一个子文件夹: E:\AUTS\<year>\
YEARS = range(2003, 2026)  # 批量处理的年份范围（2003~2024）25 版式略不同，如需一并处理改为 2003, 2026）
# =================================================

DROP_ROW_RE = re.compile(
    r"^(atus\s*\d{4}\s*lexicon|major\s+categories.*|page\s+\d+|\d+)\s*$", re.I)
PURE_NUM_ROW_RE = re.compile(r"^[\d\s]+$")   # 整行全是数字/空格（页码区）
CODE_RE = re.compile(r"^\d{2}$")


def page_rows(page):
    """把一页的词按 top 坐标聚成行，返回 [[word,...], ...]（已过滤表头页脚）。"""
    words = [w for w in page.extract_words() if w["top"] > 45]   # 排除页眉页脚区
    words.sort(key=lambda w: (round(w["top"], 1), w["x0"]))
    rows = []
    for w in words:
        if rows and abs(w["top"] - rows[-1][-1]["top"]) < 4:
            rows[-1].append(w)
        else:
            rows.append([w])
    out = []
    for r in rows:
        text = " ".join(w["text"] for w in r)
        if DROP_ROW_RE.match(text.strip()) or PURE_NUM_ROW_RE.match(text.strip()):
            continue
        out.append(r)
    return out


def code_columns(pages):
    """收集全文所有代码词(纯两位数字)的 x0，按空隙聚成 3 簇（三列代码位置）。
    簇权重 = 代码出现次数（同一列的代码 x0 往往完全相同，不能按去重值计数）。
    走 page_rows 以复用页眉/页脚/纯数字行过滤。"""
    from collections import Counter
    cnt = Counter()
    for p in pages:
        for row in page_rows(p):
            for w in row:
                if CODE_RE.match(w["text"]):
                    cnt[round(w["x0"])] += 1
    xs = sorted(cnt)
    if not xs:
        return []
    clusters = [[xs[0]]]
    for x in xs[1:]:
        if x - clusters[-1][-1] > 20:   # 空隙 >20 视为新列
            clusters.append([x])
        else:
            clusters[-1].append(x)
    # 列间距规则：真实三列的相邻列距 <=300px；
    # 页码列（部分年版嵌在内容行最右侧）距第三列 >300px -> 丢弃
    kept = [clusters[0]]
    for c in clusters[1:]:
        if c[0] - kept[-1][0] <= 300:
            kept.append(c)
    clusters = kept
    # 丢弃权重过小的伪簇（杂散数字；真实代码列至少有 17 个大类代码）
    clusters = [c for c in clusters if sum(cnt[x] for x in c) >= 5]
    return clusters  # 应为 3 簇


def column_of(x0, clusters):
    for i, c in enumerate(clusters):
        if x0 <= c[-1] + 15:            # 容差
            return i + 1                # 1=tier1, 2=tier2, 3=tier3
    return len(clusters)                # 超右边界归最后一列


def parse_pdf(pdf_path):
    """解析单个 lexicon PDF，返回三级代码记录列表。"""
    with pdfplumber.open(pdf_path) as pdf:
        pages = pdf.pages
        clusters = code_columns(pages)
        assert len(clusters) == 3, f"代码列聚类数异常: {len(clusters)}"
        x_max = clusters[-1][-1]        # 最右代码列边界

        records = []
        t1_code, t1_name = "", ""
        t2_code, t2_name = "", ""
        cur = None                      # 当前正在收集名称的条目

        for p in pages:
            for row in page_rows(p):
                for w in sorted(row, key=lambda w: w["x0"]):
                    if CODE_RE.match(w["text"]):
                        # 页脚页码等：超出最右代码列太远，直接忽略
                        if w["x0"] > x_max + 100:
                            continue
                        level = column_of(w["x0"], clusters)
                        if level == 1:
                            t1_code, t1_name = w["text"], ""
                            t2_code, t2_name = "", ""
                            cur = ("t1", None)
                        elif level == 2:
                            t2_code, t2_name = w["text"], ""
                            cur = ("t2", None)
                        else:
                            full = "t" + t1_code + t2_code + w["text"]  # ★ t 前缀
                            rec = {
                                "tier1_code": t1_code, "tier1_name": t1_name.strip(),
                                "tier2_code": t2_code, "tier2_name": t2_name.strip(),
                                "tier3_code": full,   "tier3_name": "",
                            }
                            records.append(rec)
                            cur = ("t3", rec)
                    else:
                        # 非代码词 -> 追加到当前条目的名称；
                        # 但纯数字词若远在代码列之外（页码）则丢弃
                        if w["text"].isdigit() and w["x0"] > x_max + 100:
                            continue
                        if cur is None:
                            continue
                        kind, rec = cur
                        if kind == "t1":
                            t1_name += " " + w["text"]
                        elif kind == "t2":
                            t2_name += " " + w["text"]
                        elif rec is not None:
                            rec["tier3_name"] += " " + w["text"]
    return records


def write_csv(records, out_csv):
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=[
            "tier1_code", "tier1_name", "tier2_code", "tier2_name",
            "tier3_code", "tier3_name"])
        w.writeheader()
        w.writerows(records)


def process_one(pdf_path, out_csv):
    records = parse_pdf(pdf_path)
    write_csv(records, out_csv)
    ok = [r for r in records if r["tier3_code"] in ("t010101", "t010201")]
    check = "OK" if len(ok) == 2 else "!!"
    print(f"[{check}] {len(records):4d} 条  {pdf_path}  ->  {out_csv}")
    return records


def main():
    # 单文件模式
    if len(sys.argv) > 2:
        records = process_one(sys.argv[1], sys.argv[2])
        for r in records[:8]:
            print("  ", r["tier3_code"], r["tier3_name"])
        return

    # 批量模式：E:\AUTS\<year>\lexiconnoex<year>.pdf
    n_ok, n_fail = 0, 0
    for year in YEARS:
        pdf_path = os.path.join(BASE, str(year), f"lexiconnoex{year}.pdf")
        out_csv = os.path.join(BASE, str(year), f"atus_lexicon_{year}.csv")
        if not os.path.exists(pdf_path):
            print(f"[跳过] 找不到文件: {pdf_path}")
            n_fail += 1
            continue
        try:
            process_one(pdf_path, out_csv)
            n_ok += 1
        except Exception as e:
            print(f"[失败] {year}: {type(e).__name__}: {e}")
            n_fail += 1
    print(f"\n完成：成功 {n_ok} 个，失败/跳过 {n_fail} 个")


if __name__ == "__main__":
    main()
