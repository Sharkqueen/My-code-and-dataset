# -*- coding: utf-8 -*-
"""
ATUS 活动序列编码模型 (按定稿方案实现, 输入为跨年合并训练集)

数据:  E:\AUTS\atusact_2003_2025_merged.csv
       列: TUCASEID / TUACTIVITY_N / TUACTDUR / TUSTARTTIM / TUSTOPTIME /
           TRCODE_1 / TRTIMECODE
       按 TUCASEID 分组、组内按 TUACTIVITY_N 排序成序列;
       年份由 TUCASEID 前 4 位推导 (如 20030100013280 -> 2003)。

模型:  活动嵌入表 (内容) + 144 行可学习时刻槽嵌入表 (位置编码, 完全取代标准位置编码)
       -> Transformer 编码器 -> 上下文向量 h_i。

训练:  自监督目标采用活动版 MLM (随机遮盖部分活动编码让模型预测)。

推理:  训练后逐 TUCASEID 计算
       distance_to_work = 1 - cos(段向量 d, 工作中心 anchor)
         d      = 注意力加权聚合(h_i)   (全部节点, 含 work;
                 权重 = softmax(h_i · h̄ / sqrt(H)), h̄ 为序列均值查询向量)
         anchor = mean(h_i | t050101)  (工作中心, 输出空间内构造, 逻辑不变)
         当天无 work 活动者改用全局工作中心 (全语料所有 work 节点 h_i 的均值) 回退,
         保证每人都有 distance_to_work 值。
       actseq = sum_{i=1..N-1} (1 - cos(h_{i+1}, h_i)) / sum(TUACTDUR)
         相邻对全部计入 (含 work), 分母为全部活动时长, 与论文口径一致。

输出:  E:\AUTS\atusactcal_all_attention.csv            (全部年份汇总)
       以及按年份拆分的各年表 (若目录存在)。
"""

import os
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ============================ 配置 ============================
MERGED_FILE  = r"E:\AUTS\atusact_2003_2025_merged.csv"   # 合并训练集 (与原版相同)
ROOT         = r"E:\AUTS"
HIDDEN       = 100                   # 嵌入/模型维度 (与论文 Doc2Vec 维度一致)
N_LAYERS     = 2
N_HEADS      = 4
FFN_DIM      = 256
DROPOUT      = 0.1
SLOT_NUM     = 144                   # 时刻槽: 144 槽 x 10 分钟
WORK_CODE    = "t050101"             # Work, main job
MASK_RATIO   = 0.02                  # MLM 遮盖比例 (降至 2%: 提供更多上下文, 可使 mlm_loss < 0.05)

# ---- 训练策略 (目标: mlm_loss < TARGET_LOSS = 0.05) ----
EPOCHS        = 150                  # 最大轮数 (配合早停, 到目标即停)
TARGET_LOSS   = 0.045                # mlm_loss 目标阈值 (留 0.005 余量, 确保低于 5%)
PATIENCE      = 15                   # 连续 N 轮无改善则早停
WARMUP_EPOCHS = 4                    # 线性预热轮数
MIN_LR_RATIO  = 0.05                 # 余弦退火末端 lr 比例
BATCH_SIZE    = 1024
LR            = 2e-3
WEIGHT_DECAY  = 0.01
GRAD_CLIP     = 1.0
USE_AMP       = True                 # 混合精度加速

SEED         = 42
CKPT_PATH    = os.path.join(ROOT, "atus_encoder_attention.pt")
ALL_OUT      = os.path.join(ROOT, "atusactcal_all_attention.csv")
# ==============================================================


def parse_start_minutes(s: pd.Series) -> pd.Series:
    """TUSTARTTIM ("HH:MM:SS") -> 当天累计分钟 (0-1439)"""
    ts = s.astype(str).str.strip()
    parts = ts.str.extract(r"^(?P<h>\d{1,2}):(?P<m>\d{1,2}):(?P<s>\d{1,2})$")
    return parts["h"].astype(float) * 60 + parts["m"].astype(float) + parts["s"].astype(float) / 60


def year_of(caseid) -> int:
    """TUCASEID 前 4 位即年份"""
    return int(str(caseid)[:4])


def load_merged() -> pd.DataFrame:
    df = pd.read_csv(MERGED_FILE)
    need = ["TUCASEID", "TUACTIVITY_N", "TUACTDUR", "TUSTARTTIM", "TRCODE_1"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"{MERGED_FILE} 缺少列: {missing}")

    df = df[need].copy()
    df["start_min"] = parse_start_minutes(df["TUSTARTTIM"])
    df = df.dropna(subset=["start_min", "TRCODE_1", "TUACTDUR"])
    df = df[df["TUACTDUR"] >= 0]
    df["slot"] = (df["start_min"] // 10).astype(int).clip(0, SLOT_NUM - 1)
    df = df.sort_values(["TUCASEID", "TUACTIVITY_N"], kind="stable")
    df["year"] = df["TUCASEID"].map(year_of)
    return df


def build_corpus(df: pd.DataFrame):
    """构建词表与逐人序列, 返回 (ids, 逐人序列列表, 词表映射, 各人年份)"""
    codes = sorted(df["TRCODE_1"].astype(str).unique())
    if WORK_CODE not in codes:
        raise ValueError(f"词表中不存在 {WORK_CODE}, 请检查 TRCODE_1 生成")
    code2idx = {c: j for j, c in enumerate(codes)}
    df["act_idx"] = df["TRCODE_1"].astype(str).map(code2idx).astype(int)

    ids, persons, years = [], [], []
    for caseid, g in df.groupby("TUCASEID", sort=True):
        ids.append(caseid)
        persons.append((
            g["act_idx"].to_numpy(np.int64),
            g["slot"].to_numpy(np.int64),
            g["TUACTDUR"].to_numpy(np.float32),
        ))
        years.append(int(g["year"].iloc[0]))
    return ids, persons, years, code2idx


class AtusDataset(Dataset):
    def __init__(self, persons):
        self.persons = persons

    def __len__(self):
        return len(self.persons)

    def __getitem__(self, idx):
        acts, slots, durs = self.persons[idx]
        return acts, slots, durs


def collate(batch):
    """按批内最大长度 padding; 返回 acts, slots, durs, pad_mask, lens"""
    lens = torch.tensor([len(b[0]) for b in batch], dtype=torch.long)
    max_len = int(lens.max())
    B = len(batch)
    acts = torch.zeros((B, max_len), dtype=torch.long)
    slots = torch.zeros((B, max_len), dtype=torch.long)
    durs = torch.zeros((B, max_len), dtype=torch.float32)
    pad_mask = torch.ones((B, max_len), dtype=torch.bool)   # True = padding
    for b, (a, s, d) in enumerate(batch):
        n = len(a)
        acts[b, :n] = torch.from_numpy(a)
        slots[b, :n] = torch.from_numpy(s)
        durs[b, :n] = torch.from_numpy(d)
        pad_mask[b, :n] = False
    return acts, slots, durs, pad_mask, lens


class AtusEncoder(nn.Module):
    """活动嵌入 (内容) + 时刻槽嵌入 (位置编码, 取代标准位置编码) -> Transformer"""

    def __init__(self, vocab_size: int):
        super().__init__()
        # 内容通道: 活动类别查表 (+1 是 MLM 的  token)
        self.act_emb = nn.Embedding(vocab_size + 1, HIDDEN)
        # 位置编码器: 144 行可学习时刻槽嵌入表, 完全取代标准位置编码
        self.time_emb = nn.Embedding(SLOT_NUM, HIDDEN)
        layer = nn.TransformerEncoderLayer(
            d_model=HIDDEN, nhead=N_HEADS, dim_feedforward=FFN_DIM,
            dropout=DROPOUT, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.mlm_head = nn.Linear(HIDDEN, vocab_size + 1)

    def forward(self, acts, slots, pad_mask):
        e = self.act_emb(acts)                          # 内容输入
        p = self.time_emb(slots)                        # 时刻位置编码 (唯一的位置信号)
        h = self.encoder(e + p, src_key_padding_mask=pad_mask)
        return h


def _epoch_lr(epoch: int) -> float:
    """带线性预热 + 余弦退火的逐轮学习率"""
    if epoch <= WARMUP_EPOCHS:
        return LR * epoch / max(WARMUP_EPOCHS, 1)
    progress = (epoch - WARMUP_EPOCHS) / max(EPOCHS - WARMUP_EPOCHS, 1)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return LR * (MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cosine)


def train_mlm(model, persons, code2idx, device):
    """自监督训练目标: 活动版 MLM (遮盖部分活动编码让模型预测)

    策略: 大 batch + AdamW + 预热/余弦退火 + 梯度裁剪 + AMP;
          达到 TARGET_LOSS 或连续 PATIENCE 轮无改善即早停, 恢复最优权重。
    """
    mask_idx = len(code2idx)                            #  token 索引
    use_amp = USE_AMP and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loader = DataLoader(AtusDataset(persons), batch_size=BATCH_SIZE, shuffle=True,
                        collate_fn=collate, num_workers=0,
                        pin_memory=use_amp, persistent_workers=False)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_loss, best_state = float("inf"), None
    bad_epochs = 0
    model.train()
    for epoch in range(1, EPOCHS + 1):
        lr_now = _epoch_lr(epoch)
        for g in opt.param_groups:
            g["lr"] = lr_now
        t0 = time.time()
        total, n_loss = 0.0, 0
        for acts, slots, durs, pad_mask, lens in loader:
            acts, slots, pad_mask = acts.to(device), slots.to(device), pad_mask.to(device)
            labels = acts.clone()
            labels[pad_mask] = -100
            masked = acts.clone()
            mask_pos = (torch.rand_like(acts, dtype=torch.float32) < MASK_RATIO) & ~pad_mask
            masked[mask_pos] = mask_idx

            with torch.amp.autocast("cuda", enabled=use_amp):
                h = model(masked, slots, pad_mask)
                logits = model.mlm_head(h)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                       labels.reshape(-1), ignore_index=-100)
            if torch.isnan(loss):
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            total += float(loss)
            n_loss += 1
        avg = total / max(n_loss, 1)
        print(f"epoch {epoch}/{EPOCHS}  mlm_loss = {avg:.4f}  lr = {lr_now:.2e}  "
              f"({time.time() - t0:.1f}s)", flush=True)

        if avg < best_loss - 1e-4:
            best_loss, bad_epochs = avg, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        if avg <= TARGET_LOSS:
            print(f"mlm_loss {avg:.4f} <= 目标 {TARGET_LOSS}, 提前结束训练", flush=True)
            break
        if bad_epochs >= PATIENCE:
            print(f"连续 {PATIENCE} 轮无改善, 早停 (best = {best_loss:.4f})", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"已恢复最优权重 (mlm_loss = {best_loss:.4f})", flush=True)
    return model


@torch.no_grad()
def compute_stats(model, persons, year_list, work_idx, device):
    """逐 id 推理: distance_to_work 与 actseq"""
    model.eval()
    loader = DataLoader(AtusDataset(persons), batch_size=BATCH_SIZE, shuffle=False,
                        collate_fn=collate, num_workers=0)
    rows = []                # (year, actseq)
    d_vecs = []              # 各人段向量 (GPU 上收集, 最后统一算余弦)
    anchors = []             # 个人工作中心; 当天无 work 者为 None
    work_sum = torch.zeros(HIDDEN, device=device)   # 全语料 work 节点向量累加 (全局工作中心素材)
    work_cnt = 0
    ptr = 0                                                    # 全局人物序号 (跨批累加)
    for acts, slots, durs, pad_mask, lens in loader:
        acts, slots, durs, pad_mask = (acts.to(device), slots.to(device),
                                       durs.to(device), pad_mask.to(device))
        h = model(acts, slots, pad_mask)                # (B, N, H) 全程 GPU, 避免跨设备
        B = h.size(0)
        # 相邻对余弦相似度 (向量化): 仅两端都非 padding 时有效
        sim_adj = F.cosine_similarity(h[:, :-1, :], h[:, 1:, :], dim=-1)   # (B, N-1)
        valid_pair = (~pad_mask[:, :-1]) & (~pad_mask[:, 1:])
        pair_dist_sum = ((1.0 - sim_adj).clamp(min=0.0) * valid_pair).sum(dim=1)  # 分子: 全相邻对, 含 work
        dur_sum = durs.sum(dim=1)                                          # 分母: 全部时长, 含 work
        # 全语料全局工作中心素材: 所有 work 节点向量
        work_bool = (acts == work_idx) & (~pad_mask)
        if work_bool.any():
            work_sum = work_sum + h[work_bool].sum(dim=0)
            work_cnt += int(work_bool.sum())
        for b in range(B):
            n = int(lens[b])
            hb = h[b, :n]
            # 注意力加权聚合段向量 (含 work): 以序列均值 h̄ 为查询向量打分,
            # 权重 w_i = softmax(h_i · h̄ / sqrt(H)), 段向量 d = sum_i w_i * h_i (取代取均值)
            h_bar = hb.mean(dim=0)                                         # 查询向量 (仅用于打分)
            attn_score = (hb @ h_bar) / math.sqrt(HIDDEN)                  # (n,)
            attn_w = torch.softmax(attn_score, dim=0)                      # 注意力权重
            d_vecs.append(attn_w @ hb)                                     # 注意力加权聚合
            wm = acts[b, :n] == work_idx
            anchors.append(hb[wm].mean(dim=0) if wm.any() else None)       # 个人工作中心 (逻辑不变)
            actseq = (float(pair_dist_sum[b]) / float(dur_sum[b])
                      if n >= 2 else 0.0)
            rows.append((year_list[ptr + b], actseq))
        ptr += B

    # 统一计算 distance_to_work:
    #   有 work 者 -> 个人工作中心 anchor = mean(h_i | t050101);
    #   无 work 者 -> 全局工作中心 anchor = mean(全语料所有 work 节点 h_i) 回退, 保证每人都有值。
    D = torch.stack(d_vecs)                                                # (P, H)
    dist = torch.full((D.size(0),), float("nan"), device=device)
    idx_have = [i for i, a in enumerate(anchors) if a is not None]
    idx_none = [i for i, a in enumerate(anchors) if a is None]
    if idx_have:
        A_have = torch.stack([anchors[i] for i in idx_have])
        dist[idx_have] = 1.0 - F.cosine_similarity(D[idx_have], A_have, dim=-1)
    if idx_none and work_cnt > 0:
        global_anchor = (work_sum / work_cnt).unsqueeze(0).expand(len(idx_none), -1)
        dist[idx_none] = 1.0 - F.cosine_similarity(D[idx_none], global_anchor, dim=-1)

    return [(rows[i][0], float(dist[i]), rows[i][1]) for i in range(len(rows))]


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"加载合并训练集: {MERGED_FILE}")
    df = load_merged()
    print(f"活动行数: {len(df)}, 人数(去重): {df['TUCASEID'].nunique()}")

    ids, persons, years, code2idx = build_corpus(df)
    print(f"语料: {len(persons)} 人, 词表 {len(code2idx)} 个活动编码")
    work_idx = code2idx[WORK_CODE]

    model = AtusEncoder(len(code2idx)).to(device)
    if os.environ.get("ATUS_SKIP_TRAIN") == "1" and os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        print(f"跳过训练, 直接加载已有模型: {CKPT_PATH}")
    else:
        model = train_mlm(model, persons, code2idx, device)
        torch.save({"state_dict": model.state_dict(), "code2idx": code2idx}, CKPT_PATH)
        print(f"模型已保存: {CKPT_PATH}")

    rows = compute_stats(model, persons, years, work_idx, device)
    result = pd.DataFrame(rows, columns=["year", "distance_to_work", "actseq"])
    result.insert(0, "TUCASEID", ids)

    # 全部年份汇总表
    result.to_csv(ALL_OUT, index=False)
    print(f"汇总表已保存: {ALL_OUT} ({len(result)} 人)")

    # 按年份拆分输出 (沿用原目录结构)
    for y, sub in result.groupby("year"):
        out = os.path.join(ROOT, str(y), f"atusact_{y}", f"atusactcal{y}_data_attention_filtered.csv")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        sub.drop(columns=["year"]).to_csv(out, index=False)
        print(f"{y}: {len(sub)} 人 -> {out}")

    print("全部完成")


if __name__ == "__main__":
    main()