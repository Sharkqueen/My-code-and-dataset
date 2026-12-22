# ============================================================
# 深层 GAT 谣言检测 —— 精简训练脚本（带详细注释）
# 流程：加载 PyG 数据 → 分层五折 → 训练深层 GAT → 统计总体/每类指标
#       → 保存每折最优模型 → 全量数据训练综合模型
# ============================================================

import os
import csv
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import InMemoryDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix


# ---------- 读取 YAML 配置 ----------
def load_config(path):
    """读取 YAML 配置文件，返回 dict"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------- 加载 PyG 数据集 ----------
class RumorGraphDataset(InMemoryDataset):
    """
    读取预处理阶段生成的 processed/rumor_graphs.pt。
    每个样本是一张事件传播图，含 x（节点特征）、edge_index（边）、y（标签）。
    """

    def __init__(self, root, processed_name="rumor_graphs.pt"):
        self.processed_name = processed_name
        super().__init__(root)
        # PyTorch 2.6+ 默认 weights_only=True，会拦截 PyG 自定义类，必须显式关闭
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return []  # 原始文件不由 PyG 管理

    @property
    def processed_file_names(self):
        return [self.processed_name]

    def download(self):
        pass

    def process(self):
        pass  # 数据已生成，不再重复处理


# ---------- 深层 GAT 模型 ----------
class DeepGAT(nn.Module):
    """
    深层 GAT：
      - 输入线性投影
      - 多层 GATConv，每层后接残差 + LayerNorm + ReLU + Dropout
      - 可选 Jumping Knowledge：拼接所有层输出，保留浅层局部信息
      - 图级池化：mean / max / mean+max
      - 分类头输出 num_classes 维 logits
    """

    def __init__(self, in_dim, hidden, num_classes, num_layers=6,
                 heads=4, dropout=0.3, use_jk=True, pool="mean_max"):
        super().__init__()
        self.dropout, self.use_jk, self.pool = dropout, use_jk, pool

        # 输入投影：in_dim -> hidden
        self.lin = nn.Linear(in_dim, hidden)

        # 多层 GAT，concat=False 表示多头输出取平均，保持 hidden 维度便于残差相加
        self.gats = nn.ModuleList([
            GATConv(hidden, hidden, heads=heads, concat=False, dropout=dropout)
            for _ in range(num_layers)
        ])
        # 每层 GAT 后接 LayerNorm，稳定深层训练
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(num_layers)])

        # Jumping Knowledge：拼接所有层输出后线性降维
        jk_dim = hidden * (num_layers + 1) if use_jk else hidden
        self.jk = nn.Linear(jk_dim, hidden) if use_jk else nn.Identity()

        # 分类头输入维度取决于池化方式
        self.cls = nn.Linear(hidden * 2 if pool == "mean_max" else hidden, num_classes)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # 输入投影 + ReLU + Dropout
        x = F.dropout(F.relu(self.lin(x)), self.dropout, self.training)

        layer_outputs = [x]  # 记录每层输出，供 JK 使用
        for gat, norm in zip(self.gats, self.norms):
            # 残差连接 + LayerNorm + ReLU + Dropout
            x = F.dropout(F.relu(norm(gat(x, edge_index) + x)), self.dropout, self.training)
            layer_outputs.append(x)

        # Jumping Knowledge：拼接所有层
        if self.use_jk:
            x = self.jk(torch.cat(layer_outputs, dim=-1))

        # 图级池化：把节点表示聚合成图表示
        if self.pool == "mean":
            x = global_mean_pool(x, batch)
        elif self.pool == "max":
            x = global_max_pool(x, batch)
        else:  # mean_max
            x = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=-1)

        return self.cls(x)


# ---------- 单轮评估（train/test 共用） ----------
def run_epoch(model, loader, criterion, device, num_classes, train=False):
    """
    跑一个 epoch，返回：
      loss, acc, 每类 loss, 每类 acc, 所有预测, 所有真实标签
    train=True 时执行反向传播和参数更新。
    """
    model.train() if train else model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    cls_loss = np.zeros(num_classes)
    cls_cnt = np.zeros(num_classes, dtype=np.int64)
    cls_correct = np.zeros(num_classes, dtype=np.int64)
    preds, labels = [], []

    # 训练时启用梯度，评估时关闭梯度
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for data in loader:
            data = data.to(device)
            if train:
                model.optimizer.zero_grad()

            out = model(data)
            loss_vec = criterion(out, data.y)  # 每个样本的 loss

            if train:
                loss_vec.mean().backward()
                model.optimizer.step()

            # 累加总体指标
            loss_sum += loss_vec.sum().item()
            pred = out.argmax(dim=1)
            correct += (pred == data.y).sum().item()
            total += data.y.size(0)
            preds.append(pred.cpu())
            labels.append(data.y.cpu())

            # 按类别累加 loss、样本数、正确数
            for c in range(num_classes):
                mask = (data.y == c)
                n = mask.sum().item()
                if n:
                    cls_loss[c] += loss_vec[mask].sum().item()
                    cls_cnt[c] += n
                    cls_correct[c] += (pred[mask] == data.y[mask]).sum().item()

    # 计算每类平均 loss 和 acc
    cls_loss_avg = np.divide(cls_loss, cls_cnt, out=np.zeros(num_classes), where=cls_cnt > 0)
    cls_acc = np.divide(cls_correct, cls_cnt, out=np.zeros(num_classes), where=cls_cnt > 0)

    return (loss_sum / total, correct / total, cls_loss_avg, cls_acc,
            torch.cat(preds).numpy(), torch.cat(labels).numpy())


# ---------- 单折训练 ----------
def train_fold(dataset, train_idx, test_idx, cfg, device, fold_id):
    """
    训练并评估一折：
      - 逐轮跑 train/test，记录最佳 epoch 的模型和预测
      - 每 print_every 轮打印总体和每类指标
      - 结束时保存该折最优模型和每类指标 CSV
    """
    train_loader = DataLoader([dataset[i] for i in train_idx],
                              batch_size=cfg["batch_size"], shuffle=True)
    test_loader = DataLoader([dataset[i] for i in test_idx],
                             batch_size=cfg["batch_size"], shuffle=False)

    # 实例化模型
    model = DeepGAT(**{k: cfg[k] for k in
                       ["in_dim", "hidden", "num_classes", "num_layers",
                        "heads", "dropout", "use_jk", "pool"]}).to(device)
    model.optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                                       weight_decay=cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss(reduction="none")  # 逐样本 loss，便于按类统计

    # 记录最佳 epoch
    best = {"acc": 0.0, "epoch": 0, "state": None, "preds": None, "labels": None,
            "cls_loss": None, "cls_acc": None}
    names = cfg.get("class_names") or [str(i) for i in range(cfg["num_classes"])]

    for epoch in range(1, cfg["epochs"] + 1):
        # 训练一轮
        tr_loss, tr_acc, tr_cls_loss, tr_cls_acc, _, _ = run_epoch(
            model, train_loader, criterion, device, cfg["num_classes"], train=True)
        # 测试一轮
        te_loss, te_acc, te_cls_loss, te_cls_acc, preds, labels = run_epoch(
            model, test_loader, criterion, device, cfg["num_classes"], train=False)

        # 更新最佳 epoch
        if te_acc > best["acc"]:
            best.update({"acc": te_acc, "epoch": epoch,
                         "state": {k: v.cpu().clone() for k, v in model.state_dict().items()},
                         "preds": preds, "labels": labels,
                         "cls_loss": te_cls_loss, "cls_acc": te_cls_acc})

        # 每 print_every 轮打印
        if epoch % cfg["print_every"] == 0:
            print(f"  [Fold {fold_id}] Ep {epoch:03d} | "
                  f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                  f"test loss {te_loss:.4f} acc {te_acc:.4f}")
            if cfg.get("report_per_class"):
                for c in range(cfg["num_classes"]):
                    print(f"      {names[c]}: train loss {tr_cls_loss[c]:.4f} acc {tr_cls_acc[c]:.4f} | "
                          f"test loss {te_cls_loss[c]:.4f} acc {te_cls_acc[c]:.4f}")

    # ---------- 用最佳 epoch 的预测算每类 precision/recall/f1 ----------
    metrics = None
    if cfg.get("report_per_class"):
        p, r, f1, sup = precision_recall_fscore_support(
            best["labels"], best["preds"], labels=range(cfg["num_classes"]), zero_division=0)
        metrics = {"fold": fold_id, "epoch": best["epoch"], "class_names": names,
                   "precision": p.tolist(), "recall": r.tolist(), "f1": f1.tolist(),
                   "support": sup.tolist(),
                   "test_loss_per_class": best["cls_loss"].tolist(),
                   "test_acc_per_class": best["cls_acc"].tolist()}

        print(f"\n  [Fold {fold_id}] Per-class @ epoch {best['epoch']}:")
        for c in range(cfg["num_classes"]):
            print(f"    {names[c]:<12} acc {best['cls_acc'][c]:.4f} prec {p[c]:.4f} "
                  f"rec {r[c]:.4f} f1 {f1[c]:.4f} support {sup[c]} loss {best['cls_loss'][c]:.4f}")

        # 混淆矩阵
        print(confusion_matrix(best["labels"], best["preds"], labels=range(cfg["num_classes"])))

        # 保存每类指标 CSV
        if cfg.get("save_per_class_report"):
            os.makedirs(cfg["log_dir"], exist_ok=True)
            path = os.path.join(cfg["log_dir"], f"per_class_fold{fold_id}.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["class", "acc", "precision", "recall", "f1", "support", "test_loss"])
                for c in range(cfg["num_classes"]):
                    w.writerow([names[c], best["cls_acc"][c], p[c], r[c], f1[c], sup[c], best["cls_loss"][c]])

    # ---------- 保存该折最优模型 ----------
    os.makedirs(cfg["model_dir"], exist_ok=True)
    path = os.path.join(cfg["model_dir"], f"gat_fold{fold_id}_best.pt")
    torch.save({"fold": fold_id, "epoch": best["epoch"], "acc": best["acc"],
                "state_dict": best["state"], "config": cfg, "per_class_metrics": metrics}, path)
    print(f"  [Fold {fold_id}] best acc {best['acc']:.4f} @ ep {best['epoch']} -> {path}")
    return best["acc"], best["epoch"], metrics


# ---------- 全量数据综合模型 ----------
def train_final(dataset, cfg, device):
    """
    用全部数据训练一个综合模型，保存为 gat_final_best.pt。
    该模型见过全部数据，不能用来报告泛化准确率；
    泛化性能仍以五折交叉验证的均值为准。
    """
    loader = DataLoader([dataset[i] for i in range(len(dataset))],
                        batch_size=cfg["batch_size"], shuffle=True)

    model = DeepGAT(**{k: cfg[k] for k in
                       ["in_dim", "hidden", "num_classes", "num_layers",
                        "heads", "dropout", "use_jk", "pool"]}).to(device)
    model.optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                                       weight_decay=cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    epochs = cfg.get("final_epochs", cfg["epochs"])

    print(f"\n===== 综合模型（全量 {len(dataset)} 样本，{epochs} 轮） =====")
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for data in loader:
            data = data.to(device)
            model.optimizer.zero_grad()
            out = model(data)
            loss = criterion(out, data.y)
            loss.backward()
            model.optimizer.step()

            loss_sum += loss.item() * data.y.size(0)
            correct += (out.argmax(1) == data.y).sum().item()
            total += data.y.size(0)

        if epoch % cfg["print_every"] == 0 or epoch == epochs:
            print(f"  [Final] Ep {epoch:03d} loss {loss_sum/total:.4f} acc {correct/total:.4f}")

    # 保存综合模型
    os.makedirs(cfg["model_dir"], exist_ok=True)
    path = os.path.join(cfg["model_dir"], "gat_final_best.pt")
    torch.save({"epoch": epoch, "state_dict": model.state_dict(), "config": cfg}, path)
    print(f"综合模型已保存: {path}")


# ---------- 主程序 ----------
def main(config_path):
    # 读取 YAML 并合并模型 / 训练 / 输出配置
    cfg_all = load_config(config_path)
    cfg = {**cfg_all["model"], **cfg_all["train"], **cfg_all["output"],
           "num_classes": cfg_all["data"]["num_classes"],
           "class_names": cfg_all["data"].get("class_names")}

    # 随机种子
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 加载数据集
    dataset = RumorGraphDataset(cfg_all["data"]["pyg_root"], cfg_all["data"]["processed_name"])
    print(f"样本数: {len(dataset)}")

    # 分层五折划分：每类样本均匀分到 5 折
    labels = np.array([int(dataset[i].y.item()) for i in range(len(dataset))])
    rng = np.random.RandomState(cfg["seed"])
    num_folds = cfg_all["data"]["num_folds"]
    folds = [[] for _ in range(num_folds)]
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        for k in range(num_folds):
            folds[k].extend(idx[k::num_folds])

    # 逐折训练
    accs, epochs, per_class = [], [], []
    for k in range(num_folds):
        test_idx = folds[k]
        train_idx = [i for j in range(num_folds) if j != k for i in folds[j]]
        print(f"\n===== Fold {k+1}/{num_folds} | train {len(train_idx)} test {len(test_idx)} =====")
        a, e, m = train_fold(dataset, train_idx, test_idx, cfg, device, k + 1)
        accs.append(a)
        epochs.append(e)
        if m:
            per_class.append(m)

    # 五折汇总
    print("\n===== 5-Fold Summary =====")
    for i, (a, e) in enumerate(zip(accs, epochs), 1):
        print(f"Fold {i}: acc {a:.4f} @ ep {e}")
    print(f"Mean acc: {np.mean(accs):.4f} ± {np.std(accs):.4f}")

    # 每类指标 5 折平均
    if per_class:
        names = per_class[0]["class_names"]
        nc = len(names)
        print("\n===== Per-class 5-Fold Mean =====")
        for c in range(nc):
            a = [m["test_acc_per_class"][c] for m in per_class]
            p = [m["precision"][c] for m in per_class]
            r = [m["recall"][c] for m in per_class]
            f1 = [m["f1"][c] for m in per_class]
            s = [m["support"][c] for m in per_class]
            l = [m["test_loss_per_class"][c] for m in per_class]
            print(f"  {names[c]:<12} acc {np.mean(a):.4f}±{np.std(a):.4f} prec {np.mean(p):.4f} "
                  f"rec {np.mean(r):.4f} f1 {np.mean(f1):.4f} support {np.mean(s):.0f} loss {np.mean(l):.4f}")

        # 保存 5 折每类汇总 CSV
        if cfg.get("save_per_class_report"):
            os.makedirs(cfg["log_dir"], exist_ok=True)
            path = os.path.join(cfg["log_dir"], "per_class_5fold_summary.csv")
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["class", "acc_mean", "acc_std", "precision_mean", "precision_std",
                            "recall_mean", "f1_mean", "support_mean", "loss_mean"])
                for c in range(nc):
                    a = [m["test_acc_per_class"][c] for m in per_class]
                    p = [m["precision"][c] for m in per_class]
                    r = [m["recall"][c] for m in per_class]
                    f1 = [m["f1"][c] for m in per_class]
                    s = [m["support"][c] for m in per_class]
                    l = [m["test_loss_per_class"][c] for m in per_class]
                    w.writerow([names[c], np.mean(a), np.std(a), np.mean(p), np.std(p),
                                np.mean(r), np.mean(f1), np.mean(s), np.mean(l)])

    # 全量数据训练综合模型
    if cfg.get("train_final_model", True):
        train_final(dataset, cfg, device)


if __name__ == "__main__":
    main(r"/Train/Gat\gnn_train.yaml")