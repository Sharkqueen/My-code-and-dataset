import os
import csv
import glob
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool


# ============================================================
# 1. 读取 YAML 配置
# ============================================================
def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ============================================================
# 2. 模型定义（必须与训练时完全一致）
# ============================================================
class DeepGATClassifier(nn.Module):
    def __init__(self, in_dim, hidden, num_classes,
                 num_layers=6, heads=4, dropout=0.3,
                 use_jk=True, pool="mean_max"):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_jk = use_jk
        self.pool = pool

        self.lin = nn.Linear(in_dim, hidden)

        self.gats = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.gats.append(
                GATConv(hidden, hidden, heads=heads,
                        concat=False, dropout=dropout)
            )
            self.norms.append(nn.LayerNorm(hidden))

        jk_in_dim = hidden * (num_layers + 1) if use_jk else hidden
        self.jk = nn.Linear(jk_in_dim, hidden) if use_jk else nn.Identity()

        cls_in = hidden * 2 if pool == "mean_max" else hidden
        self.cls = nn.Linear(cls_in, num_classes)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        x = F.relu(self.lin(x))
        x = F.dropout(x, p=self.dropout, training=self.training)

        layer_outputs = [x]
        for i in range(self.num_layers):
            h = self.gats[i](x, edge_index)
            h = self.norms[i](h + x)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = h
            layer_outputs.append(x)

        if self.use_jk:
            x = torch.cat(layer_outputs, dim=-1)
            x = self.jk(x)

        if self.pool == "mean":
            x = global_mean_pool(x, batch)
        elif self.pool == "max":
            x = global_max_pool(x, batch)
        else:
            x_mean = global_mean_pool(x, batch)
            x_max = global_max_pool(x, batch)
            x = torch.cat([x_mean, x_max], dim=-1)

        return self.cls(x)


# ============================================================
# 3. 加载 PyG 数据集
# ============================================================
class RumorGraphDataset(InMemoryDataset):
    def __init__(self, root, processed_name="rumor_graphs.pt",
                 transform=None, pre_transform=None):
        self.processed_name = processed_name
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(
            self.processed_paths[0], weights_only=False
        )

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return [self.processed_name]

    def download(self):
        pass

    def process(self):
        pass


# ============================================================
# 4. 模型加载器
# ============================================================
def load_model(cfg, device):
    model = DeepGATClassifier(
        in_dim=cfg["in_dim"],
        hidden=cfg["hidden"],
        num_classes=cfg["num_classes"],
        num_layers=cfg["num_layers"],
        heads=cfg["heads"],
        dropout=cfg["dropout"],
        use_jk=cfg["use_jk"],
        pool=cfg["pool"],
    ).to(device)

    ckpt = torch.load(cfg["ckpt_path"], map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    print(f"已加载模型: {cfg['ckpt_path']}")
    print(f"  Fold: {ckpt.get('fold')} | Best epoch: {ckpt.get('epoch')} | Best acc: {ckpt.get('acc'):.4f}")
    return model


# ============================================================
# 5. 单图推理
# ============================================================
@torch.no_grad()
def predict_single(model, data, device, class_names=None):
    model.eval()
    data = data.to(device)
    if not hasattr(data, "batch") or data.batch is None:
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

    logits = model(data)
    prob = logits.softmax(dim=1).cpu().numpy()[0]
    pred = int(prob.argmax())
    top1_prob = float(prob[pred])

    if class_names is not None:
        print(f"预测类别: {pred} ({class_names[pred]}) | 最高概率: {top1_prob:.4f}")
    else:
        print(f"预测类别: {pred} | 最高概率: {top1_prob:.4f}")
    print("四类 softmax 概率:")
    for i, p in enumerate(prob):
        name = class_names[i] if class_names else str(i)
        print(f"  {name:<12}: {p:.4f}")
    return pred, prob


# ============================================================
# 6. 文件夹推理
# ============================================================
@torch.no_grad()
def predict_folder(model, folder_path, device, class_names=None):
    model.eval()
    npz_paths = sorted(glob.glob(os.path.join(folder_path, "*.npz")))
    if len(npz_paths) == 0:
        print(f"文件夹中没有 .npz 文件: {folder_path}")
        return [], np.array([]), np.array([]), np.array([])

    file_names, preds, top1_probs, all_probs = [], [], [], []
    for path in npz_paths:
        d = np.load(path)
        data = Data(
            x=torch.tensor(d["x"], dtype=torch.float),
            edge_index=torch.tensor(d["edge_index"], dtype=torch.long),
        ).to(device)
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

        logits = model(data)
        prob = logits.softmax(dim=1).cpu().numpy()[0]
        pred = int(prob.argmax())
        top1 = float(prob[pred])

        file_names.append(os.path.basename(path))
        preds.append(pred)
        top1_probs.append(top1)
        all_probs.append(prob)

    print(f"文件夹推理完成: {len(file_names)} 个文件")
    return file_names, np.array(preds), np.array(top1_probs), np.array(all_probs)


# ============================================================
# 7. 整个 PyG 数据集推理
# ============================================================
@torch.no_grad()
def predict_dataset(model, dataset, device, batch_size=1, class_names=None):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_preds, all_labels, all_probs = [], [], []
    for data in loader:
        data = data.to(device)
        logits = model(data)
        prob = logits.softmax(dim=1).cpu()
        pred = prob.argmax(dim=1)
        all_preds.append(pred)
        all_labels.append(data.y.cpu())
        all_probs.append(prob)

    all_preds = torch.cat(all_preds).numpy()
    all_labels = torch.cat(all_labels).numpy()
    all_probs = torch.cat(all_probs).numpy()

    acc = (all_preds == all_labels).mean()
    print(f"数据集推理完成: {len(all_preds)} 个样本，准确率 {acc:.4f}")
    return all_preds, all_labels, all_probs


# ============================================================
# 8. 保存函数
# ============================================================
def save_top1_only(preds, labels, probs, class_names, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "idx", "true_label", "true_class",
            "pred_label", "pred_class", "top1_prob", "correct"
        ])
        for i in range(len(preds)):
            true_label = int(labels[i]) if labels is not None else -1
            pred_label = int(preds[i])
            top1_prob = float(probs[i][pred_label])
            true_class = class_names[true_label] if (class_names and true_label >= 0) else "unknown"
            pred_class = class_names[pred_label] if class_names else str(pred_label)
            correct = int(true_label == pred_label) if labels is not None else ""
            writer.writerow([
                i, true_label, true_class,
                pred_label, pred_class, f"{top1_prob:.6f}", correct
            ])
    print(f"预测结果已保存: {save_path}")


def save_folder_predictions(file_names, preds, top1_probs, probs,
                            class_names, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["file", "pred_label", "pred_class", "top1_prob"] + \
                 [f"prob_{i}_{name}" for i, name in enumerate(class_names)]
        writer.writerow(header)

        for i in range(len(file_names)):
            pred_label = int(preds[i])
            pred_class = class_names[pred_label] if class_names else str(pred_label)
            row = [file_names[i], pred_label, pred_class, f"{top1_probs[i]:.6f}"]
            row.extend([f"{p:.6f}" for p in probs[i]])
            writer.writerow(row)
    print(f"文件夹推理结果已保存: {save_path}")


# ============================================================
# 9. 主程序：三种模式可选
# ============================================================
if __name__ == "__main__":
    CONFIG_PATH = r"/Inference/GAT\gnn_inference.yaml"
    cfg_all = load_config(CONFIG_PATH)

    data_cfg = cfg_all["data"]
    model_cfg = cfg_all["model"]
    infer_cfg = cfg_all["inference"]

    cfg = {
        **model_cfg,
        "num_classes": data_cfg["num_classes"],
        "class_names": data_cfg.get("class_names"),
        "ckpt_path": infer_cfg["ckpt_path"],
        "device": infer_cfg.get("device", "cuda"),
    }

    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 加载模型
    model = load_model(cfg, device)

    # ---------- 自动识别 input_path：单图 or 文件夹 ----------
    input_path = infer_cfg.get("input_path", "")
    if input_path and os.path.exists(input_path):
        if os.path.isfile(input_path) and input_path.endswith(".npz"):
            # 单图推理
            print(f"检测到单图输入: {input_path}")
            d = np.load(input_path)
            single_data = Data(
                x=torch.tensor(d["x"], dtype=torch.float),
                edge_index=torch.tensor(d["edge_index"], dtype=torch.long),
            )
            pred, prob = predict_single(model, single_data, device, cfg["class_names"])
            save_top1_only(
                preds=np.array([pred]),
                labels=np.array([-1]),
                probs=prob.reshape(1, -1),
                class_names=cfg["class_names"],
                save_path=infer_cfg["single_save_path"],
            )
        elif os.path.isdir(input_path):
            # 文件夹推理
            print(f"检测到文件夹输入: {input_path}")
            file_names, preds, top1_probs, probs = predict_folder(
                model, input_path, device, cfg["class_names"]
            )
            if len(file_names) > 0:
                save_folder_predictions(
                    file_names, preds, top1_probs, probs,
                    cfg["class_names"], infer_cfg["folder_save_path"],
                )
        else:
            print(f"input_path 既不是 .npz 文件也不是目录，跳过: {input_path}")
    else:
        print(f"input_path 不存在或为空，跳过单图/文件夹推理: {input_path}")

    # ---------- 整个 PyG 数据集推理（独立开关） ----------
    if infer_cfg.get("run_dataset_inference", False):
        dataset = RumorGraphDataset(
            root=data_cfg["pyg_root"],
            processed_name=data_cfg["processed_name"],
        )
        preds, labels, probs = predict_dataset(
            model, dataset, device,
            batch_size=infer_cfg.get("batch_size", 1),
            class_names=cfg["class_names"],
        )
        save_top1_only(
            preds, labels, probs, cfg["class_names"],
            save_path=infer_cfg["save_path"],
        )