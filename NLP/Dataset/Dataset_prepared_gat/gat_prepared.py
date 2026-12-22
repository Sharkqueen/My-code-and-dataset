import os
import glob
import numpy as np
from collections import defaultdict
import torch
from torch_geometric.data import Data, InMemoryDataset


# ================= 配置 =================
TREE_PATH = r"C:\Users\Administrator\Desktop\4\data\rumor_detection_acl2017\twitter15\data.TD_RvNN.vol_5000.txt"
LABEL_PATH = r"C:\Users\Administrator\Desktop\4\data\rumor_detection_acl2017\twitter15\Twitter15_label_All.txt"
NPZ_DIR = r"F:\NLP_Dataset\GNN\twitter15"          # .npz 输出目录
PYG_ROOT = r"F:\NLP_Dataset\GNN\twitter15_pyg"     # PyG 数据集根目录
FEAT_DIM = 5000
MAX_INDEX = 5000
os.makedirs(NPZ_DIR, exist_ok=True)

# ================= 1. 读标签 =================
label_map = {}
with open(LABEL_PATH, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 3:
            continue
        label, eid = parts[0].lower(), parts[2]
        if label in ("non-rumor", "news"):
            label_map[eid] = 0
        elif label == "false":
            label_map[eid] = 1
        elif label == "true":
            label_map[eid] = 2
        elif label == "unverified":
            label_map[eid] = 3

print(f"标签数: {len(label_map)}")

# ================= 2. 按事件分组读传播树 =================
event_rows = defaultdict(list)
with open(TREE_PATH, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 6:
            continue
        event_rows[parts[0]].append(parts)

print(f"事件数: {len(event_rows)}")

# ================= 3. 逐事件生成 .npz =================
def parse_vec(vec_str):
    indices, freqs = [], []
    for pair in vec_str.split():
        if ":" not in pair:
            continue
        idx_str, freq_str = pair.split(":")
        idx = int(idx_str)
        if idx < MAX_INDEX:
            indices.append(idx)
            freqs.append(float(freq_str))
    return indices, freqs

saved, skipped = 0, 0
for eid, rows in event_rows.items():
    if eid not in label_map:
        skipped += 1
        continue

    node_ids = []
    for parts in rows:
        node_id = parts[2]
        if node_id not in node_ids:
            node_ids.append(node_id)
    node2idx = {nid: i for i, nid in enumerate(node_ids)}
    N = len(node_ids)

    x = np.zeros((N, FEAT_DIM), dtype=np.float32)
    edge_src, edge_dst = [], []

    for parts in rows:
        parent_id, node_id, vec_str = parts[1], parts[2], parts[5]
        cur_idx = node2idx[node_id]

        indices, freqs = parse_vec(vec_str)
        if len(indices) > 0:
            x[cur_idx, np.array(indices)] = np.array(freqs)

        if parent_id != "None" and parent_id in node2idx:
            edge_src.append(node2idx[parent_id])
            edge_dst.append(cur_idx)

    edge_index = np.array([edge_src, edge_dst], dtype=np.int64)
    y = np.array(label_map[eid], dtype=np.int64)

    np.savez(os.path.join(NPZ_DIR, f"{eid}.npz"),
             x=x, edge_index=edge_index, y=y)
    saved += 1

print(f"已保存 .npz: {saved}, 跳过(无标签): {skipped}")

# ================= 4. .npz -> PyG InMemoryDataset =================
class RumorGraphDataset(InMemoryDataset):
    def __init__(self, root, npz_dir, transform=None, pre_transform=None):
        self.npz_dir = npz_dir
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ["rumor_graphs.pt"]

    def download(self):
        pass

    def process(self):
        data_list = []
        npz_paths = sorted(glob.glob(os.path.join(self.npz_dir, "*.npz")))
        print(f"开始转换 {len(npz_paths)} 个 .npz")
        for path in npz_paths:
            d = np.load(path)
            data_list.append(Data(
                x=torch.tensor(d["x"], dtype=torch.float),
                edge_index=torch.tensor(d["edge_index"], dtype=torch.long),
                y=torch.tensor([int(d["y"])], dtype=torch.long),
            ))
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
        print(f"已保存 PyG 数据集: {self.processed_paths[0]}，共 {len(data_list)} 张图")


if __name__ == "__main__":
    ds = RumorGraphDataset(root=PYG_ROOT, npz_dir=NPZ_DIR)
    print(ds)
    print(ds[0])   # Data(x=[N,5000], edge_index=[2,E], y=[1])