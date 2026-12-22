"""
YOLO → Qwen3-VL-8B 微调 JSONL 转换脚本
运行方式：python dataset_yolo2qwen3vl8b.py
YAML 路径：在下方 CONFIG_PATH 变量中修改
输出格式：bbox_2d 使用 0-999 相对坐标（Qwen3-VL grounding 规范）
输出文件：JSONL（每行一个 JSON 对象），可直接被 datasets.load_dataset("json", ...) 读取
"""

import json
import yaml
from pathlib import Path
from PIL import Image

# ============================================================
# ★ 在这里指定你的 YAML 配置文件路径 ★
CONFIG_PATH = r"F:\Python-Project\Qwen3_VL\Dataset\dataset_yaml\yolo_dataset.yaml"
# ============================================================


def yolo_to_qwen_bbox(cx_norm, cy_norm, w_norm, h_norm, img_w, img_h):
    """
    先将 YOLO 归一化坐标还原为绝对像素，再转为 Qwen 0-999 相对坐标。
    返回 [x1, y1, x2, y2] 整数列表。
    """
    # 1. 还原为绝对像素
    cx = cx_norm * img_w
    cy = cy_norm * img_h
    w = w_norm * img_w
    h = h_norm * img_h

    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2

    # 2. 裁剪到图像边界内
    x1 = max(0.0, min(x1, img_w - 1))
    y1 = max(0.0, min(y1, img_h - 1))
    x2 = max(0.0, min(x2, img_w - 1))
    y2 = max(0.0, min(y2, img_h - 1))

    # 3. 映射到 0-999 相对坐标
    x1_q = max(0, min(999, int(round(x1 / img_w * 999))))
    y1_q = max(0, min(999, int(round(y1 / img_h * 999))))
    x2_q = max(0, min(999, int(round(x2 / img_w * 999))))
    y2_q = max(0, min(999, int(round(y2 / img_h * 999))))

    return [x1_q, y1_q, x2_q, y2_q]


def process_image(image_path, label_dir, class_names, prompt):
    """
    处理单张图像，返回 Qwen3-VL 格式样本；无标注则返回 None。
    image 字段使用绝对路径，避免训练时相对路径解析失败。
    """
    # 查找对应 label txt，无则跳过
    label_file = label_dir / f"{image_path.stem}.txt"
    if not label_file.exists():
        return None

    # 读取原始图像尺寸
    try:
        with Image.open(image_path) as img:
            img_w, img_h = img.size
    except Exception as e:
        print(f"[WARN] 无法读取图像 {image_path}: {e}")
        return None

    # 解析 YOLO 标注并转换坐标
    bboxes = []
    labels = []
    with open(label_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            class_id = int(parts[0])
            cx_norm, cy_norm, w_norm, h_norm = map(float, parts[1:5])

            bbox = yolo_to_qwen_bbox(cx_norm, cy_norm, w_norm, h_norm, img_w, img_h)
            bboxes.append(bbox)
            # class_names 的 key 在 YAML 里是 int，这里做兼容
            label_name = class_names.get(class_id, class_names.get(str(class_id), f"class_{class_id}"))
            labels.append(label_name)

    if not bboxes:
        return None

    # 构造答案：Qwen3-VL grounding 推荐格式（紧凑 JSON，避免缩进带来的额外 token）
    answer_items = [{"bbox_2d": b, "label": l} for b, l in zip(bboxes, labels)]
    answer_text = json.dumps(answer_items, ensure_ascii=False)

    return {
        # 绝对路径，UnslothVisionDataCollator 可直接打开
        "image": str(image_path.resolve()),
        "conversations": [
            {"from": "human", "value": f"<image>\n{prompt}"},
            {"from": "gpt", "value": answer_text}
        ]
    }


def process_split(split_name, image_dir, label_dir, output_json,
                  class_names, prompt, extensions):
    """处理一个数据 split（train/val/test），输出 JSONL"""
    # 收集图像文件
    image_paths = []
    for ext in extensions:
        image_paths.extend(image_dir.glob(f"*{ext}"))
        image_paths.extend(image_dir.glob(f"*{ext.upper()}"))
    image_paths = sorted(set(image_paths))

    print(f"\n[{split_name.upper()}] 图像 {len(image_paths)} 张 → {output_json}")

    # 逐图转换，跳过无标注样本
    samples = []
    skipped = 0
    for img_path in image_paths:
        sample = process_image(img_path, label_dir, class_names, prompt)
        if sample:
            samples.append(sample)
        else:
            skipped += 1

    # 写出 JSONL（每行一个 JSON 对象），输出目录不存在时自动创建
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"[{split_name.upper()} DONE] 转换 {len(samples)} 个，跳过 {skipped} 个")


def main():
    # 加载 YAML 配置
    print(f"[INFO] 加载配置: {CONFIG_PATH}")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # YAML 中 class_names 的 key 可能是 int 也可能是 str，统一处理
    raw_class_names = cfg["class_names"]
    class_names = {int(k): v for k, v in raw_class_names.items()}

    prompt = cfg.get("prompt", "请定位图像中的所有目标，并以 JSON 格式输出边界框坐标。")
    extensions = cfg.get("extensions", [".jpg", ".jpeg", ".png", ".bmp"])

    # 处理 train / val / test 三个 split
    splits = [
        ("train", "image_dir",      "label_dir",      "train_output_json"),
        ("val",   "val_image_dir",  "val_label_dir",  "val_output_json"),
        ("test",  "test_image_dir", "test_label_dir", "test_output_json"),
    ]

    for name, img_key, lbl_key, out_key in splits:
        # 缺少任一键则跳过该 split
        if not all(k in cfg for k in (img_key, lbl_key, out_key)):
            print(f"\n[{name.upper()}] 配置缺失，跳过")
            continue

        image_dir = Path(cfg[img_key]).resolve()
        label_dir = Path(cfg[lbl_key]).resolve()
        output_json = Path(cfg[out_key]).resolve()

        process_split(name, image_dir, label_dir, output_json,
                      class_names, prompt, extensions)

    print("\n[已完成 yolo 格式数据集 --> qwen3-vl 微调 JSONL 格式转换]")


if __name__ == "__main__":
    main()