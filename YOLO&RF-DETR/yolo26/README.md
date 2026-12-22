# yolo26-helmet-detection

基于 Ultralytics YOLO26 的摩托车骑行者头盔佩戴检测项目。

本项目在 YOLO26n 架构上训练目标检测模型，对静态图像与视频流中的摩托车、头盔佩戴情况（佩戴/未佩戴）、车牌号码进行自动识别与定位，并输出检测结果表格与可视化；另附 RF-DETRNano（融合 Transformer 与 CNN 的 DETR 变体）在同一数据集上的对照训练与推理脚本。

## 简介

- 任务：目标检测（detect）
- 数据：摩托车骑行者头盔数据集（HelmetDataset-YOLO，Train 97 / Val 18 / Test 13 张 + 1 个测试视频）
- 模型：YOLO26n（Ultralytics 框架，cfg/models/26/yolo26.yaml）；RF-DETRNano（rfdetr 包）
- 类别：4 类 —— `motor`（摩托车）、`no helmet`（未佩戴头盔）、`number`（车牌号码）、`with helmet`（佩戴头盔）
- 输出：训练曲线与混淆矩阵、最优权重、图像/视频推理结果、检测框 CSV 表

## 环境依赖

- Python >= 3.10
- CUDA 显卡（训练使用 `cuda:0`，也可 CPU）
- torch
- torchvision
- opencv-python
- numpy
- pandas
- matplotlib
- pillow
- pyyaml
- tqdm
- rfdetr（RF-DETR 管线）
- supervision（RF-DETR 管线可视化）

安装依赖：

```bash
pip install -r requirements.txt
```

Ultralytics 框架已随本仓库内置（`ultralytics-main/ultralytics-main/`），无需额外安装；训练/推理脚本需将其加入 `sys.path` 或把脚本中的路径改为相对路径。

## 数据说明

数据已随本仓库打包在 `data/HelmetDataset-YOLO/` 目录下：

```text
data/HelmetDataset-YOLO/
├── HelmetDataset-YOLO-Train/
│   ├── images/   # 97 张训练图片
│   └── labels/   # YOLO txt 标注（class x_center y_center w h，归一化）
├── HelmetDataset-YOLO-Val/
│   ├── images/   # 18 张验证图片
│   └── labels/
├── HelmetDataset-YOLO-Test/      # 13 张测试图片
└── HelmetDataset-YOLO-video_Test/ # video1.mp4 视频流测试
```

数据集配置文件为 `ultralytics-main/ultralytics-main/ultralytics/cfg/datasets/A_train_base_on_coco.yaml`，主要字段：

| 配置 | 含义 |
|---|---|
| path | 数据集根目录（使用时改为本机 `data/HelmetDataset-YOLO`） |
| train / val / test | 训练 / 验证 / 测试集路径 |
| names | 类别表：0=motor, 1=no helmet, 2=number, 3=with helmet |

## 模型架构

检测模型采用 YOLO26n（单阶段端到端检测器），损失由三部分构成：

```text
L = 7.5 * L_box + 0.5 * L_cls + 1.5 * L_dfl
```

其中：

- `L_box`：边界框回归损失（CIoU）
- `L_cls`：分类损失（BCE）
- `L_dfl`：分布焦点损失（Distribution Focal Loss）

主干网络与检测头结构定义在 `ultralytics-main/ultralytics-main/ultralytics/cfg/models/26/yolo26.yaml`；训练从 COCO 预训练权重 `weights/yolo26n.pt` 起步（`pretrained: true`）。

主要训练超参（`train.py` / `run_results/train-9/args.yaml`）：

| 超参 | 取值 |
|---|---|
| epochs / batch / imgsz | 150 / 32 / 640 |
| optimizer | auto（AdamW），lr0=0.01，warmup 3 epochs |
| scale / mosaic / copy_paste | 0.5 / 1.0 / 0.1 |
| mixup / fliplr | 0.0 / 0.5 |
| patience | 100（早停） |

## 使用方法

### 1. 训练

修改 `yolo26/train.py` 中 `model`、`data`、`project` 路径后运行：

```bash
python yolo26/train.py
```

核心参数：`epochs=150, batch=32, imgsz=640, scale=0.5, mosaic=1, copy_paste=0.1`。

训练结果自动保存到 `run_results/train-9/`（曲线图、混淆矩阵、`results.csv`、`weights/best.pt` 与 `last.pt`）。

### 2. 推理（图片 / 视频流）

修改 `yolo26/predict.py` 中权重路径 `best.pt` 与测试数据路径 `source` 后运行：

```bash
python yolo26/predict.py
```

脚本会：

1. 加载 `run_results/train-9/weights/best.pt` 对图片或视频逐帧推理；
2. 可视化结果保存到 `Evaluate/predict*/`；
3. 将全部检测框（`image_name, x1, y1, x2, y2, confidence, class_id`）汇总保存为 `Evaluate/detections_pandas.csv`（utf-8-sig，可直接用 Excel 打开）。

### 3. RF-DETR 对照实验（可选）

`rf_detr/datasets/rf_train.py` 使用 rfdetr 包在同一头盔数据集（COCO 格式，`data.yaml`）上训练 RF-DETRNano：

```bash
python rf_detr/datasets/rf_train.py    # epochs=20, batch_size=8
```

`rf_detr/datasets/rf-predict.py` 支持图片目录 / 视频两种推理模式，按置信度阈值（默认 0.5）与类别筛选检测结果，并保存可视化与检测框表格。权重路径改为 `rf_detr/output/` 下训练输出的 `.pth` 文件即可（`.pth/.ckpt` 大文件不随仓库分发，重新训练生成）。

## 示例代码

```python
from ultralytics import YOLO

model = YOLO("run_results/train-9/weights/best.pt")

# 图片推理
results = model("data/HelmetDataset-YOLO/HelmetDataset-YOLO-Test", save=True)

# 解析检测框
for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = box.conf.item()
        cls_id = int(box.cls.item())
        print(r.path, cls_id, conf, (x1, y1, x2, y2))
```

## 项目结构

```text
yolo26-helmet-detection/
├── data/
│   └── HelmetDataset-YOLO/          # 头盔检测数据集（train/val/test/video）
├── yolo26/
│   ├── train.py                     # 训练脚本
│   ├── predict.py                   # 推理 + 检测结果导出 CSV
│   ├── weights/
│   │   └── yolo26n.pt               # COCO 预训练权重
│   ├── run_results/
│   │   └── train-9/                 # 训练输出：曲线、混淆矩阵、best.pt
│   └── Evaluate/
│       ├── detections_pandas.csv    # 全部检测框记录
│       └── predict-4/               # 测试集可视化结果
├── rf_detr/
│   ├── datasets/                    # RF-DETR 训练/推理脚本 + COCO 格式数据配置
│   │   ├── rf_train.py
│   │   ├── rf-predict.py
│   │   └── data.yaml
│   └── output/                      # 训练指标 metrics.csv、training_config.json
├── ultralytics-main/ultralytics-main/  # 内置 Ultralytics 框架（含 YOLO26 配置）
├── requirements.txt
├── .gitignore
└── README.md
```

## 主要结果

train-9 训练（150 epochs，验证集）：

- Precision = 0.871
- Recall = 0.645
- mAP@0.5 = 0.746
- mAP@0.5:0.95 = 0.442

曲线与诊断图：

```text
yolo26/run_results/train-9/results.png
yolo26/run_results/train-9/confusion_matrix.png
yolo26/run_results/train-9/BoxPR_curve.png
```

检测结果示例（Test 集可视化与逐框记录）：

```text
yolo26/Evaluate/predict-4/*.jpg
yolo26/Evaluate/detections_pandas.csv
```

## 复现全部结果

依次运行：

```bash
python yolo26/train.py      # 训练（约 150 epochs）
python yolo26/predict.py    # 推理并导出检测 CSV 与可视化
```

注意：两个脚本顶部的绝对路径常量需按注释改为本机路径。

## 测试

快速校验数据集与框架可加载：

```bash
python -c "from ultralytics import YOLO; m = YOLO('yolo26/weights/yolo26n.pt'); print(type(m.model).__name__)"
```

## 许可证

- 本项目自研代码（`train.py`、`predict.py`、`rf_train.py`、`rf-predict.py`）：MIT License
- 内置框架 `ultralytics-main/`：遵循 Ultralytics 原仓库 **AGPL-3.0** 许可证，使用时请一并遵守
- RF-DETR：使用 Roboflow 开源的 rfdetr 包（Apache-2.0），本仓库仅附训练/推理脚本，不分发框架源码

## 引用

```
```

框架引用 Ultralytics YOLO（https://github.com/ultralytics/ultralytics）。

## 联系方式

- 作者：Xiao Kui
- 邮箱：yzxrk1@gmail.com
- Issue：https://github.com/your-name/yolo26-helmet-detection/issues
