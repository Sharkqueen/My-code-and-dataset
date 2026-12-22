# qwen3-vl-helmet-sft-dpo

基于 Unsloth 对 Qwen3-VL-8B-Instruct 视觉多模态大模型进行 SFT 微调与 DPO 对齐，使其按传播学编码规则批量提取视觉目标的边界框与类别（视觉 grounding）。

本项目以摩托车骑行者头盔数据集（HelmetDataset-YOLO）为例，完成"YOLO 标注 → Qwen3-VL 对话格式转换 → QLoRA SFT → LoRA 合并 → 离线人工评价构建 DPO 三元组 → DPO 对齐 → 菜单式推理"的完整闭环。

## 简介

- 任务：视觉多模态微调（SFT）+ 偏好对齐（DPO），落地为图像/视频目标检测与定位
- 数据：HelmetDataset-YOLO（Train 97 / Val 18 / Test 13 张 + 1 个测试视频），YOLO txt 标注转 Qwen3-VL grounding 格式
- 模型：Qwen/Qwen3-VL-8B-Instruct（ModelScope 下载），Unsloth `FastVisionModel` QLoRA 4bit 加载
- 输出：模型按 `{"bbox_2d": [x1, y1, x2, y2], "label": "..."}` 紧凑 JSON 输出全部目标（bbox_2d 为 0–999 相对坐标，Qwen3-VL grounding 规范），并生成可视化与对话日志

## 环境依赖

- Python >= 3.10，CUDA 显卡（建议 16GB+ 显存）
- unsloth
- torch
- transformers
- trl（SFTTrainer / DPOTrainer）
- datasets
- peft
- accelerate
- pillow
- pyyaml
- qwen-vl-utils（推理可选）

安装依赖：

```bash
pip install -r requirements.txt
```

基座模型下载（ModelScope）：

```bash
modelscope download --model Qwen/Qwen3-VL-8B-Instruct --local_dir D:\ANACONDA\VLMmodels\Qwen3-VL-8B-Instruct
```

## 数据说明

数据已随本仓库打包在 `data/HelmetDataset-YOLO/` 目录下：

```text
data/HelmetDataset-YOLO/
├── HelmetDataset-YOLO-Train/       # 97 张图 + YOLO txt 标注
├── HelmetDataset-YOLO-Val/         # 18 张图 + 标注
├── HelmetDataset-YOLO-Test/        # 13 张测试图
└── HelmetDataset-YOLO-video_Test/  # video1.mp4 视频测试
```

类别表：`0: motor（摩托车）、1: no helmet（未戴头盔）、2: number（车牌号）、3: with helmet（戴头盔）`。

转换后的微调数据（`Dataset/dataset_prepared/`）：

| 文件 | 说明 |
|---|---|
| sft_train/train_output.jsonl | SFT 训练集，97 条 `{image, conversations}` 样本 |
| sft_train/val_output.jsonl | SFT 验证集，18 条 |
| dpo_train/offline_dpo_data.jsonl | DPO 三元组（prompt / chosen / rejected） |

样本格式（`conversations` 中答案为紧凑 JSON，避免缩进带来的额外 token）：

```json
{"image": "<图片绝对路径>", "conversations": [
  {"from": "human", "value": "<image>\n请定位图像中的所有目标，并以 JSON 格式输出边界框坐标。"},
  {"from": "gpt",   "value": "[{\"bbox_2d\": [406, 17, 713, 159], \"label\": \"with helmet\"}, ...]"}
]}
```

注意：JSONL 中 `image` 为绝对路径，迁移环境后请改为 `data/HelmetDataset-YOLO/...`，或用 `Dataset/dataset_convert/dataset_yolo2qwen3vl8b.py` 重新生成。

## 训练目标

**阶段一 SFT（QLoRA）**：标准的下一 token 交叉熵损失，在冻结基座、仅训练 LoRA 增量参数（视觉层 + 语言层 + 注意力 + MLP 全开）的条件下，学习"图像 + 提示词 → grounding JSON"的映射。

**阶段二 DPO（直接偏好优化）**：以 SFT 合并模型为参考策略 π_ref，在人工评价三元组 (x, y_w, y_r) 上优化：

```text
L_DPO(θ) = -log σ( β * [ log πθ(y_w|x)/π_ref(y_w|x) - log πθ(y_r|x)/π_ref(y_r|x) ] )
```

其中：

- `y_w`：chosen（人工确认正确的输出 / GT / 修正版）
- `y_r`：rejected（模型错误输出 / 扰动版）
- `β = 0.1`：偏好强度（`training.beta`）

主要训练超参：

| 阶段 | 关键配置 |
|---|---|
| SFT（`sft_train.yaml`） | QLoRA 4bit，r=16 / α=16，batch 1 × 梯度累积 8，lr 2e-4，cosine，adamw_8bit，bf16 |
| LoRA 合并（`base_sft_merge.yaml`） | 16-bit 基座加载 + `save_pretrained_merged`，输出 `merged_16bit` 完整模型 |
| DPO（`dpo_train.yaml`） | r=32 / α=64，dropout 0.05，batch 1 × 累积 8，lr 5e-6，β=0.1，3 epochs，max_length 4096 |

## 使用方法

### 1. YOLO → Qwen3-VL 数据转换

修改 `Dataset/dataset_yaml/yolo_dataset.yaml` 中的图像/标注/输出路径后：

```bash
python Dataset/dataset_convert/dataset_yolo2qwen3vl8b.py
```

脚本将 YOLO 归一化坐标还原为像素，再映射到 0–999 相对坐标，输出可直接被 `datasets.load_dataset("json")` 读取的 JSONL。

### 2. SFT 微调

修改 `Train/Sft_train/sft_train_yaml/sft_train.yaml` 中的模型名与数据路径后：

```bash
python Train/Sft_train/train/sft_train.py
```

产出 LoRA 适配器至 `output_lora_adapter/`。

### 3. LoRA 合并进基座

```bash
python Merge/base_sft_merge/base_sft_merge.py
```

输出合并后的 16-bit 完整模型目录（如 `Qwen3-VL-8B-Instruct-sft-lora`），可直接用于推理框架加载。

### 4. DPO 对齐训练

修改 `Train/Alignment_train/Alignment_train_yaml/dpo_train.yaml` 中 `model.name`（指向合并模型）与 `dataset.inference_manifest`（指向三元组 JSONL）后：

```bash
python Train/Alignment_train/dpo_train/dpo_train.py
```

脚本先批量推理 → 按"预测 vs GT"自动构建 chosen/rejected 三元组（可复用已有三元组，`reuse_triplets: true`），再训练并保存 `lora_dpo_adapter`。

### 5. 推理（菜单驱动）

```bash
python Inference/inference.py
```

由 `Inference/inference.yaml` 全量配置，支持：

- 四种功能：常规推理 / 推理 + 审查生成数据（满意 y → chosen，不满意 n → 手输期望回复作为 chosen）/ 查看已有结果 / 交互对话
- 输入类型：文本 JSON、图片（文件/目录）、视频（文件/目录，抽帧 2fps，最多 128 帧）
- 任意输入处 `/switch` 唤出功能切换菜单，对话中 `/batch <目录> [提示词]` 临时批量，`/exit` 退出
- 推理 + 审查模式产出 `dpo_generate_data.json`，回流到 DPO 训练形成数据闭环

### 6.（可选）离线人工评价构建 DPO 数据

交互式单图评价流程见 `user_manual.md`：输入图片路径 → 模型输出 JSON → 人工选择 `/ok`（chosen=模型输出, rejected=扰动）、`/bad`（chosen=GT）、`/edit`、`/pair`、`/skip`、`/auto`，导出 `offline_dpo_data.jsonl`。

### 7.（可选）LLaMA-Factory 备选管线

`llama_factory_env.md` 与 `llama_factory_train_process.md` 记录了用 LLaMA-Factory WebUI 跑同一闭环（SFT 开 `use_unsloth` 加速、DPO 用原生 TRL 后端）的环境与四环节流程。

## 示例代码

```python
from unsloth import FastVisionModel
from PIL import Image

model, tokenizer = FastVisionModel.from_pretrained(
    model_name="Train/Sft_train/output_lora_adapter",  # 或合并后的完整模型目录
    max_seq_length=2048,
    load_in_4bit=True,
)
FastVisionModel.for_inference(model)

image = Image.open("data/HelmetDataset-YOLO/HelmetDataset-YOLO-Test/001.jpg").convert("RGB")
messages = [{"role": "user", "content": [
    {"type": "image", "image": image},
    {"type": "text",  "text": "请定位图像中的所有目标，并以 JSON 格式输出边界框坐标。"},
]}]
inputs = tokenizer.apply_chat_template(messages, tokenize=True,
                                       add_generation_prompt=True, return_tensors="pt").to(model.device)
output = model.generate(input_ids=inputs, max_new_tokens=256, do_sample=False)
print(tokenizer.decode(output[0][inputs.shape[1]:], skip_special_tokens=True))
# {"objects": [{"bbox_2d": [120, 340, 480, 760], "label": "with helmet"}, ...]}
```

## 项目结构

```text
qwen3-vl-helmet-sft-dpo/
├── data/
│   └── HelmetDataset-YOLO/          # 头盔检测数据集（train/val/test/video）
├── Dataset/
│   ├── dataset_convert/
│   │   └── dataset_yolo2qwen3vl8b.py   # YOLO → Qwen3-VL JSONL 转换
│   ├── dataset_yaml/
│   │   └── yolo_dataset.yaml           # 转换配置（路径/类别/提示词）
│   ├── dataset_prepared/
│   │   ├── sft_train/                  # train_output.jsonl (97) / val_output.jsonl (18)
│   │   └── dpo_train/                  # offline_dpo_data.jsonl
│   └── dataset_inference_generate/     # 推理产出：conversation/dpo 数据
├── Train/
│   ├── Sft_train/
│   │   ├── train/sft_train.py          # Unsloth QLoRA SFT 脚本
│   │   └── sft_train_yaml/sft_train.yaml
│   └── Alignment_train/
│       ├── dpo_train/dpo_train.py      # 批量推理 → 三元组 → DPO 训练
│       └── Alignment_train_yaml/dpo_train.yaml
├── Merge/
│   └── base_sft_merge/                 # LoRA 合并 16-bit 完整模型
├── Inference/
│   ├── inference.py                    # 菜单驱动推理（文本/图片/视频）
│   └── inference.yaml
├── user_manual.md                      # 人工评价交互说明
├── llama_factory_env.md                # LLaMA-Factory 环境备忘
├── llama_factory_train_process.md      # 闭环四环节说明
├── batch批处理.png / batch批处理1.png   # 批量推理效果示例
├── requirements.txt
├── .gitignore
└── README.md
```

## 主要结果

- SFT 后模型能够严格按 Qwen3-VL grounding 规范输出 `bbox_2d`（0–999 相对坐标）+ 类别的紧凑 JSON，批量推理效果见根目录 `batch批处理.png`、`batch批处理1.png`
- DPO 阶段以人工评价三元组（5 条离线样本起步，可经推理审查模式持续扩充）抑制错误检测格式与幻觉框
- 完整产出（不随仓库分发，训练生成）：`Sft_train/output_lora_adapter/`、合并模型 `Qwen3-VL-8B-Instruct-sft-lora/`、`dpo_output/lora_dpo_adapter/`

## 复现全部结果

依次运行：

```bash
python Dataset/dataset_convert/dataset_yolo2qwen3vl8b.py
python Train/Sft_train/train/sft_train.py
python Merge/base_sft_merge/base_sft_merge.py
python Train/Alignment_train/dpo_train/dpo_train.py
python Inference/inference.py
```

注意：各 YAML 中的绝对路径需按注释改为本机路径（数据集统一指向 `data/HelmetDataset-YOLO/`）。

## 测试

快速校验数据格式可加载：

```bash
python -c "from datasets import load_dataset; ds = load_dataset('json', data_files='Dataset/dataset_prepared/sft_train/train_output.jsonl', split='train'); print(len(ds), ds[0]['image'])"
```

## 许可证

- 本项目自研代码：MIT License
- 基座模型：遵循 Qwen 系列模型许可证（Qwen License），输出需遵守其使用条款
- Unsloth / TRL / Transformers：遵循各自开源许可证（Apache-2.0 / GPL 兼容条款见原仓库）

## 引用

如果使用本项目，请引用：

```text
Xiao, Kui. (2026). qwen3-vl-helmet-sft-dpo: SFT and DPO Alignment of Qwen3-VL-8B for Visual Grounding.
GitHub. https://github.com/your-name/qwen3-vl-helmet-sft-dpo
```

基座模型引用 Qwen3-VL（https://github.com/QwenLM/Qwen3-VL），训练框架引用 Unsloth（https://github.com/unslothai/unsloth）。

## 联系方式

- 作者：肖奎
- 邮箱：your-email@example.com
- Issue：https://github.com/your-name/qwen3-vl-helmet-sft-dpo/issues
