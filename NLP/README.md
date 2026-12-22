# NLP: media-use-behavior-mlm

基于混合线性模型（MLM / 多水平模型）分析媒介使用对个体行为的影响，并附图神经网络（GAT）谣言检测管线。

本项目使用美国时间使用调查（ATUS, 2003–2025）约 156,647 条活动日记，以自监督 Transformer 编码活动序列、构造"行为半径"与"生活节奏"两个测量指标，再用带年份随机截距的线性混合效应模型检验五类媒介使用的"松茧"效应；另含基于 Twitter15 传播树的深层 GAT 谣言四分类管线。

## 简介

- 数据：ATUS 2003–2025（156,647 条日记，嵌套于 23 个年份组）；Twitter15 谣言传播数据集
- 方法：Transformer 自监督 MLM 编码 + 线性混合效应模型 / 多水平模型；图注意力网络（GAT）
- 模型：`outcome ~ media_use + demographics + (1 | year)` + 媒介 × 宏观变量跨层交互
- 输出：固定效应估计、随机效应方差、分年趋势图、每折评估指标、预测 CSV

## 环境依赖

- Python >= 3.10
- pandas
- numpy
- statsmodels
- matplotlib
- torch
- torch_geometric (PyG)
- scikit-learn
- pyyaml
- pdfplumber

安装依赖：

```bash
pip install -r requirements.txt
```

## 数据说明

数据已随本仓库打包在 `data/` 目录下。

ATUS 主要字段（最终分析表 `atus_2003_2025_data_final_attention_v0.csv`，共 16 列）：

| 字段 | 含义 |
|---|---|
| Year | 年份（由 TUCASEID 前 4 位推导） |
| TUCASEID | 个体 ID |
| t020904 / t150101 | 家务邮件 / 志愿电脑使用时长（分钟） |
| t120303 / t120305 / t120308 | 休闲电视 / 休闲广播 / 休闲电脑使用时长（分钟） |
| PESEX / PRTAGE / PEEDUCA | 性别（女性=1）/ 年龄 / 教育 |
| HUFAMINC / PEMLR / UsualHours | 家庭收入档 / 在职（0/1）/ 每周通常工时 |
| distance_to_work | 行为半径（与"工作中心"的余弦距离） |
| actseq | 生活节奏（相邻活动余弦距离之和 ÷ 全天活动时长） |

Twitter15 / Twitter16 主要字段（`data/twitter15/`、`data/twitter16/`，两者结构完全一致）：

| 文件 | 含义 |
|---|---|
| Twitter15_label_All.txt / Twitter16_label_All.txt | 图级标签：non-rumor / false / true / unverified |
| data.TD_RvNN.vol_5000.txt | 传播树（父→子回复关系）+ 5000 维词频向量 |
| npz/*.npz | 每个事件的图数据：x（节点特征）、edge_index（边索引）、y（标签） |

> Twitter16 共 818 个事件图（标签分布约均衡：non-rumor/false/true/unverified 各 ~205），与 Twitter15 的 npz 同格式同构，可直接用 Twitter15 训练的模型做跨数据集推理。

数据目录：

```text
data/
├── atus/
│   ├── atusact_2003_2025_merged.csv          # 活动序列训练集（MLM 编码器输入）
│   ├── atus_2003_2025_data_final_attention_v0.csv  # 最终分析表
│   ├── macro/                                # 失业率、CPI（年份层变量）
│   ├── stats/                                # 分年统计与 MLM 结果
│   ├── figures/                              # 分年趋势图
│   └── lexicon/                              # 各年 lexicon t 码词典
├── twitter15/
│   ├── npz/                                  # 1490 个事件图
│   ├── Twitter15_label_All.txt
│   └── data.TD_RvNN.vol_5000.txt
└── twitter16/
    ├── npz/                                  # 818 个事件图（与 twitter15 同构）
    ├── Twitter16_label_All.txt
    └── data.TD_RvNN.vol_5000.txt
```

## 模型公式

行为半径模型（生活节奏、工时模型同理，仅换结局变量）：

```text
distance_to_work_ij = β0 + β1 * EmailHousework_ij + β2 * CompVolunteer_ij
                      + β3 * TVLeisure_ij + β4 * RadioLeisure_ij + β5 * CompLeisure_ij
                      + γ * Controls_ij + γ01 * UnemploymentRate_j + γ02 * CPI_j
                      + u_0j + e_ij
```

其中：

- `distance_to_work_ij`：第 j 年第 i 名受访者的行为半径
- `β1–β5`：媒介使用固定效应（个人层总均值中心化）
- `γ01`、`γ02`：失业率、CPI 主效应（z 标准化）
- `u_0j`：年份层面的随机截距（日记嵌套于年份）
- `e_ij`：个体层面残差
- 交互项：`media_ij × UnemploymentRate_j`、`media_ij × CPI_j`（跨层交互，检验 H3）

编码器部分：活动嵌入 + 144 个可学习时刻槽嵌入（10 分钟/槽）→ Transformer → 上下文向量 h_i，MLM 目标随机遮盖约 2% 活动编码做自监督训练。

## 使用方法

### 1. （可选）从原始数据重新生成 ATUS 分析表

```bash
python Dataset/Dataset_generate_atus/dat_to_csv.py
python Dataset/Dataset_generate_atus/lexiconPDF_to_csv.py
python Dataset/Dataset_generate_atus/atusact_extract_csv.py
python Dataset/Dataset_generate_atus/atuscps_extract_csv.py
python Dataset/Dataset_generate_atus/atussum_extract_csv.py
python Dataset/Dataset_generate_atus/merge.py
```

### 2. 训练活动序列编码器（自监督 MLM）

```bash
python Train/Atus/train_and_input_attention.py
```

### 3. 拟合 MLM 模型

```bash
python Inference/Cal_atus/mlm_regression_model.py
```

### 4. 生成分年趋势图

```bash
python Inference/Cal_atus/cal_mean.py
```

### 5. 准备并训练 GAT 谣言检测

```bash
python Dataset/Dataset_prepared_gat/gat_prepared.py   # .npz → PyG 数据集（可跳过，npz 已打包）
python Train/GAT/gat_train.py                         # 分层五折交叉验证 + 全量综合模型
python Inference/GAT/gat_inference.py                 # 单图 / 文件夹批量 / 整数据集推理
```

### 6. 用 Twitter15 训练结果预测 Twitter16（跨数据集推理）

Twitter16 的 npz 与 Twitter15 完全同构（5000 维词频特征 + 有向传播树 + 图级标签），无需重新训练即可直接推理：

1. 修改 `Inference/GAT/gat_inference.yaml`：`model` 指向 Twitter15 训练产出的权重（如 `gat_final_best.pt` 或某折 `gat_foldK_best.pt`），推理模式选"文件夹"，输入目录指向 `data/twitter16/npz`；
2. 运行 `python Inference/GAT/gat_inference.py`，输出每个文件的预测类别、top1 概率与四类概率；
3. 结果保存为 CSV（文件名 / 真实标签 / 预测标签 / 概率），可用于跨数据集泛化评估（与 `Twitter16_label_All.txt` 对照计算准确率）。

## 示例代码

```python
import pandas as pd
import statsmodels.formula.api as smf

df = pd.read_csv("data/atus/atus_2003_2025_data_final_attention_v0.csv")

# 个人层变量总均值中心化，年份层变量 z 标准化
for c in ["t020904", "t150101", "t120303", "t120305", "t120308",
          "PRTAGE", "PEEDUCA", "HUFAMINC"]:
    df[c + "_c"] = df[c] - df[c].mean()
df["UnemploymentRate_z"] = (df["UnemploymentRate"] - df["UnemploymentRate"].mean()) / df["UnemploymentRate"].std()
df["CPI_z"] = (df["CPI"] - df["CPI"].mean()) / df["CPI"].std()

model = smf.mixedlm(
    formula="distance_to_work ~ t020904_c + t150101_c + t120303_c + t120305_c + t120308_c "
            "+ PRTAGE_c + PEEDUCA_c + HUFAMINC_c + PESEX + PEMLR "
            "+ UnemploymentRate_z + CPI_z",
    data=df,
    groups=df["Year"]
)

result = model.fit()
print(result.summary())
```

## 项目结构

```text
NLP/
├── data/
│   ├── atus/
│   │   ├── atusact_2003_2025_merged.csv
│   │   ├── atus_2003_2025_data_final_attention_v0.csv
│   │   ├── macro/
│   │   │   ├── CPI of US2003-2025.csv
│   │   │   └── Unemployed rate of US2003-2025.csv
│   │   ├── stats/
│   │   │   ├── yearly_stats_2003_2025_attention_v0.csv
│   │   │   └── mlm_results_2003_2025.csv
│   │   ├── figures/
│   │   │   ├── yearly_trend_distance_to_work_attention_v0.png
│   │   │   ├── yearly_trend_actseq_attention_v0.png
│   │   │   └── yearly_trend_UsualHours_attention_v0.png
│   │   └── lexicon/atus_lexicon_2003..2025.csv
│   ├── twitter15/
│   │   ├── npz/*.npz
│   │   ├── Twitter15_label_All.txt
│   │   └── data.TD_RvNN.vol_5000.txt
│   └── twitter16/
│       ├── npz/*.npz                # 818 个同构事件图
│       ├── Twitter16_label_All.txt
│       └── data.TD_RvNN.vol_5000.txt
├── Dataset/
│   ├── Dataset_generate_atus/   # ATUS 清洗、t 码词典、逐年融合
│   └── Dataset_prepared_gat/    # Twitter15 → .npz → PyG 数据集
├── Train/
│   ├── Atus/                    # 活动序列 Transformer + MLM（等权 / 注意力加权两版）
│   └── GAT/                     # 深层 GAT 训练脚本 + YAML 配置
├── Inference/
│   ├── Cal_atus/                # 分年趋势统计 + 线性混合效应模型
│   └── GAT/                     # 三种模式推理 + YAML 配置
├── requirements.txt
├── .gitignore
└── README.md
```

## 主要结果

MLM 结果（N=156,647，行为半径模型）：

- 休闲电视（b = 0.000425, p < 0.001）、志愿电脑（b = 0.000646, p < 0.001）、休闲电脑（b = 0.000204, p < 0.001）、家务邮件（b = 0.000264, p < 0.001）均显著扩大行为半径——媒介使用总体呈"松茧"效应
- 休闲听广播不显著（p = 0.137）
- 教育、收入、女性显著扩大半径；年龄显著缩小半径
- 年份层 CPI 显著为负（b = −0.009255, p = 0.008）：高通胀年份全社会"茧房"收紧
- 跨层交互：志愿电脑 × CPI、休闲电视 × CPI 显著为正——高通胀年份媒介的松茧效应增强

生活节奏模型：家务邮件、志愿电脑、休闲广播、休闲电脑显著加快节奏，休闲电视显著减速（b = −2.31e-6, p < 0.001）；经济压力大的年份，电视与电脑休闲的减速效应被削弱。

GAT 谣言检测：分层五折交叉验证，逐折按 test acc 最佳 epoch 保存 `gat_foldK_best.pt`，输出每类 precision / recall / F1 与混淆矩阵；全量重训的 `gat_final_best.pt` 用于部署。

结果文件：

```text
data/atus/stats/mlm_results_2003_2025.csv
data/atus/figures/yearly_trend_distance_to_work_attention_v0.png
```

## 复现全部结果

依次运行：

```bash
python Train/Atus/train_and_input_attention.py
python Inference/Cal_atus/mlm_regression_model.py
python Inference/Cal_atus/cal_mean.py
python Train/GAT/gat_train.py
python Inference/GAT/gat_inference.py
```

注意：各脚本顶部的路径常量按注释改为本机 `data/` 目录下的相对/绝对路径。

## 测试

加载最终分析表做基本校验：

```bash
python -c "import pandas as pd; df = pd.read_csv('data/atus/atus_2003_2025_data_final_attention_v0.csv'); print(len(df), df.columns.tolist())"
```

## 许可证

MIT License（数据集请遵循 ATUS / Twitter15 官方数据源的使用条款）

## 引用

如果使用本项目，请引用：

```text
Xiao, Kui. (2026). NLP: Media Use and Behavior Measurement with Mixed Linear Models.
GitHub. https://github.com/your-name/NLP
```

## 联系方式

- 作者：肖奎
- 邮箱：your-email@example.com
- Issue：https://github.com/your-name/NLP/issues
