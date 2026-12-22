启动webui
conda activate llama_factory
cd /d "D:\ANACONDA\LlamaFactory-main"
set USE_MODELSCOPE_HUB=1
llamafactory-cli webui
ctrl c中断操作

下载模型
conda activate llama_factory
modelscope download --model Qwen/Qwen3-VL-8B-Instruct --local_dir D:\ANACONDA\VLMmodels\Qwen3-VL-8B-Instruct


核心公式
总更新步数 ≈ 训练轮数 × 数据量 ÷ (批处理大小 × 梯度累积)
其中 有效批大小 = 批处理大小 × 梯度累积。这个公式就是它们之间全部关系的浓缩。


你准备了 97 条样本，这是所有计算的起点。数据量越小，同样的轮数和有效批大小下，总步数越少，模型能学到的更新次数越有限。

批处理大小 × 梯度累积 = 有效批大小
这两个参数合起来决定“模型一次更新前看多少条数据”。批处理大小受显存限制（你 16GB 只能设 1），梯度累积用来补足有效批大小。有效批大小越大，每次更新的梯度越稳，但总步数越少。

训练轮数决定数据集被重复几遍
轮数乘数据量，就是总共处理的样本次数。轮数越多，模型见同样数据的次数越多，小数据量下极易过拟合。

总步数由三者共同决定
代入你的数字：
97 条数据，batch=1、累积=16 → 有效批大小 16
每轮步数 = 97 ÷ 16 ≈ 6 步
训练 3 轮 → 总步数约 18 步
如果训练 100 轮 → 总步数约 600 步，但每步都在反复看同样的 97 条数据

截断长度
一条样本最多保留多少 token。Qwen3-VL 支持超长上下文，但你的数据如果没那么长，设太大只会浪费显存。看一眼数据实际长度，设一个略大于最大值的数（比如 2048 或 4096）。