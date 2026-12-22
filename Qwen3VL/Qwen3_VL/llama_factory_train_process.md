闭环的四个环节
环节 1：LLaMA-Factory 跑 SFT/DPO，产出权重

用 LLaMA-Factory 的 train 或 WebUI 训练，输出 LoRA 适配器或合并后的完整模型目录。SFT 阶段建议开 use_unsloth: True 吃加速；DPO 阶段用原生 TRL 后端。

环节 2：推理脚本加载权重，生产数据

你的轻量推理脚本加载环节 1 产出的模型目录，做两件事：

看结果（可视化）

攒数据（对话日志 + DPO 三字段）

这里产出的数据有两类：

conversation_log.jsonl：全量对话记录

offline_dpo_data.jsonl：人工标注后的 prompt/chosen/rejected

环节 3：数据格式转换

LLaMA-Factory 的 DPO 训练要求 sharegpt 或 alpaca 格式的偏好数据集。你的 offline_dpo_data.jsonl 是自定义的三字段格式，需要一个小转换脚本转成 LLaMA-Factory 能读的 dataset_info.json + 数据文件。这一步是闭环里唯一需要额外写的胶水代码。

环节 4：回到环节 1，用新数据再训练

把转换后的数据放进 LLaMA-Factory 的数据目录，在 dataset_info.json 里注册，然后跑下一轮 SFT 或 DPO。产出新权重，回到环节 2。