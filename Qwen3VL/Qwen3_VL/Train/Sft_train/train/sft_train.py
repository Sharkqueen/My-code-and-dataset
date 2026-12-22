#!/usr/bin/env python3
"""
基于 Unsloth 的多模态模型微调脚本。
训练参数通过 YAML 文件加载。
"""

import os
import sys
import yaml
from dataclasses import dataclass, field
from typing import Optional

import torch
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from unsloth import FastVisionModel, standardize_data_formats
from unsloth.trainer import UnslothVisionDataCollator


def load_config(config_path: str) -> dict:
    """从 YAML 文件加载训练配置。"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def main(config_path: str = "train_config.yaml"):
    cfg = load_config(config_path)

    model_cfg = cfg["model"]
    data_cfg = cfg["dataset"]
    train_cfg = cfg["training"]
    lora_cfg = cfg["lora"]

    # ------------------------------------------------------------
    # 1. 加载多模态模型（Unsloth FastVisionModel）
    # ------------------------------------------------------------
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=model_cfg["name"],
        max_seq_length=model_cfg["max_seq_length"],
        load_in_4bit=model_cfg.get("load_in_4bit", True),
        use_gradient_checkpointing=model_cfg.get("gradient_checkpointing", "unsloth"),
    )

    # ------------------------------------------------------------
    # 2. 应用 LoRA / QLoRA（PEFT）
    # ------------------------------------------------------------
    model = FastVisionModel.get_peft_model(
        model,
        # 多模态微调粒度控制
        finetune_vision_layers=lora_cfg.get("finetune_vision_layers", True),
        finetune_language_layers=lora_cfg.get("finetune_language_layers", True),
        finetune_attention_modules=lora_cfg.get("finetune_attention_modules", True),
        finetune_mlp_modules=lora_cfg.get("finetune_mlp_modules", True),
        # LoRA 超参数
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg.get("dropout", 0.0),
        bias=lora_cfg.get("bias", "none"),
        random_state=lora_cfg.get("seed", 3407),
        use_rslora=lora_cfg.get("use_rslora", False),
        loftq_config=lora_cfg.get("loftq_config", None),
    )

    # 切换至训练模式
    FastVisionModel.for_training(model)

    # ------------------------------------------------------------
    # 3. 加载多模态数据集
    # ------------------------------------------------------------
    dataset = load_dataset(
        data_cfg["format"],  # 例如 "json"
        data_files=data_cfg["train_file"],
        split=data_cfg.get("split", "train"),
    )


    # 可选：验证集
    eval_dataset = None
    if data_cfg.get("eval_file"):
        eval_dataset = load_dataset(
            data_cfg["format"],
            data_files=data_cfg["eval_file"],
            split="train",
        )
    # 在 load_dataset 之后加上这行
    dataset = standardize_data_formats(dataset)
    if eval_dataset is not None:
        eval_dataset = standardize_data_formats(eval_dataset)

    # ------------------------------------------------------------
    # 4. 训练参数（从 YAML 读取）
    # ------------------------------------------------------------
    training_args = SFTConfig(
        output_dir=train_cfg["output_dir"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=float(train_cfg["learning_rate"]),
        num_train_epochs=train_cfg["num_train_epochs"],
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.03),
        weight_decay=train_cfg.get("weight_decay", 0.01),
        optim=train_cfg.get("optim", "adamw_8bit"),
        bf16=train_cfg.get("bf16", True),
        fp16=train_cfg.get("fp16", False),
        logging_steps=train_cfg.get("logging_steps", 10),
        save_steps=train_cfg.get("save_steps", 100),
        save_total_limit=train_cfg.get("save_total_limit", 2),
        seed=train_cfg.get("seed", 3407),
        report_to=train_cfg.get("report_to", []),
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
    )

    # ------------------------------------------------------------
    # 5. 构建 SFTTrainer（使用多模态专用 DataCollator）
    # ------------------------------------------------------------
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        args=training_args,
    )

    # ------------------------------------------------------------
    # 6. 开始训练
    # ------------------------------------------------------------
    print("开始微调训练...")
    trainer.train()

    # ------------------------------------------------------------
    # 7. 保存 LoRA 适配器
    # ------------------------------------------------------------
    save_dir = train_cfg.get("save_adapter_dir", os.path.join(train_cfg["output_dir"], "lora_adapter"))
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"LoRA 适配器已保存至: {save_dir}")


if __name__ == "__main__":
    # 在脚本中直接指定 YAML 配置文件路径
    # 推荐使用绝对路径，避免受运行目录影响
    CONFIG_PATH = r'/Train/Sft_train\train_yaml\sft_train.yaml'
    main(CONFIG_PATH)