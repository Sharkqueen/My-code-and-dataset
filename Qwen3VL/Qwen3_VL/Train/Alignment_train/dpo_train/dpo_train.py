#!/usr/bin/env python3
"""
基于 Unsloth 的多模态模型 DPO 对齐训练脚本。
流程：批量推理 → 自动构建对话式三元对 → DPO 训练。
训练参数通过 YAML 文件加载。
"""

import os
import json
import re
import yaml
from typing import Any, Dict, List

import torch
from datasets import load_dataset
from PIL import Image
from transformers import AutoProcessor
from trl import DPOTrainer, DPOConfig
from unsloth import FastVisionModel, standardize_data_formats

# os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ==================== 推理 ====================

def run_inference(model, tokenizer, image_path, prompt, system_prompt="", max_new_tokens=256):
    FastVisionModel.for_inference(model)
    image = Image.open(image_path).convert("RGB")
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ],
    })
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs, max_new_tokens=max_new_tokens,
            do_sample=False, use_cache=True,
        )
    return tokenizer.decode(
        output_ids[0][inputs.shape[1]:], skip_special_tokens=True
    ).strip()


# ==================== 三元对构建 ====================

def build_dpo_triplets(model, tokenizer, data_items, system_prompt="", max_new_tokens=256):
    triplets = []
    for idx, item in enumerate(data_items):
        image_path = item["image_path"]
        question = item["question"]
        correct_answer = item["correct_answer"]
        print(f"[{idx + 1}/{len(data_items)}] 推理中：{image_path}")

        prediction = run_inference(
            model, tokenizer, image_path, question,
            system_prompt=system_prompt, max_new_tokens=max_new_tokens,
        )
        pred_norm = re.sub(r"\s+", "", prediction.lower())
        gold_norm = re.sub(r"\s+", "", correct_answer.lower())
        is_match = pred_norm == gold_norm or gold_norm in pred_norm

        user_content = [
            {"type": "image", "image": image_path},
            {"type": "text", "text": question},
        ]
        prompt_messages = []
        if system_prompt:
            prompt_messages.append({"role": "system", "content": system_prompt})
        prompt_messages.append({"role": "user", "content": user_content})

        chosen = prediction if is_match else correct_answer
        rejected = item.get("rejected_fallback", "我不确定。") if is_match else prediction

        triplets.append({
            "prompt": prompt_messages,
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "images": [image_path],
        })
        print(f"    匹配：{is_match}")
    return triplets


def save_triplets(triplets, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t in triplets:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"三元对已保存至: {path}")


# ==================== DPO 训练 ====================

def main(config_path="dpo_train.yaml"):
    cfg = load_config(config_path)
    model_cfg = cfg["model"]
    data_cfg = cfg["dataset"]
    train_cfg = cfg["training"]
    lora_cfg = cfg["lora"]
    infer_cfg = cfg.get("inference", {})

    # 1. 加载模型
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=model_cfg["name"],
        max_seq_length=model_cfg["max_seq_length"],
        load_in_4bit=model_cfg.get("load_in_4bit", True),
        use_gradient_checkpointing=model_cfg.get("gradient_checkpointing", "unsloth"),
        dtype=model_cfg.get("dtype"),
        trust_remote_code=model_cfg.get("trust_remote_code", True),
        attn_implementation=model_cfg.get("attn_implementation"),
    )

    # 关键：使用完整 Processor，确保视觉字段（image_grid_thw 等）可生成
    processor = AutoProcessor.from_pretrained(
        model_cfg["name"],
        trust_remote_code=model_cfg.get("trust_remote_code", True),
    )

    # 2. 推理 + 构建三元对
    triplet_path = data_cfg["triplet_output"]
    if os.path.exists(triplet_path) and data_cfg.get("reuse_triplets", False):
        print(f"复用已有三元对: {triplet_path}")
    else:
        with open(data_cfg["inference_manifest"], "r", encoding="utf-8") as f:
            content = f.read().strip()
        if content.startswith("["):
            data_items = json.loads(content)
        else:
            data_items = [json.loads(line) for line in content.splitlines() if line.strip()]
        max_samples = data_cfg.get("max_samples")
        if max_samples:
            data_items = data_items[:max_samples]
        print(f"\n开始批量推理，共 {len(data_items)} 条...")
        triplets = build_dpo_triplets(
            model, tokenizer, data_items,
            system_prompt=data_cfg.get("system_prompt", ""),
            max_new_tokens=infer_cfg.get("max_new_tokens", 256),
        )
        save_triplets(triplets, triplet_path)

    # 3. LoRA / QLoRA
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=lora_cfg.get("finetune_vision_layers", True),
        finetune_language_layers=lora_cfg.get("finetune_language_layers", True),
        finetune_attention_modules=lora_cfg.get("finetune_attention_modules", True),
        finetune_mlp_modules=lora_cfg.get("finetune_mlp_modules", True),
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg.get("dropout", 0.0),
        bias=lora_cfg.get("bias", "none"),
        random_state=lora_cfg.get("seed", 3407),
        use_rslora=lora_cfg.get("use_rslora", False),
        loftq_config=lora_cfg.get("loftq_config", None),
    )
    FastVisionModel.for_training(model)

    # 4. 加载三元对数据集
    dataset = load_dataset(data_cfg["format"], data_files=triplet_path, split="train")
    dataset = standardize_data_formats(dataset)
    print("[DEBUG] dataset columns:", dataset.column_names)

    eval_dataset = None
    if data_cfg.get("eval_file"):
        eval_dataset = load_dataset(
            data_cfg["format"], data_files=data_cfg["eval_file"], split="train",
        )
        eval_dataset = standardize_data_formats(eval_dataset)

    # 5. DPO 训练参数
    dpo_args = DPOConfig(
        output_dir=train_cfg["output_dir"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=float(train_cfg["learning_rate"]),
        num_train_epochs=train_cfg["num_train_epochs"],
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.1),
        weight_decay=train_cfg.get("weight_decay", 0.0),
        max_grad_norm=train_cfg.get("max_grad_norm", 1.0),
        optim=train_cfg.get("optim", "adamw_8bit"),
        bf16=train_cfg.get("bf16", True),
        fp16=train_cfg.get("fp16", False),
        logging_steps=train_cfg.get("logging_steps", 10),
        save_steps=train_cfg.get("save_steps", 100),
        save_total_limit=train_cfg.get("save_total_limit", 2),
        seed=train_cfg.get("seed", 42),
        report_to=train_cfg.get("report_to", []),
        remove_unused_columns=False,
        max_length=train_cfg.get("max_length", 4096),
        #max_prompt_length=train_cfg.get("max_prompt_length", 4096),
        beta=train_cfg.get("beta", 0.1),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
        dataloader_pin_memory=train_cfg.get("dataloader_pin_memory", False),
    )

    # 6. DPOTrainer（使用 Processor，恢复默认 _prepare_dataset）
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=processor,
    )

    # 7. 训练
    print("开始 DPO 对齐训练...")
    trainer.train()

    # 8. 保存 LoRA 适配器
    save_dir = train_cfg.get(
        "save_adapter_dir",
        os.path.join(train_cfg["output_dir"], "lora_adapter"),
    )
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"LoRA 适配器已保存至: {save_dir}")


if __name__ == "__main__":
    CONFIG_PATH = r'F:\Python-Project\Qwen3_VL\Train\Alignment_train\Alignment_train_yaml\dpo_train.yaml'
    main(CONFIG_PATH)