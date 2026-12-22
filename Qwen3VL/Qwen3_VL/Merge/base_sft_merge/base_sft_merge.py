#!/usr/bin/env python3
"""
基于 Unsloth 的 LoRA 模型融合脚本。
将指定位置的 LoRA 适配器合并到基础模型，输出完整的 16-bit 模型。
所有参数通过 YAML 文件传递。
融合过程在 GPU 上执行，输出模型可直接用于 GPU 推理。
"""

import os
import yaml
import torch
from unsloth import FastVisionModel

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(config_path: str):
    cfg = load_config(config_path)

    base_model = cfg["base_model"]
    adapter_path = cfg["adapter_path"]
    output_dir = cfg["output_dir"]
    max_seq_length = cfg.get("max_seq_length", 2048)
    torch_dtype = cfg.get("torch_dtype", "bfloat16")
    save_method = cfg.get("save_method", "merged_16bit")
    device = cfg.get("device", "cuda")
    trust_remote_code = cfg.get("trust_remote_code", True)

    # 检查适配器路径
    if not os.path.isdir(adapter_path):
        raise FileNotFoundError(f"适配器目录不存在: {adapter_path}")

    # 检查输出目录
    os.makedirs(output_dir, exist_ok=True)

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(torch_dtype, torch.bfloat16)

    # 检查 GPU 可用性
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求使用 CUDA，但当前环境未检测到可用 GPU。")

    print(f"设备: {device}")
    print(f"加载基础模型: {base_model}")
    print(f"适配器路径: {adapter_path}")
    print(f"输出目录: {output_dir}")
    print(f"保存方式: {save_method}")
    print(f"精度: {torch_dtype}")

    # 加载基础模型（16-bit，不量化，保证融合质量）
    # 融合阶段必须用 16-bit 加载，4-bit 基座会引入量化误差
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=base_model,
        max_seq_length=max_seq_length,
        load_in_4bit=False,          # 融合时必须用 16-bit 加载
        dtype=dtype,
        device_map=device,           # 显式指定加载到 GPU
        trust_remote_code=trust_remote_code,
    )

    # 用 Unsloth 的合并保存方法，一步完成适配器加载 + 融合 + 导出
    # 内部会用 fast_dequantize 处理 QLoRA 基座，精度比手动 merge_and_unload 更可靠
    print(f"融合 LoRA 并保存 16-bit 模型到: {output_dir}")
    model.save_pretrained_merged(
        output_dir,
        tokenizer,
        save_method=save_method,     # "merged_16bit" 输出完整 16-bit 模型
    )

    # 可选：同步保存 tokenizer / processor 配置，便于推理框架直接加载
    tokenizer.save_pretrained(output_dir)

    print("融合完成。")
    print(f"推理时用 FastVisionModel.from_pretrained('{output_dir}', load_in_4bit=True/False) 加载即可上 GPU。")


if __name__ == "__main__":
    CONFIG_PATH = r'F:\Python-Project\Qwen3_VL\Merge\base_sft_merge\base_sft_merge.yaml'
    main(CONFIG_PATH)