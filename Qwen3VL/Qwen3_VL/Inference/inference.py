#!/usr/bin/env python3
"""
Unsloth 加速推理脚本（文本 + 图片 + 视频）
- 支持 merge 模型 / base+LoRA 加载
- 文本：JSON 文件/目录；图片：图片文件/目录；视频：视频文件/目录
- 菜单驱动：常规推理 / 推理+审查生成数据 / 查看已有结果 / 交互对话
- 推理结果可视化（终端打印 + 可选调用系统程序打开图片/视频）
- 运行方式：python inference.py   （无需任何命令行参数）
- YAML 路径由代码顶部常量 YAML_PATH 指定，其余全部参数由 YAML 提供
- 新增：任意功能运行过程中，输入 /switch 可随时唤出功能切换菜单；
        输入 /exit 或 /0 退出程序
- 新增：交互式对话中支持 /batch <目录> [提示词] 临时批量生成描述
"""

import os
import sys
import json
import yaml
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
from dataclasses import dataclass, field, fields as dc_fields, asdict

import torch
from PIL import Image

try:
    from qwen_vl_utils import process_vision_info
    _HAS_QWEN_VL_UTILS = True
except ImportError:
    _HAS_QWEN_VL_UTILS = False


# =====================================================================
# 完整 YAML 配置文件路径（在这里指定，运行 python inference.py 即读取）
# =====================================================================
YAML_PATH = r'F:\Python-Project\Qwen3_VL\Inference\inference.yaml'


# =====================================================================
# 全局模式切换机制
# =====================================================================
# 用户在任意阻塞式输入点输入 /switch 时，抛出 ModeSwitchRequest，
# 由 main 顶层捕获后唤出功能菜单让用户选择目标，再重新进入对应功能。
# 输入 /exit 或 /0 直接退出程序。
# 说明：这些指令硬编码，不新增 YAML 字段，避免触发"未知字段"校验。
SWITCH_COMMAND = "/switch"      # 唤出切换菜单
BATCH_COMMAND = "/batch"        # 对话内临时批量（目录 + 可选提示词）
EXIT_COMMANDS_EXTRA = {"/exit", "/0"}  # 直接退出

# 统一提示语（避免每次手写重复，且不占用 YAML 字段）
MSG_SWITCH_HINT = "提示：任意输入处可输入 /switch 切换功能，/exit 或 /0 退出。"
MSG_SWITCH_MENU_TITLE = "===== 功能切换 ====="
MSG_SWITCH_INVALID = "[切换] 无效选项，请重新输入 1/2/3/4/0。"

MSG_BATCH_USAGE = "[批量] 用法：/batch <目录> [提示词]（目录含空格请用引号包裹）"
MSG_BATCH_NOT_DIR = "[批量] 不是有效目录: {}"
MSG_BATCH_EMPTY = "[批量] 目录 {} 下没有可处理的图片/视频"
MSG_BATCH_DONE = "[批量] 完成，共 {} 条结果。"


class ModeSwitchRequest(Exception):
    """用户请求唤出功能切换菜单。"""
    pass


class ExitRequest(Exception):
    """用户请求直接退出程序。"""
    pass


def _is_switch_command(text: Optional[str]) -> bool:
    if text is None:
        return False
    return text.strip().lower() == SWITCH_COMMAND


def _is_exit_command(text: Optional[str]) -> bool:
    if text is None:
        return False
    return text.strip().lower() in EXIT_COMMANDS_EXTRA


def prompt_input(prompt: str) -> str:
    """
    统一的安全输入函数：
    - 读取用户输入；
    - 若为 /switch 则抛出 ModeSwitchRequest；
    - 若为 /exit 或 /0 则抛出 ExitRequest；
    - 否则原样返回。
    所有原本的 input() 调用点都应替换为本函数。
    注意：/batch 不在此拦截，由 interactive_chat 自行处理。
    """
    raw = input(prompt)
    if _is_switch_command(raw):
        raise ModeSwitchRequest()
    if _is_exit_command(raw):
        raise ExitRequest()
    return raw


# ==================== 配置（无默认值，全部由完整 YAML 提供）====================
@dataclass
class InferenceConfig:
    # ---------- 流程控制 ----------
    do_review: bool

    # ---------- 模型 ----------
    model_path: str
    load_mode: str
    base_model_path: str
    max_seq_length: int
    load_in_4bit: bool
    dtype: Optional[str]
    device_map: str

    # ---------- 生成 ----------
    temperature: float
    top_p: float
    top_k: int
    max_new_tokens: int
    do_sample: bool
    system_prompt: str
    enable_thinking: bool

    # ---------- 多模态（图片）----------
    enable_multimodal: bool
    image_token: str
    detection_prompt: str
    image_extensions: List[str]

    # ---------- 多模态（视频）----------
    enable_video: bool
    video_extensions: List[str]
    video_prompt: str
    video_fps: float
    max_video_frames: int

    # ---------- 输入 ----------
    input_path: str
    batch_mode: bool

    # ---------- 输出 ----------
    output_dir: str
    output_inference_file: str
    finetune_output_file: str
    dpo_output_file: str
    json_indent: int
    ensure_ascii: bool

    # ---------- 交互命令 ----------
    exit_commands: List[str]
    image_prefix: str
    video_prefix: str
    image_prompt_label: str
    video_prompt_label: str
    prompt_label: str
    user_label: str
    assistant_label: str

    # ---------- 审查 ----------
    review_yes: List[str]
    review_no: List[str]
    review_skip: List[str]
    review_skip_all: List[str]
    review_prompt: str
    review_manual_prompt: str
    review_missing: str

    # ---------- 菜单 & 可视化 ----------
    show_menu: bool
    menu_title: str
    visualize_preview_chars: int
    visualize_page_size: int
    open_media_default: bool
    menu_prompt: str
    menu_confirm_open_media: str
    menu_continue_prompt: str
    menu_invalid: str
    menu_exit_msg: str
    menu_input_empty_warn: str
    menu_done_msg: str


def _validate(cfg: InferenceConfig):
    if cfg.load_mode not in ("merge", "lora"):
        raise ValueError(f"load_mode 必须为 'merge' 或 'lora'，当前: {cfg.load_mode}")
    if cfg.load_mode == "lora" and not cfg.base_model_path:
        raise ValueError("load_mode='lora' 时必须提供 base_model_path")
    if cfg.dtype is not None and cfg.dtype not in ("float16", "bfloat16", "float32"):
        raise ValueError(f"dtype 非法: {cfg.dtype}")
    if cfg.temperature < 0:
        raise ValueError("temperature 不能为负")
    if not (0 < cfg.top_p <= 1):
        raise ValueError("top_p 必须在 (0, 1] 区间")
    if cfg.top_k < 0:
        raise ValueError("top_k 不能为负")
    if cfg.max_new_tokens <= 0:
        raise ValueError("max_new_tokens 必须为正")
    if cfg.video_fps <= 0:
        raise ValueError("video_fps 必须为正")
    if cfg.max_video_frames <= 0:
        raise ValueError("max_video_frames 必须为正")
    if cfg.json_indent < 0:
        raise ValueError("json_indent 不能为负")
    if not cfg.output_dir:
        raise ValueError("output_dir 不能为空")
    if cfg.visualize_preview_chars <= 0:
        raise ValueError("visualize_preview_chars 必须为正")
    if cfg.visualize_page_size <= 0:
        raise ValueError("visualize_page_size 必须为正")


def load_config(config_path: str) -> InferenceConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    print(f"[配置] 载入 YAML: {config_path}")

    required = {f.name for f in dc_fields(InferenceConfig)}
    missing = required - set(data.keys())
    if missing:
        raise ValueError(f"YAML 缺少必填字段: {sorted(missing)}")
    unknown = set(data.keys()) - required
    if unknown:
        raise ValueError(f"YAML 含未知字段（可能拼写错误）: {sorted(unknown)}")

    cfg = InferenceConfig(**data)
    _validate(cfg)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    return cfg


def resolve_output_path(cfg: InferenceConfig, filename: str) -> str:
    p = Path(filename)
    return str(p) if p.is_absolute() else str(Path(cfg.output_dir) / filename)


# ==================== 模型加载（带缓存，避免切换模式时重复加载）====================
# 切换模式时若反复加载大模型会非常慢，这里做进程内缓存：
# 以"是否多模态模式"为 key 缓存最近一次加载的 (model, tokenizer/processor)。
_MODEL_CACHE: Dict[str, Tuple[object, object]] = {}


def load_model(cfg: InferenceConfig, use_cache: bool = True):
    cache_key = "vision" if cfg.enable_multimodal else "text"
    if use_cache and cache_key in _MODEL_CACHE:
        print(f"[加载] 复用已加载的模型（{cache_key}）")
        return _MODEL_CACHE[cache_key]

    dtype = getattr(torch, cfg.dtype) if cfg.dtype else None

    if cfg.enable_multimodal:
        from unsloth import FastVisionModel
        from transformers import AutoProcessor

        base = cfg.base_model_path if cfg.load_mode == "lora" else cfg.model_path
        print(f"[加载-视觉] 基座: {base}")
        model, tokenizer = FastVisionModel.from_pretrained(
            model_name=base,
            offload_layers="auto",
            max_seq_length=cfg.max_seq_length,
            dtype=dtype,
            load_in_4bit=cfg.load_in_4bit,
            device_map=cfg.device_map,
        )
        if cfg.load_mode == "lora":
            from peft import PeftModel
            print(f"[加载-视觉] LoRA: {cfg.model_path}")
            model = PeftModel.from_pretrained(model, cfg.model_path)
            model = model.merge_and_unload()

        processor = AutoProcessor.from_pretrained(base)
        print(f"[诊断] processor 类型: {type(processor).__name__}")
        FastVisionModel.for_inference(model)
        _MODEL_CACHE[cache_key] = (model, processor)
        return model, processor

    from unsloth import FastLanguageModel
    base = cfg.base_model_path if cfg.load_mode == "lora" else cfg.model_path
    print(f"[加载-文本] 基座: {base}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base,
        max_seq_length=cfg.max_seq_length,
        dtype=dtype,
        load_in_4bit=cfg.load_in_4bit,
        device_map=cfg.device_map,
    )
    if cfg.load_mode == "lora":
        from peft import PeftModel
        print(f"[加载-文本] LoRA: {cfg.model_path}")
        model = PeftModel.from_pretrained(model, cfg.model_path)
        model = model.merge_and_unload()

    FastLanguageModel.for_inference(model)
    _MODEL_CACHE[cache_key] = (model, tokenizer)
    return model, tokenizer


# ==================== 文本推理 ====================
def build_messages(user_input: str, system_prompt: str = "",
                   history: Optional[List[Dict]] = None) -> List[Dict]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_input})
    return messages


def generate_text_response(model, tokenizer, messages: List[Dict],
                           cfg: InferenceConfig) -> str:
    """纯文本模式（FastLanguageModel 的 tokenizer）"""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=cfg.enable_thinking,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            do_sample=cfg.do_sample,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    return tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()


def generate_vision_text_response(model, processor, messages: List[Dict],
                                  cfg: InferenceConfig) -> str:
    """多模态 processor 下的纯文本推理（不带图片/视频）"""
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text],
        images=None,
        videos=None,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            do_sample=cfg.do_sample,
        )
    return processor.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    ).strip()


# ==================== 视觉推理（图片/视频共用）====================
def is_image_file(p: Union[str, Path], cfg: InferenceConfig) -> bool:
    return Path(p).suffix.lower() in cfg.image_extensions


def is_video_file(p: Union[str, Path], cfg: InferenceConfig) -> bool:
    return Path(p).suffix.lower() in cfg.video_extensions


def _vision_generate(model, processor, messages: List[Dict],
                     cfg: InferenceConfig) -> str:
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = None, None
    if _HAS_QWEN_VL_UTILS:
        image_inputs, video_inputs = process_vision_info(messages)

    kwargs = dict(text=[text], padding=True, return_tensors="pt")
    if image_inputs is not None:
        kwargs["images"] = image_inputs
    if video_inputs is not None:
        kwargs["videos"] = video_inputs
    inputs = processor(**kwargs).to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            do_sample=cfg.do_sample,
        )
    return processor.decode(
        out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()


def infer_one_image(model, processor, image_path: str, prompt: str,
                    cfg: InferenceConfig) -> str:
    image = Image.open(image_path).convert("RGB")
    messages = [
        {"role": "system", "content": [{"type": "text", "text": cfg.system_prompt}]},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]},
    ]
    return _vision_generate(model, processor, messages, cfg)


def infer_image_file(model, processor, image_path: str,
                     cfg: InferenceConfig,
                     prompt: Optional[str] = None) -> List[Dict]:
    """单图推理。prompt 为 None 时使用 YAML 的 detection_prompt。"""
    prompt = prompt if prompt else cfg.detection_prompt
    print(f"[视觉推理] {image_path}")
    resp = infer_one_image(model, processor, image_path, prompt, cfg)
    return [{
        "image_path": str(image_path),
        "messages": [
            {"role": "system", "content": cfg.system_prompt},
            {"role": "user", "content": f"{cfg.image_prompt_label} {prompt}"},
        ],
        "response": resp,
    }]


def infer_image_folder(model, processor, folder: str,
                       cfg: InferenceConfig,
                       prompt: Optional[str] = None) -> List[Dict]:
    imgs = [p for p in sorted(Path(folder).iterdir())
            if p.is_file() and p.suffix.lower() in cfg.image_extensions]
    if not imgs:
        return []
    results = []
    for p in imgs:
        try:
            results.extend(infer_image_file(model, processor, str(p), cfg, prompt))
        except (ModeSwitchRequest, ExitRequest):
            # 模式切换 / 退出请求必须向上冒泡，不能当作普通错误吞掉
            raise
        except Exception as e:
            print(f"[错误] {p.name}: {e}")
    return results


def infer_one_video(model, processor, video_path: str, prompt: str,
                    cfg: InferenceConfig) -> str:
    messages = [
        {"role": "system", "content": [{"type": "text", "text": cfg.system_prompt}]},
        {"role": "user", "content": [
            {"type": "video", "video": f"file://{video_path}",
             "fps": cfg.video_fps, "max_frames": cfg.max_video_frames},
            {"type": "text", "text": prompt},
        ]},
    ]
    return _vision_generate(model, processor, messages, cfg)


def infer_video_file(model, processor, video_path: str,
                     cfg: InferenceConfig,
                     prompt: Optional[str] = None) -> List[Dict]:
    """单视频推理。prompt 为 None 时使用 YAML 的 video_prompt。"""
    prompt = prompt if prompt else cfg.video_prompt
    print(f"[视频推理] {video_path}")
    resp = infer_one_video(model, processor, video_path, prompt, cfg)
    return [{
        "video_path": str(video_path),
        "messages": [
            {"role": "system", "content": cfg.system_prompt},
            {"role": "user", "content": f"{cfg.video_prompt_label} {prompt}"},
        ],
        "response": resp,
    }]


def infer_video_folder(model, processor, folder: str,
                       cfg: InferenceConfig,
                       prompt: Optional[str] = None) -> List[Dict]:
    vids = [p for p in sorted(Path(folder).iterdir())
            if p.is_file() and p.suffix.lower() in cfg.video_extensions]
    if not vids:
        return []
    results = []
    for p in vids:
        try:
            results.extend(infer_video_file(model, processor, str(p), cfg, prompt))
        except (ModeSwitchRequest, ExitRequest):
            raise
        except Exception as e:
            print(f"[错误] {p.name}: {e}")
    return results


# ==================== 文本 JSON 输入推理 ====================
def infer_single_json(model, tokenizer, input_path: str,
                      cfg: InferenceConfig) -> List[Dict]:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "messages" in data:
        items = [data["messages"]]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("输入 JSON 需为 messages 列表或含 messages 的对象")

    results = []
    for msgs in items:
        resp = generate_text_response(model, tokenizer, msgs, cfg)
        results.append({"messages": msgs, "response": resp})
    return results


def infer_json_folder(model, tokenizer, input_dir: str,
                      cfg: InferenceConfig) -> List[Dict]:
    json_files = sorted(Path(input_dir).glob("*.json"))
    if not json_files:
        return []
    all_results = []
    for jf in json_files:
        print(f"[批推理] 处理: {jf.name}")
        try:
            res = infer_single_json(model, tokenizer, str(jf), cfg)
            for r in res:
                r["source_file"] = jf.name
            all_results.extend(res)
        except (ModeSwitchRequest, ExitRequest):
            raise
        except Exception as e:
            print(f"[错误] {jf.name}: {e}")
    return all_results


# ==================== 保存 & 训练数据生成 ====================
def save_conversations(results: List[Dict], output_path: str, cfg: InferenceConfig):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=cfg.ensure_ascii, indent=cfg.json_indent)
    print(f"[保存] 对话结果 -> {output_path}")


def generate_finetune_json(results: List[Dict], output_path: str,
                           cfg: InferenceConfig,
                           accepted_indices: Optional[List[int]] = None):
    if accepted_indices is None:
        accepted_indices = list(range(len(results)))
    data = []
    for idx in accepted_indices:
        r = results[idx]
        messages = r["messages"] + [{"role": "assistant", "content": r["response"]}]
        item = {"messages": messages}
        if "image_path" in r:
            item["image"] = r["image_path"]
        if "video_path" in r:
            item["video"] = r["video_path"]
        data.append(item)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=cfg.ensure_ascii, indent=cfg.json_indent)
    print(f"[微调数据] {len(data)} 条 -> {output_path}")


def extract_user_text(r: Dict, cfg: InferenceConfig) -> str:
    for msg in reversed(r["messages"]):
        if msg["role"] == "user" and isinstance(msg["content"], str):
            return (msg["content"]
                    .replace(cfg.image_prompt_label, "")
                    .replace(cfg.video_prompt_label, "")
                    .strip())
    return ""


def generate_dpo_json(results: List[Dict], output_path: str,
                      cfg: InferenceConfig,
                      rejected_map: Dict[int, str]):
    data = []
    for idx, manual in rejected_map.items():
        r = results[idx]
        item = {
            "prompt": extract_user_text(r, cfg),
            "chosen": manual,
            "rejected": r["response"],
        }
        if "image_path" in r:
            item["image"] = r["image_path"]
        if "video_path" in r:
            item["video"] = r["video_path"]
        data.append(item)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=cfg.ensure_ascii, indent=cfg.json_indent)
    print(f"[DPO数据] {len(data)} 条 -> {output_path}")


# ==================== 审查 ====================
def review_results(results: List[Dict], cfg: InferenceConfig
                   ) -> Tuple[List[int], Dict[int, str]]:
    accepted, rejected_map = [], {}
    print("\n===== 结果审查 =====")
    print(MSG_SWITCH_HINT)
    for i, r in enumerate(results):
        src = r.get("image_path") or r.get("video_path") or r.get("source_file") or ""
        print(f"\n--- [{i}] {src}")
        print(f"    用户: {str(r['messages'][-1]['content'])[:200]}")
        print(f"    模型: {r['response'][:300]}")
        while True:
            # 关键：用 prompt_input 包装，可被 /switch、/exit 中断
            c = prompt_input(cfg.review_prompt).strip().lower()
            if c in cfg.review_yes:
                accepted.append(i)
                break
            elif c in cfg.review_no:
                manual = prompt_input(cfg.review_manual_prompt).strip()
                rejected_map[i] = manual if manual else cfg.review_missing
                break
            elif c in cfg.review_skip_all:
                print(f"[审查] 已跳过剩余 {len(results) - i} 条结果。")
                return accepted, rejected_map
            elif c in cfg.review_skip:
                break
            else:
                print(cfg.review_prompt)
    return accepted, rejected_map


# ==================== 多模态目录分流 ====================
def handle_vision_dir(model, tok, inp: Path, cfg: InferenceConfig,
                      prompt: Optional[str] = None) -> List[Dict]:
    """处理目录下的图片/视频。prompt 为 None 时各自用 YAML 默认提示词。"""
    files = [p for p in inp.iterdir() if p.is_file()]
    has_img = any(p.suffix.lower() in cfg.image_extensions for p in files)
    has_vid = cfg.enable_video and any(p.suffix.lower() in cfg.video_extensions for p in files)

    results = []
    if has_img:
        results.extend(infer_image_folder(model, tok, str(inp), cfg, prompt))
    if has_vid:
        results.extend(infer_video_folder(model, tok, str(inp), cfg, prompt))
    if not results:
        print(f"[警告] 目录 {inp} 下没有可处理的图片/视频")
    return results


# ==================== 可视化 ====================
def _open_media(path: str):
    """调用系统默认程序打开图片/视频"""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            os.system(f'open "{path}"')
        else:
            os.system(f'xdg-open "{path}"')
    except Exception as e:
        print(f"[提示] 无法自动打开 {path}: {e}")


def visualize_results(results: List[Dict], cfg: InferenceConfig, open_media: bool = False):
    """可视化展示推理结果：来源 + 对话 + 模型回复"""
    print("\n" + "=" * 70)
    print(f"推理结果可视化（共 {len(results)} 条）")
    print("=" * 70)

    n = cfg.visualize_preview_chars
    for i, r in enumerate(results):
        print(f"\n--- [{i}] " + "-" * 50)
        if "image_path" in r:
            print(f"图片: {r['image_path']}")
            if open_media:
                _open_media(r["image_path"])
        if "video_path" in r:
            print(f"视频: {r['video_path']}")
            if open_media:
                _open_media(r["video_path"])
        if "source_file" in r:
            print(f"来源文件: {r['source_file']}")

        for msg in r["messages"]:
            content = msg["content"] if isinstance(msg["content"], str) else str(msg["content"])
            print(f"  [{msg['role']}] {content[:n]}")
        print(f"  [assistant] {r['response']}")

    print("\n" + "=" * 70)


def browse_existing_results(cfg: InferenceConfig):
    """读取已保存结果并分页可视化"""
    path = resolve_output_path(cfg, cfg.output_inference_file)
    p = Path(path)
    if not p.is_file():
        print(f"[提示] 未找到推理结果文件: {path}")
        return
    with open(p, "r", encoding="utf-8") as f:
        results = json.load(f)
    if not results:
        print("[提示] 结果文件为空")
        return

    print(MSG_SWITCH_HINT)
    ans = prompt_input(cfg.menu_confirm_open_media).strip().lower()
    open_media = cfg.open_media_default if not ans else ans in cfg.review_yes

    page_size = cfg.visualize_page_size
    total = len(results)
    idx = 0
    while idx < total:
        chunk = results[idx: idx + page_size]
        visualize_results(chunk, cfg, open_media=open_media)
        idx += page_size
        if idx < total:
            nxt = prompt_input(cfg.menu_continue_prompt).strip().lower()
            if nxt == "q":
                break


# ==================== /batch 参数解析 ====================
def _split_batch_arg(arg: str) -> Tuple[Optional[str], Optional[str]]:
    """
    解析 /batch 后面的参数，返回 (目录, 提示词或 None)。

    支持形式：
      - 'F:\\dir'                     -> ('F:\\dir', None)
      - 'F:\\dir 提示词...'           -> ('F:\\dir', '提示词...')
      - '"F:\\my dir" 提示词...'      -> ('F:\\my dir', '提示词...')
      - ''                            -> (None, None)
    """
    s = arg.strip()
    if not s:
        return None, None
    if s.startswith('"'):
        end = s.find('"', 1)
        if end == -1:
            return s[1:], None
        directory = s[1:end]
        rest = s[end + 1:].strip()
        return directory, (rest if rest else None)
    parts = s.split(None, 1)
    if len(parts) == 1:
        return parts[0], None
    return parts[0], (parts[1].strip() or None)


# ==================== 交互式对话 ====================
def interactive_chat(cfg: InferenceConfig):
    model, tok = load_model(cfg)
    print("\n===== 交互式对话（输入 exit 退出）=====")
    print("提示：单图用 [image] 路径；单视频用 [video] 路径；")
    print("      批量用 /batch <目录> [提示词]（提示词省略则用 YAML 默认，目录含空格请用引号）")
    print("      切功能用 /switch；退出用 /exit 或 /0。")
    history = []
    while True:
        u = prompt_input(cfg.user_label).strip()
        if u.lower() in cfg.exit_commands:
            break

        # ---------- 对话内临时批量：/batch <目录> [提示词] ----------
        if u.lower().startswith(BATCH_COMMAND):
            arg = u[len(BATCH_COMMAND):]
            directory, prompt = _split_batch_arg(arg)
            if not directory:
                print(MSG_BATCH_USAGE)
                continue
            inp = Path(directory)
            if not inp.is_dir():
                print(MSG_BATCH_NOT_DIR.format(directory))
                continue

            # 两步式：没给提示词就问一句（直接回车用 YAML 默认）
            if prompt is None:
                default_hint = cfg.video_prompt if cfg.enable_video else cfg.detection_prompt
                prompt = prompt_input(
                    f"提示词（直接回车用默认：{default_hint[:40]}...）: "
                ).strip() or None

            print(f"[批量] 开始处理目录: {inp}")
            if cfg.enable_multimodal:
                results = handle_vision_dir(model, tok, inp, cfg, prompt)
            else:
                results = infer_json_folder(model, tok, str(inp), cfg)

            if results:
                save_conversations(
                    results,
                    resolve_output_path(cfg, cfg.output_inference_file),
                    cfg,
                )
                visualize_results(results, cfg, open_media=False)
                print(MSG_BATCH_DONE.format(len(results)))
            else:
                print(MSG_BATCH_EMPTY.format(inp))
            continue

        # ---------- 单图 ----------
        if cfg.enable_multimodal and u.startswith(cfg.image_prefix):
            img = u[len(cfg.image_prefix):].strip()
            prompt = prompt_input(cfg.prompt_label).strip() or cfg.detection_prompt
            resp = infer_one_image(model, tok, img, prompt, cfg)
            print(f"{cfg.assistant_label}{resp}")
            history += [{"role": "user", "content": u},
                        {"role": "assistant", "content": resp}]
        # ---------- 单视频 ----------
        elif cfg.enable_video and u.startswith(cfg.video_prefix):
            vid = u[len(cfg.video_prefix):].strip()
            prompt = prompt_input(cfg.prompt_label).strip() or cfg.video_prompt
            resp = infer_one_video(model, tok, vid, prompt, cfg)
            print(f"{cfg.assistant_label}{resp}")
            history += [{"role": "user", "content": u},
                        {"role": "assistant", "content": resp}]
        # ---------- 普通聊天 ----------
        else:
            msgs = build_messages(u, cfg.system_prompt, history)
            if cfg.enable_multimodal:
                resp = generate_vision_text_response(model, tok, msgs, cfg)
            else:
                resp = generate_text_response(model, tok, msgs, cfg)
            print(f"{cfg.assistant_label}{resp}")
            history += [{"role": "user", "content": u},
                        {"role": "assistant", "content": resp}]


# ==================== 推理执行 ====================
def run_inference(cfg: InferenceConfig) -> List[Dict]:
    """加载模型并执行推理，返回结果列表；失败返回空列表。
    功能 1/2 走这里，提示词使用 YAML 默认值。"""
    if not cfg.input_path:
        print(cfg.menu_input_empty_warn)
        return []

    model, tok = load_model(cfg)
    inp = Path(cfg.input_path)

    if cfg.enable_multimodal:
        if inp.is_dir():
            return handle_vision_dir(model, tok, inp, cfg)
        elif inp.is_file() and is_image_file(inp, cfg):
            return infer_image_file(model, tok, str(inp), cfg)
        elif inp.is_file() and cfg.enable_video and is_video_file(inp, cfg):
            return infer_video_file(model, tok, str(inp), cfg)
        else:
            print("[错误] 多模态模式 input_path 应为图片/视频文件或包含它们的目录")
            return []
    else:
        if inp.is_dir():
            return infer_json_folder(model, tok, str(inp), cfg)
        elif inp.is_file():
            return infer_single_json(model, tok, str(inp), cfg)
        else:
            print("[错误] 文本模式 input_path 应为 JSON 文件或 JSON 目录")
            return []


# ==================== 各功能处理器（便于被 main 循环复用）====================
def do_inference_flow(cfg: InferenceConfig, with_review: bool) -> None:
    """模式 1 / 2：执行推理（可选审查）并保存。可能抛 ModeSwitchRequest / ExitRequest。"""
    results = run_inference(cfg)
    if not results:
        print("[结束] 无推理结果")
        return

    save_conversations(results, resolve_output_path(cfg, cfg.output_inference_file), cfg)

    ans = prompt_input(cfg.menu_confirm_open_media).strip().lower()
    open_media = cfg.open_media_default if not ans else ans in cfg.review_yes
    visualize_results(results, cfg, open_media=open_media)

    if with_review:
        accepted, rejected_map = review_results(results, cfg)
        if accepted:
            generate_finetune_json(
                results, resolve_output_path(cfg, cfg.finetune_output_file),
                cfg, accepted_indices=accepted,
            )
        if rejected_map:
            generate_dpo_json(
                results, resolve_output_path(cfg, cfg.dpo_output_file),
                cfg, rejected_map,
            )

    print(cfg.menu_done_msg)


# ==================== 功能切换菜单 ====================
def ask_switch_target(cfg: InferenceConfig) -> Optional[str]:
    """
    唤出切换菜单，返回用户选择的目标模式字符串（"1"/"2"/"3"/"4"/"0"）。
    若用户放弃（输入空或非法多次），返回 None 表示取消切换。
    注意：此函数自身也支持 /exit 退出（通过 prompt_input）。
    """
    while True:
        print("\n" + MSG_SWITCH_MENU_TITLE)
        print("  1. 常规推理（只推理并保存结果）")
        print("  2. 推理 + 交互式审查（生成 SFT/DPO 数据）")
        print("  3. 查看已有推理结果（可视化）")
        print("  4. 交互式对话（终端聊天）")
        print("  0. 退出程序")
        print("  （直接回车取消切换，返回当前功能）")
        print("=" * 30)
        raw = prompt_input("切换到哪个功能: ").strip()
        if raw == "":
            return None
        if raw in ("0", "1", "2", "3", "4"):
            return raw
        print(MSG_SWITCH_INVALID)


# ==================== 主流程 ====================
def main():
    print(f"[配置] 完整配置文件: {YAML_PATH}")
    cfg = load_config(YAML_PATH)

    # pending_choice：进入下一轮时首选的模式（由切换菜单携带）
    pending_choice: Optional[str] = None

    while True:
        try:
            # ---------- 选择模式 ----------
            if pending_choice is not None:
                choice = pending_choice
                pending_choice = None
                print(f"[切换] 进入功能 {choice}")
            elif cfg.show_menu:
                print("\n" + "=" * 50)
                print(cfg.menu_title)
                print("  1. 常规推理（只推理并保存结果）")
                print("  2. 推理 + 交互式审查（生成 SFT/DPO 数据）")
                print("  3. 查看已有推理结果（可视化）")
                print("  4. 交互式对话（终端聊天）")
                print("  0. 退出")
                print(MSG_SWITCH_HINT)
                print("=" * 50)
                choice = input(cfg.menu_prompt).strip()
            else:
                choice = "2" if cfg.do_review else "1"

            # ---------- 执行模式 ----------
            if choice == "0":
                print(cfg.menu_exit_msg)
                return

            elif choice == "3":
                browse_existing_results(cfg)
                if cfg.show_menu:
                    continue
                return

            elif choice == "4":
                interactive_chat(cfg)
                if cfg.show_menu:
                    continue
                return

            elif choice in ("1", "2"):
                do_inference_flow(cfg, with_review=(choice == "2"))
                if cfg.show_menu:
                    continue
                return

            else:
                print(cfg.menu_invalid)
                if not cfg.show_menu:
                    return

        except ModeSwitchRequest:
            # 用户在执行过程中输入 /switch：唤出功能切换菜单
            print("\n[切换] 收到 /switch 指令，唤出功能切换菜单...")
            target = ask_switch_target(cfg)
            if target is None:
                print("[切换] 已取消，返回当前功能。")
                # 取消切换后无法从异常点恢复原流程，只能回到主菜单重新选择
                continue
            if target == "0":
                print(cfg.menu_exit_msg)
                return
            pending_choice = target
            continue

        except ExitRequest:
            # 用户输入 /exit 或 /0
            print("\n[退出] 收到退出指令。")
            print(cfg.menu_exit_msg)
            return

        except KeyboardInterrupt:
            print("\n[中断] 收到 Ctrl+C，退出程序。")
            return


if __name__ == "__main__":
    main()