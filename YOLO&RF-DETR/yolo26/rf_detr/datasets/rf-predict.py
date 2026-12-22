import os
import glob
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from rfdetr import RFDETRNano
import supervision as sv
from io import BytesIO
import requests


# ============================================================
# 训练好的权重路径（RF-DETR 的 .pth 文件，不是 YOLO 的 .pt）
CHECKPOINT_PATH = r'F:\Python-Project\yolo26\rf_detr\output\checkpoint_best_total.pth'

# 推理模式：'image' 或 'video'
MODE = 'image'
#MODE = 'video'

# 图片输入目录（MODE='image' 时使用）
IMAGE_SOURCE_DIR = [
    r'F:\Python-Project\yolo26\rf_detr\datasets\HelmetDataset-YOLO-Test\images',
]
RECURSIVE_SCAN = True
IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp', '.gif', '.jfif')
# 视频输入路径（MODE='video' 时使用）
VIDEO_SOURCE_PATH = r'F:\CNN_Dataset\yolo_example\HelmetDataset-YOLO\HelmetDataset-YOLO-video_Test\video1.mp4'

# 结果保存根目录
SAVE_DIR = r'F:\Python-Project\yolo26\Evaluate'
os.makedirs(SAVE_DIR, exist_ok=True)

# 置信度阈值（低于该值的检测框会被丢弃）
CONF_THRESHOLD = 0.5

# 类别筛选：只保留这些类别的检测结果（None 表示不筛选，保留所有类别）
# 类别 id 对应你的 data.yaml：0=motor, 1=no helmet, 2=number, 3=with helmet
CLASS_FILTER = None          # 例如：[0, 1] 表示只保留 motor 和 no helmet
# CLASS_FILTER = [1, 3]      # 只保留 no helmet 和 with helmet

# 类别名称列表（顺序必须与训练时的 data.yaml 一致）
CLASS_NAMES = ['motor', 'no helmet', 'number', 'with helmet']

# ============================================================
# 2. 加载模型
# ============================================================

print('正在加载模型...')
model = RFDETRNano(pretrain_weights=CHECKPOINT_PATH)
print('模型加载完成')

# ============================================================
# 3. 工具函数
# ============================================================

def filter_detections(detections):
    """
    按置信度和类别筛选 Detections 对象。
    返回筛选后的 sv.Detections，如果没有保留任何框则返回 None。
    """
    if detections is None or len(detections) == 0:
        return None

    # 置信度筛选
    mask = detections.confidence >= CONF_THRESHOLD

    # 类别筛选
    if CLASS_FILTER is not None:
        class_mask = np.isin(detections.class_id, CLASS_FILTER)
        mask = mask & class_mask

    if not mask.any():
        return None

    # sv.Detections 支持布尔索引
    return detections[mask]


def annotate_frame(frame_bgr, detections, class_names):
    """
    在 BGR 图像上画框和标签。
    返回标注后的 BGR 图像。
    """
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)

    # 构造标签文字
    labels = [
        f'{class_names[int(c)]} {conf:.2f}'
        for c, conf in zip(detections.class_id, detections.confidence)
    ]

    annotated = box_annotator.annotate(scene=frame_bgr.copy(), detections=detections)
    annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)
    return annotated


def detections_to_records(detections, source_name, frame_index=None):
    """
    把 sv.Detections 转成可写入 CSV 的字典列表。
    """
    records = []
    if detections is None or len(detections) == 0:
        return records

    for i in range(len(detections)):
        x1, y1, x2, y2 = detections.xyxy[i].tolist()
        conf = float(detections.confidence[i])
        cls_id = int(detections.class_id[i])
        records.append({
            'source': source_name,
            'frame': frame_index if frame_index is not None else '',
            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
            'confidence': conf,
            'class_id': cls_id,
            'class_name': CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
        })
    return records

def collect_images(source, recursive=True):
    """
    从各种形式的 source 中收集图片路径。
    支持：
      - 单个图片文件路径
      - 单个图片文件夹路径（可选递归）
      - URL（http/https）
      - 上述任意形式的列表
    返回：[(显示名, 路径或URL), ...] 形式的有序列表
    """
    if isinstance(source, (str, os.PathLike)):
        sources = [source]
    else:
        sources = list(source)

    collected = []

    for s in sources:
        s = str(s).strip()

        # URL
        if s.lower().startswith(('http://', 'https://')):
            name = os.path.basename(s.split('?')[0]) or s
            collected.append((name, s))
            continue

        # 本地路径
        if os.path.isfile(s):
            ext = os.path.splitext(s)[1].lower()
            if ext in IMAGE_EXTS:
                collected.append((os.path.basename(s), s))
            else:
                print(f'跳过非图片文件: {s}')
            continue

        if os.path.isdir(s):
            if recursive:
                for root, _, files in os.walk(s):
                    for f in files:
                        if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                            full = os.path.join(root, f)
                            rel = os.path.relpath(full, s)
                            display = rel.replace(os.sep, '_')
                            collected.append((display, full))
            else:
                for f in os.listdir(s):
                    full = os.path.join(s, f)
                    if os.path.isfile(full) and os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                        collected.append((f, full))
            continue

        print(f'警告: 路径不存在或不可识别 -> {s}')

    # 去重（按路径），保持顺序
    seen = set()
    unique = []
    for name, path in collected:
        if path not in seen:
            seen.add(path)
            unique.append((name, path))
    return unique


def load_image(item):
    """
    从本地路径或 URL 加载图片，返回 PIL.Image (RGB)。
    失败返回 None。
    """
    try:
        if isinstance(item, str) and item.lower().startswith(('http://', 'https://')):
            resp = requests.get(item, timeout=15)
            resp.raise_for_status()
            return Image.open(BytesIO(resp.content)).convert('RGB')
        else:
            return Image.open(item).convert('RGB')
    except Exception as e:
        print(f'  读取失败: {item} -> {e}')
        return None


# ============================================================
# 4. 图片推理
# ============================================================

def run_image_inference():
    print('=' * 50)
    print('图片推理模式')
    print('=' * 50)

    # 收集图片
    items = collect_images(IMAGE_SOURCE_DIR, recursive=RECURSIVE_SCAN)
    print(f'共找到 {len(items)} 张图片')

    if len(items) == 0:
        print('未找到图片，退出')
        return

    # 输出目录
    annotated_dir = os.path.join(SAVE_DIR, 'images')
    os.makedirs(annotated_dir, exist_ok=True)

    all_records = []
    ok_count = 0
    fail_count = 0

    for idx, (display_name, item) in enumerate(items):
        print(f'[{idx+1}/{len(items)}] 处理: {display_name}')

        # 读取图片
        image_pil = load_image(item)
        if image_pil is None:
            fail_count += 1
            continue

        frame_bgr = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)

        # RF-DETR 推理
        try:
            raw_detections = model.predict(image_pil, threshold=CONF_THRESHOLD)
        except Exception as e:
            print(f'  推理失败: {e}')
            fail_count += 1
            continue

        # 置信度 + 类别筛选
        detections = filter_detections(raw_detections)

        # 记录结果
        all_records.extend(detections_to_records(detections, display_name))

        # 画框并保存
        if detections is not None:
            annotated = annotate_frame(frame_bgr, detections, CLASS_NAMES)
        else:
            annotated = frame_bgr

        # 输出文件名：保证唯一 + 统一 jpg
        base = os.path.splitext(display_name)[0]
        out_name = base + '.jpg'
        out_path = os.path.join(annotated_dir, out_name)
        cv2.imwrite(out_path, annotated)
        ok_count += 1

    # 保存 CSV
    csv_path = os.path.join(SAVE_DIR, 'detections.csv')
    df = pd.DataFrame(all_records)
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f'\n处理完成：成功 {ok_count} 张，失败 {fail_count} 张')
    print(f'已保存 {len(df)} 条检测记录到 {csv_path}')
    print(f'带框图片保存在 {annotated_dir}')


# ============================================================
# 5. 视频推理
# ============================================================

def run_video_inference():
    print('=' * 50)
    print('视频推理模式')
    print('=' * 50)

    if not os.path.exists(VIDEO_SOURCE_PATH):
        print(f'视频文件不存在: {VIDEO_SOURCE_PATH}')
        return

    cap = cv2.VideoCapture(VIDEO_SOURCE_PATH)
    if not cap.isOpened():
        print(f'无法打开视频: {VIDEO_SOURCE_PATH}')
        return

    # 视频属性
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f'视频信息: {width}x{height} @ {fps:.1f}fps, 共 {total_frames} 帧')

    # 输出视频路径
    video_name = os.path.splitext(os.path.basename(VIDEO_SOURCE_PATH))[0]
    out_video_path = os.path.join(SAVE_DIR, f'{video_name}_annotated.mp4')

    # 视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

    if not writer.isOpened():
        print('无法创建输出视频，尝试使用 XVID 编码器...')
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out_video_path = out_video_path.replace('.mp4', '.avi')
        writer = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            print('无法创建视频写入器，退出')
            cap.release()
            return

    all_records = []
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if frame_idx % 30 == 0:
                print(f'处理进度: {frame_idx}/{total_frames} 帧')

            # 转 RGB 给 RF-DETR
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image_pil = Image.fromarray(frame_rgb)

            # RF-DETR 推理
            raw_detections = model.predict(image_pil, threshold=CONF_THRESHOLD)

            # 筛选
            detections = filter_detections(raw_detections)

            # 记录
            all_records.extend(detections_to_records(detections, video_name, frame_idx))

            # 画框
            if detections is not None:
                annotated = annotate_frame(frame, detections, CLASS_NAMES)
            else:
                annotated = frame

            writer.write(annotated)

    finally:
        cap.release()
        writer.release()
        print(f'\n视频处理完成，共 {frame_idx} 帧')
        print(f'标注视频保存到: {out_video_path}')

    # 保存 CSV
    csv_path = os.path.join(SAVE_DIR, f'{video_name}_detections.csv')
    df = pd.DataFrame(all_records)
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f'已保存 {len(df)} 条检测记录到 {csv_path}')


# ============================================================
# 6. 主入口
# ============================================================

if __name__ == '__main__':
    if MODE == 'image':
        run_image_inference()
    elif MODE == 'video':
        run_video_inference()
    else:
        print(f'未知模式: {MODE}，请设置为 image 或 video')