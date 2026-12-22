from ultralytics import YOLO
import pandas as pd
import os


#加载训练好的模型参数
model = YOLO('/run_results/train-9/weights/best.pt')
#加载图片测试集路径
#source = 'F:\\CNN_Dataset\\yolo_example\\HelmetDataset-YOLO\\HelmetDataset-YOLO-Test'
#加载视频测试集路径
source = 'F:\\CNN_Dataset\\yolo_example\\HelmetDataset-YOLO\\HelmetDataset-YOLO-video_Test'
results = model(
    source,
    save = True,
    project = 'F:\\Python-Project\\yolo26\\Evaluate'
)

# 收集所有检测结果
all_detections = []
#遍历results
for r in results:
    img_name = os.path.basename(r.path)
    # 如果该图片有检测框
    if r.boxes is not None and len(r.boxes) > 0:
        # 将 boxes 数据转为列表，并添加图片名
        for box in r.boxes:
            #在.xyxy属性中，取出x1,x2,y1,y2 坐标
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            # 在.conf.item()属性中，取出置信度
            conf = box.conf.item()
            # 在.cls.item()属性中，取出类别标签
            cls_id = int(box.cls.item())
            all_detections.append({
                'image_name': img_name,
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'confidence': conf,
                'class_id': cls_id
            })

# 创建 DataFrame
df = pd.DataFrame(all_detections)

# 保存为 CSV
csv_save_path = '/Evaluate/detections_pandas.csv'
os.makedirs(os.path.dirname(csv_save_path), exist_ok=True)
df.to_csv(csv_save_path, index=False, encoding='utf-8-sig')  # utf-8-sig 方便 Excel 打开

print(f"已保存 {len(df)} 条检测记录到 {csv_save_path}")
