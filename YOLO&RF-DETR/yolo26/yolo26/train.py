from ultralytics import YOLO
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
#选择模型
model = YOLO('/ultralytics-main/ultralytics-main/ultralytics/cfg/models/26/yolo26.yaml')



results = model.train(
    #指定训练、验证、测试集数据路径，以及类别配置
    data = 'F:\\Python-Project\\yolo26\\ultralytics-main\\ultralytics-main\\ultralytics\\cfg\\datasets\\A_train_base_on_coco.yaml',
    epochs = 150,                #训练轮数
    batch = 32,                 #批量大小
    imgsz = 640,                #图片大小
    scale = 0.5,                #S:0.9; M:0.9; L:0.9; X:0.9 缩放因子，针对模型的规模进行调整
    mosaic = 1,                 #true
    mixup = 0.0,                #S:0.05; M:0.15; L:0.15; X:0.2
    copy_paste = 0.1,           ##S:0.15; M:0.4; L:0.5; X:0.6
    device = 'cuda:0',
    workers = 0,
    #指定训练结果导出路径
    project = r'F:\Python-Project\yolo26\run_results'

    )