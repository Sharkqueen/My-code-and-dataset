使用说明
单文件推理（交互评价）
text
>>> F:\CNN_Dataset\...\t1.webp

[推理图片] F:\...\t1.webp
[原始输出] {"objects": [{"bbox_2d": [120,300,400,700], "label": "no helmet"}]}
[可视化] -> ./infer_output/images/t1_pred.jpg

============================================================
[人工评价] 请选择 chosen / rejected：
  /ok     模型输出是对的   → chosen=模型输出, rejected=扰动
  /bad    模型输出是错的   → chosen=GT/手输, rejected=模型输出
  /edit   用记事本修正     → chosen=修正版, rejected=模型原输出
  /pair   手动指定两个
  /skip   不保存这条
  /auto   之后全部自动，不再问
  [已找到 GT: F:\...\labels\t1.txt]
============================================================
操作
1. python qwen3_vision_process.py
2. >>> F:\...\001.jpg
3. 看输出，评价> /ok    （或 /bad /edit /pair）
4. 重复 2-3
5. >>> /save          导出可读版检查
6. >>> /exit
产物
./offline_dpo_data.jsonl    ← 训练用
./offline_dpo_data.txt      ← /save 导出的可读版
./infer_output/images/*.jpg ← 可视化


你在 >>> 输入图片路径
        │
        ▼
模型输出 raw（一段 JSON）
        │
        ▼
屏幕出现：
  /ok    模型对   → chosen=raw,        rejected=扰动版
  /bad   模型错   → chosen=GT或手输,   rejected=raw
  /edit  改一改   → chosen=记事本改后, rejected=raw
  /pair  全手动   → chosen=你输,       rejected=你输
  /skip  不要这条
  /auto  以后全自动
        │
        ▼
你敲一个命令 → 写一行 jsonl → 结束










>>> F:\...\HelmetDataset-YOLO-Test\images\001.jpg

[推理图片] F:\...\001.jpg

[原始输出]
{"objects": [{"bbox_2d": [120, 340, 480, 760], "label": "with helmet"}, ...]}

[解析结果] 3 个目标
  with helmet  bbox_2d=[120, 340, 480, 760]
  motor        bbox_2d=[100, 320, 500, 800]
  number       bbox_2d=[300, 600, 420, 680]

[可视化] -> ./infer_output/images/001_pred.jpg

============================================================
[人工评价] 请选择 chosen / rejected：
  /ok     模型输出是对的   → chosen=模型输出, rejected=扰动
  /bad    模型输出是错的   → chosen=GT/手输, rejected=模型输出
  ...
  [已找到 GT: F:\...\labels\001.txt]
============================================================
评价> /bad


>>> /batch F:\...\HelmetDataset-YOLO-Test\images :: 检测所有骑手和头盔
[✓] 使用 GT 作为 chosen
[DPO 已保存] ./offline_dpo_data.jsonl
1. 运行 python qwen3_vision_process.py
2. 在 >>> 下输入图片路径（可带 :: 自定义 prompt）
3. 看模型输出和可视化图
4. 评价> 输入 /ok 或 /bad 或 /edit 或 /pair
5. 重复 2-4
6. 输入 /save 导出可读版检查
7. 输入 /exit 退出

