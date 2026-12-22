from rfdetr import RFDETRNano
import os
from rich import progress

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import warnings
warnings.filterwarnings("ignore", message=".*triton not found.*")

if __name__ == "__main__":   # 添加这一行
    model = RFDETRNano()
    model.train(
        dataset_dir='F:\\Python-Project\\yolo26\\rf_detr\\datasets',
        epochs=20,
        batch_size=8,
        grad_accum_steps=1,
        num_workers=4,
        progress_bar='rich'
    )