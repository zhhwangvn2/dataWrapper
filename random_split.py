import os
import random
import shutil
from pathlib import Path

# 数据路径
image_train = Path("simulation_data/images/train")
label_train = Path("simulation_data/labels/train")

image_val = Path("simulation_data/images/val")
label_val = Path("simulation_data/labels/val")

# 创建val目录
image_val.mkdir(parents=True, exist_ok=True)
label_val.mkdir(parents=True, exist_ok=True)

# 获取所有图片
images = list(image_train.glob("*.png"))

# 随机抽取200张
num_samples = 200
samples = random.sample(images, min(num_samples, len(images)))

print("selected:", len(samples))

for img_path in samples:

    name = img_path.stem
    label_path = label_train / (name + ".txt")

    # 移动图片
    shutil.move(str(img_path), image_val / img_path.name)

    # 移动label
    if label_path.exists():
        shutil.move(str(label_path), label_val / label_path.name)

print("done!")