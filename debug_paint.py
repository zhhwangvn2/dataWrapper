import os
import cv2
import random
import numpy as np
from pathlib import Path

# ==============================
# 参数
# ==============================

image_dir = "simulation_data/images/train"
label_dir = "simulation_data/labels/train"
output_dir = "debug"

sample_num = 20   # 随机可视化数量

os.makedirs(output_dir, exist_ok=True)

# ==============================
# 获取图片列表
# ==============================

image_paths = list(Path(image_dir).glob("*.png"))

samples = random.sample(image_paths, min(sample_num, len(image_paths)))

print("visualizing:", len(samples))

# ==============================
# 可视化
# ==============================

for img_path in samples:

    name = img_path.stem
    label_path = os.path.join(label_dir, name + ".txt")

    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    if not os.path.exists(label_path):
        print("missing label:", name)
        continue

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:

        parts = list(map(float, line.strip().split()))

        cls = int(parts[0])
        coords = parts[1:]

        pts = []

        for i in range(0, len(coords), 2):

            x = int(coords[i] * w)
            y = int(coords[i+1] * h)

            pts.append([x, y])

        pts = np.array(pts, dtype=np.int32)

        # 画 polygon
        cv2.polylines(
            img,
            [pts],
            True,
            (0,255,0),
            2
        )

        # 画顶点
        for p in pts:
            cv2.circle(img, tuple(p), 3, (0,0,255), -1)

    save_path = os.path.join(output_dir, name + ".png")

    cv2.imwrite(save_path, img)

print("done, saved to:", output_dir)