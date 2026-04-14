import json
import cv2
import numpy as np
import os

# ====== 修改这里 ======
json_path = r"zhu/image_undistort_964560373_.json"      # json路径
image_path = r"zhu/image_undistort_964560373_.png"     # 对应图片路径
output_path = r"output.png"        # 输出图片路径
# ======================

# 读取json
with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 读取图片
image = cv2.imread(image_path)
overlay = image.copy()

# 遍历所有 shapes
for shape in data["shapes"]:
    points = np.array(shape["points"], dtype=np.int32)

    # 画填充多边形（半透明）
    # cv2.fillPoly(overlay, [points], color=(0, 0, 255))  # 红色填充

    # 画轮廓
    cv2.polylines(image, [points], isClosed=True, color=(0, 255, 0), thickness=3)

# 半透明叠加
alpha = 0.4
result = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

# 保存结果
cv2.imwrite(output_path, result)

print("绘制完成，已保存到:", output_path)