import cv2
import numpy as np
import os
from pathlib import Path

# -----------------------------
# 你的函数（保持不变）
# -----------------------------

def is_clockwise(contour):
    value = 0
    num = len(contour)
    for i in range(num):
        p1 = contour[i]
        p2 = contour[(i+1) % num]
        value += (p2[0][0] - p1[0][0]) * (p2[0][1] + p1[0][1])
    return value < 0


def get_merge_point_idx(contour1, contour2):
    idx1 = 0
    idx2 = 0
    distance_min = -1

    for i, p1 in enumerate(contour1):
        for j, p2 in enumerate(contour2):

            distance = (p2[0][0]-p1[0][0])**2 + (p2[0][1]-p1[0][1])**2

            if distance_min < 0 or distance < distance_min:
                distance_min = distance
                idx1 = i
                idx2 = j

    return idx1, idx2


def merge_contours(contour1, contour2, idx1, idx2):

    contour = []

    contour.extend(contour1[:idx1+1])
    contour.extend(contour2[idx2:])
    contour.extend(contour2[:idx2+1])
    contour.extend(contour1[idx1:])

    return np.array(contour)


def merge_with_parent(contour_parent, contour):

    if not is_clockwise(contour_parent):
        contour_parent = contour_parent[::-1]

    if is_clockwise(contour):
        contour = contour[::-1]

    idx1, idx2 = get_merge_point_idx(contour_parent, contour)

    return merge_contours(contour_parent, contour, idx1, idx2)


def mask2polygon(image):

    contours, hierarchies = cv2.findContours(
        image,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_TC89_KCOS
    )

    contours_approx = []

    for contour in contours:

        epsilon = 0.001 * cv2.arcLength(contour, True)

        contour_approx = cv2.approxPolyDP(contour, epsilon, True)

        contours_approx.append(contour_approx)

    contours_parent = []

    for i, contour in enumerate(contours_approx):

        parent_idx = hierarchies[0][i][3]

        if parent_idx < 0 and len(contour) >= 3:

            contours_parent.append(contour)

        else:

            contours_parent.append([])

    for i, contour in enumerate(contours_approx):

        parent_idx = hierarchies[0][i][3]

        if parent_idx >= 0 and len(contour) >= 3:

            contour_parent = contours_parent[parent_idx]

            if len(contour_parent) == 0:
                continue

            contours_parent[parent_idx] = merge_with_parent(contour_parent, contour)

    polygons = []

    for contour in contours_parent:

        if len(contour) == 0:
            continue

        polygon = contour.flatten().tolist()

        polygons.append(polygon)

    return polygons


# -----------------------------
# 批量处理
# -----------------------------

mask_dir = "simulation_data/mask"
label_dir = "simulation_data/labels"

os.makedirs(label_dir, exist_ok=True)

mask_files = list(Path(mask_dir).glob("*.png"))

for mask_path in mask_files:

    mask = cv2.imread(str(mask_path), 0)

    h, w = mask.shape

    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    polygons = mask2polygon(mask)

    if len(polygons) == 0:
        continue

    # -----------------------------
    # 选择顶点最多的 polygon
    # -----------------------------

    max_poly = max(polygons, key=lambda x: len(x))

    pts = np.array(max_poly).reshape(-1, 2)

    poly_norm = []

    for x, y in pts:
        poly_norm.append(x / w)
        poly_norm.append(y / h)

    label = "0 " + " ".join(map(str, poly_norm))

    # label 文件名 = mask 文件名
    label_name = mask_path.stem + ".txt"
    label_path = os.path.join(label_dir, label_name)

    with open(label_path, "w") as f:
        f.write(label + "\n")

    print("saved:", label_path)

print("Done!")