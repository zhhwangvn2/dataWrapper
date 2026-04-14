import cv2
import os
import numpy as np

# 为不同类别分配不同颜色
COLORS = [
    (0, 0, 255),    # 红
    (0, 255, 0),    # 绿
    (255, 0, 0),    # 蓝
    (0, 255, 255),  # 黄
    (255, 0, 255),  # 紫
    (255, 255, 0),  # 青
    (128, 0, 255),  # 粉
    (255, 128, 0),  # 橙
]


def draw_yolo_segmentation(image_folder, label_folder, output_folder):
    """
    可视化 YOLO 分割标签 (Segmentation Mask)
    标准 YOLO-SEG 格式：每行一个目标
        class_id x1 y1 x2 y2 ... xn yn
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    image_files = [f for f in os.listdir(image_folder)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_files:
        print(f"⚠️  在 {image_folder} 中没有找到图片文件")
        return

    processed = 0
    for img_file in sorted(image_files):
        img_path = os.path.join(image_folder, img_file)
        img = cv2.imread(img_path)

        if img is None:
            print(f"跳过无法读取的图片: {img_file}")
            continue

        height, width = img.shape[:2]

        # 对应标签文件
        label_file = os.path.splitext(img_file)[0] + '.txt'
        label_path = os.path.join(label_folder, label_file)

        if not os.path.exists(label_path):
            # 没有标签也保存原图
            output_path = os.path.join(output_folder, img_file)
            cv2.imwrite(output_path, img)
            continue

        with open(label_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()  # ★ 逐行读取，每行一个目标

        for line in lines:
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 7:  # 至少 class_id + 3个点(6个坐标值)
                continue

            cls_id = int(parts[0])
            coords = list(map(float, parts[1:]))  # ★ 只取当前行的坐标

            # 归一化坐标 → 像素坐标
            points = []
            for i in range(0, len(coords), 2):
                if i + 1 >= len(coords):
                    break
                x = coords[i] * width
                y = coords[i + 1] * height
                points.append([int(x), int(y)])

            if len(points) < 3:
                continue

            pts = np.array(points, np.int32).reshape((-1, 1, 2))
            color = COLORS[cls_id % len(COLORS)]

            # 绘制半透明填充掩码
            mask_img = img.copy()
            cv2.fillPoly(mask_img, [pts], color=color)
            img = cv2.addWeighted(mask_img, 0.4, img, 0.6, 0)

            # 绘制多边形边框
            cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)

            # 标注类别ID
            cx = int(np.mean([p[0] for p in points]))
            cy = int(np.mean([p[1] for p in points]))
            cv2.putText(img, f"cls:{cls_id}", (cx - 20, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        output_path = os.path.join(output_folder, img_file)
        cv2.imwrite(output_path, img)
        processed += 1

    print(f"✅ 处理完成！共处理 {processed} 张图片，结果保存在: {output_folder}")


if __name__ == "__main__":
    # ================= 配置 =================
    # 使用导出脚本生成的标准 YOLO-SEG 格式标签
    IMAGES_FOLDER = "113/images"
    LABELS_FOLDER = "113/labels"
    OUTPUT_FOLDER = "113/visualized_output"

    draw_yolo_segmentation(IMAGES_FOLDER, LABELS_FOLDER, OUTPUT_FOLDER)
