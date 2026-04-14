import json
import os
from pathlib import Path
import shutil
from PIL import Image
import numpy as np

def find_image_for_json(label_file, img_dir, image_path_from_json):
    """
    优先使用json里的imagePath
    如果找不到，则在json同目录下寻找同名图片
    """
    # 1️⃣ 先按 json 内 imagePath 查找
    if image_path_from_json:
        img_path = Path(img_dir) / image_path_from_json
        if img_path.exists():
            return img_path

    # 2️⃣ 若找不到，则查找与json同名图片
    json_stem = label_file.stem
    search_dir = label_file.parent

    possible_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']

    for ext in possible_exts:
        candidate = search_dir / f"{json_stem}{ext}"
        if candidate.exists():
            return candidate

    return None


def convert_to_yolo_seg(img_dir, label_dir, output_dir):
    output_path = Path(output_dir)
    images_dir = output_path / 'images' / 'train'
    labels_dir = output_path / 'labels' / 'train'
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    label_files = list(Path(label_dir).glob('*.json'))
    print(f"找到 {len(label_files)} 个标注文件")

    class_names = set()

    # 第一遍扫描类别
    for label_file in label_files:
        with open(label_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for shape in data.get('shapes', []):
                class_names.add(shape['label'])

    class_names = sorted(list(class_names))
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    print(f"检测到的类别: {class_names}")

    converted_count = 0

    for label_file in label_files:
        try:
            with open(label_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            image_path_from_json = data.get('imagePath', None)

            # 🔥 使用新的查找逻辑
            img_path = find_image_for_json(label_file, img_dir, image_path_from_json)

            if img_path is None:
                print(f"警告: 找不到对应图片 -> {label_file.name}")
                continue

            # 读取图片
            with Image.open(img_path) as img:
                img_width, img_height = img.size
                if img.mode != 'RGB':
                    img = img.convert('RGB')

                jpg_name = img_path.stem + '.jpg'
                jpg_path = images_dir / jpg_name
                img.save(jpg_path, 'JPEG', quality=95)

            txt_name = img_path.stem + '.txt'
            txt_path = labels_dir / txt_name

            yolo_annotations = []

            for shape in data.get('shapes', []):
                if shape['shape_type'] != 'polygon':
                    continue

                label = shape['label']
                class_idx = class_to_idx[label]
                points = shape['points']

                normalized_points = []
                for x, y in points:
                    norm_x = max(0, min(1, x / img_width))
                    norm_y = max(0, min(1, y / img_height))
                    normalized_points.extend([norm_x, norm_y])

                yolo_line = f"{class_idx} " + " ".join(f"{c:.6f}" for c in normalized_points)
                yolo_annotations.append(yolo_line)

            with open(txt_path, 'w') as f:
                f.write('\n'.join(yolo_annotations))

            converted_count += 1

        except Exception as e:
            print(f"处理文件 {label_file} 时出错: {e}")
            continue

    # 生成 yaml
    yaml_content = f"""# YOLOv8 分割数据集配置文件
path: {output_path.absolute()}
train: images/train
val: images/train

names:
"""
    for idx, name in enumerate(class_names):
        yaml_content += f"  {idx}: {name}\n"

    yaml_path = output_path / 'data.yaml'
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)

    print("\n转换完成!")
    print(f"成功转换 {converted_count} 个文件")
    print(f"输出目录: {output_path.absolute()}")
    print(f"配置文件: {yaml_path.absolute()}")

    print("\n类别映射:")
    for name, idx in class_to_idx.items():
        print(f"  {idx}: {name}")


if __name__ == '__main__':
    img_dir = './zhu'
    label_dir = './zhu'
    output_dir = './zhu_yolo_seg_dataset1'

    convert_to_yolo_seg(img_dir, label_dir, output_dir)