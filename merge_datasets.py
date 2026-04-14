import shutil
from pathlib import Path
import yaml


def copy_with_unique_name(src_img, src_label, dst_img_dir, dst_label_dir, prefix, index):
    """
    复制图片和标签，并生成全局唯一文件名
    """
    img_ext = src_img.suffix
    new_stem = f"{prefix}_{index:06d}"

    dst_img = dst_img_dir / f"{new_stem}{img_ext}"
    shutil.copy2(src_img, dst_img)

    if src_label and src_label.exists():
        dst_label = dst_label_dir / f"{new_stem}.txt"
        shutil.copy2(src_label, dst_label)
        return True
    return False


def merge_yolo_datasets(dataset1_path, dataset2_path, output_path):
    """
    合并两个 YOLOv8 分割数据集（解决文件重名问题）
    """
    dataset1 = Path(dataset1_path)
    dataset2 = Path(dataset2_path)
    output = Path(output_path)

    # 输出目录
    output_images_train = output / 'images' / 'train'
    output_images_val = output / 'images' / 'val'
    output_labels_train = output / 'labels' / 'train'
    output_labels_val = output / 'labels' / 'val'

    for d in [
        output_images_train,
        output_images_val,
        output_labels_train,
        output_labels_val
    ]:
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("开始合并 YOLO 分割数据集")
    print("=" * 60)
    print(f"数据集1: {dataset1}")
    print(f"数据集2: {dataset2}")
    print(f"输出路径: {output}\n")

    stats = {
        'train_images': 0,
        'train_labels': 0,
        'val_images': 0,
        'val_labels': 0
    }

    # =======================
    # 处理数据集 1（原样复制）
    # =======================
    print("处理数据集1...")

    for split in ['train', 'val']:
        img_dir = dataset1 / 'images' / split
        lbl_dir = dataset1 / 'labels' / split

        out_img_dir = output / 'images' / split
        out_lbl_dir = output / 'labels' / split

        if img_dir.exists():
            for img in img_dir.glob('*'):
                if img.is_file():
                    shutil.copy2(img, out_img_dir / img.name)
                    stats[f'{split}_images'] += 1

        if lbl_dir.exists():
            for lbl in lbl_dir.glob('*.txt'):
                shutil.copy2(lbl, out_lbl_dir / lbl.name)
                stats[f'{split}_labels'] += 1

        print(f"  {split} 图片: {stats[f'{split}_images']}")
        print(f"  {split} 标签: {stats[f'{split}_labels']}")

    # =======================
    # 处理数据集 2（统一重命名）
    # =======================
    print("\n处理数据集2（统一重命名防冲突）...")

    dataset2_train_images = dataset2 / 'images' / 'train'
    dataset2_train_labels = dataset2 / 'labels' / 'train'

    added_images = 0
    added_labels = 0
    global_index = stats['train_images']  # 保证全局唯一

    if dataset2_train_images.exists():
        for img_file in dataset2_train_images.glob('*'):
            if not img_file.is_file():
                continue

            label_file = dataset2_train_labels / f"{img_file.stem}.txt"

            has_label = copy_with_unique_name(
                src_img=img_file,
                src_label=label_file,
                dst_img_dir=output_images_train,
                dst_label_dir=output_labels_train,
                prefix="ds2",
                index=global_index
            )

            added_images += 1
            if has_label:
                added_labels += 1

            global_index += 1

    stats['train_images'] += added_images
    stats['train_labels'] += added_labels

    print(f"  新增训练图片: {added_images}")
    print(f"  新增训练标签: {added_labels}")

    # =======================
    # 合并 data.yaml 类别
    # =======================
    print("\n合并类别信息...")

    class_names = set()

    for yaml_path in [dataset1 / 'data.yaml', dataset2 / 'data.yaml']:
        if yaml_path.exists():
            with open(yaml_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                if 'names' in data:
                    if isinstance(data['names'], list):
                        class_names.update(data['names'])
                    elif isinstance(data['names'], dict):
                        class_names.update(data['names'].values())

    class_names = sorted(class_names)

    yaml_output = output / 'data.yaml'
    with open(yaml_output, 'w', encoding='utf-8') as f:
        f.write(
            f"""# 合并后的 YOLOv8 分割数据集
path: {output.absolute()}
train: images/train
val: images/val

nc: {len(class_names)}

names:
"""
        )
        for name in class_names:
            f.write(f"  - {name}\n")

    # =======================
    # 输出统计
    # =======================
    print("\n" + "=" * 60)
    print("合并完成 ✅")
    print("=" * 60)
    print(f"训练图片总数: {stats['train_images']}")
    print(f"训练标签总数: {stats['train_labels']}")
    print(f"验证图片总数: {stats['val_images']}")
    print(f"验证标签总数: {stats['val_labels']}")
    print(f"\n类别数量: {len(class_names)}")
    print(f"类别列表: {', '.join(class_names)}")
    print(f"\n生成配置文件: {yaml_output}")
    print("\n训练命令示例:")
    print(f"yolo segment train data={yaml_output} model=yolov8n-seg.pt epochs=100")


if __name__ == '__main__':
    dataset1 = './merged_dataset_0228'
    dataset2 = './113'
    output = './merged_dataset_0402_113'

    merge_yolo_datasets(dataset1, dataset2, output)
