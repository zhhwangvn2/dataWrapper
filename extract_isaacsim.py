import os
import shutil

# 原始数据目录
src_root = "japan"

# 目标目录
dst_img = "japan/img"
dst_mask = "japan/mask"

# 创建目标目录
os.makedirs(dst_img, exist_ok=True)
os.makedirs(dst_mask, exist_ok=True)

# 遍历 batch 文件夹
for batch in os.listdir(src_root):
    batch_path = os.path.join(src_root, batch)

    if not os.path.isdir(batch_path):
        continue

    # 提取时间戳
    # batch_20260306_183501 -> 20260306_183501
    batch_time = batch.replace("batch_", "")

    # 遍历 frame 文件夹
    for frame in os.listdir(batch_path):
        frame_path = os.path.join(batch_path, frame)

        if not os.path.isdir(frame_path):
            continue

        # frame_000000 -> 000000
        frame_id = frame.replace("frame_", "")

        rgb_path = os.path.join(frame_path, "rgb.png")
        mask_path = os.path.join(frame_path, "pallet_mask.png")

        new_name = f"{batch_time}_{frame_id}.png"

        # 复制 rgb
        if os.path.exists(rgb_path):
            shutil.copy(
                rgb_path,
                os.path.join(dst_img, new_name)
            )

        # 复制 mask
        if os.path.exists(mask_path):
            shutil.copy(
                mask_path,
                os.path.join(dst_mask, new_name)
            )

print("Done!")