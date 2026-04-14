import os
import shutil

# ====== 修改这里 ======
root_dir = r"japan"       # 原始文件夹
output_dir = r"japan_output"      # 新的统一存放文件夹
# ======================

# 支持的图片格式
image_exts = [".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"]

# 创建输出文件夹
os.makedirs(output_dir, exist_ok=True)

for subfolder in os.listdir(root_dir):
    subfolder_path = os.path.join(root_dir, subfolder)

    if os.path.isdir(subfolder_path):
        for file in os.listdir(subfolder_path):
            file_path = os.path.join(subfolder_path, file)
            ext = os.path.splitext(file)[1].lower()

            # 只处理 json 和 图片
            if ext == ".json" or ext in image_exts:
                new_name = subfolder + ext
                new_path = os.path.join(output_dir, new_name)

                # 如果文件名重复，自动加编号
                counter = 1
                while os.path.exists(new_path):
                    new_name = f"{subfolder}_{counter}{ext}"
                    new_path = os.path.join(output_dir, new_name)
                    counter += 1

                shutil.copy2(file_path, new_path)

print("处理完成！")