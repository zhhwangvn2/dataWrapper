import os
import shutil

# 配置路径
root_dir = r"/home/visionnav/Documents/zhhwang/data_wrap/japan"  # 你的根目录
target_dir = r"/home/visionnav/Documents/zhhwang/data_wrap/japan1"  # 提取后存放的目标文件夹

# 创建目标文件夹（如果不存在）
os.makedirs(target_dir, exist_ok=True)

# 遍历根目录下的所有子文件夹
for folder_name in os.listdir(root_dir):
    folder_path = os.path.join(root_dir, folder_name)
    
    # 只处理文件夹，跳过文件
    if not os.path.isdir(folder_path):
        continue
    
    # 遍历当前子文件夹里的所有文件
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        
        # 只处理文件，跳过子文件夹
        if os.path.isfile(file_path):
            # 新文件名：子文件夹名_原文件名
            new_filename = f"{folder_name}_{filename}"
            new_file_path = os.path.join(target_dir, new_filename)
            
            # 复制文件到目标目录
            shutil.copy2(file_path, new_file_path)
            print(f"已复制: {file_path} -> {new_file_path}")

print("✅ 所有文件提取完成！")