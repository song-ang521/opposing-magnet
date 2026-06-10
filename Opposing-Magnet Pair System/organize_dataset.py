import os
import shutil

def organize_by_z_height():
    # 你的数据集所在的主目录
    dataset_dir = "/mnt/backup/Opposing-Magnet Pair System/dataset"
    
    if not os.path.exists(dataset_dir):
        print(f"❌ 找不到目录: {dataset_dir}")
        return

    print("🚀 开始整理数据集...")
    
    moved_count = 0
    # 遍历 dataset 目录下的所有文件
    for filename in os.listdir(dataset_dir):
        # 我们只处理 .npy 文件
        if filename.endswith(".npy"):
            try:
                # 文件名示例: train_z_107mm_ep009.npy
                # 1. 提取 Z 轴高度数字 (比如 107)
                z_str = filename.split('_z_')[1].split('mm')[0]
                z_val = int(z_str)
                
                # 2. 计算它属于哪个 10mm 区间
                # 比如: 107 // 10 * 10 = 100，所以区间是 100_110mm
                lower_bound = (z_val // 10) * 10
                upper_bound = lower_bound + 10
                
                # 3. 构造子文件夹名称和路径
                subfolder_name = f"{lower_bound}_{upper_bound}mm"
                subfolder_path = os.path.join(dataset_dir, subfolder_name)
                
                # 4. 如果子文件夹不存在，就创建它
                os.makedirs(subfolder_path, exist_ok=True)
                
                # 5. 把文件移动到对应的子文件夹里
                src_path = os.path.join(dataset_dir, filename)
                dst_path = os.path.join(subfolder_path, filename)
                
                shutil.move(src_path, dst_path)
                moved_count += 1
                
            except IndexError:
                # 如果有其他不符合命名规范的 .npy 文件，就跳过不处理
                print(f"⚠️ 跳过无法解析高度的文件: {filename}")
                continue

    print(f"✅ 整理完毕！成功将 {moved_count} 个文件分类到不同的高度子文件夹中。")

if __name__ == '__main__':
    organize_by_z_height()