import os
import glob
import torch
import numpy as np

# ========== 服务器静默画图核心配置 ==========
import matplotlib
matplotlib.use('Agg')  
import matplotlib.pyplot as plt
# ==========================================

import torch.nn.functional as F

# 导入你自己的模型
from model import MagneticLSTMTracker

def auto_hunt_target_episodes(dataset_dir, max_files_to_check=100):
    """
    自动在测试集中寻找包含 Gamma 角剧烈翻滚（比如跨越 ±90°）的“极品”轨迹
    """
    print(f"🔍 正在 '{dataset_dir}' 目录下自动寻猎带有剧烈翻滚的测试轨迹...")
    
    # 查找所有 test 开头的文件
    test_files = glob.glob(os.path.join(dataset_dir, "test_*.npy"))
    if not test_files:
        raise FileNotFoundError(f"❌ 在 {dataset_dir} 没有找到 test_*.npy 文件！")
    
    test_files.sort()
    target_files = []
    
    for file_path in test_files[:max_files_to_check]:
        data = np.load(file_path)
        # Gamma 角对应的真实数据通常在倒数第 2 列 (最后一列是 Bt)
        gamma_true = data[:, -2] 
        
        # 寻找剧烈变化: 如果 Gamma 的最大值和最小值之差很大，说明发生过翻滚
        gamma_range = np.max(gamma_true) - np.min(gamma_true)
        if gamma_range > 180:  
            target_files.append(file_path)
            
    print(f"🎯 寻猎完成！共找到 {len(target_files)} 个包含剧烈翻滚的测试片段。")
    return target_files

def prepare_lstm_windows(data_sensor, seq_len=5):
    """
    将一整段轨迹切分为 LSTM 所需的滑动窗口 (包含除以 1000.0 的量纲统一)
    """
    num_frames = data_sensor.shape[0]
    valid_frames = num_frames - seq_len + 1
    
    windows = np.zeros((valid_frames, seq_len, 75), dtype=np.float32)
    for i in range(valid_frames):
        windows[i] = data_sensor[i : i + seq_len]
    
    windows_tensor = torch.from_numpy(windows)
    windows_tensor = windows_tensor.view(valid_frames, seq_len, 3, 5, 5) / 1000.0
    
    return windows_tensor

def run_inference_and_plot(file_path, model, device, seq_len=5):
    """
    加载单条轨迹，运行静默推理，并保存 Gamma 角对比高清图片
    """
    print(f"\n🎬 正在分析极品轨迹: {os.path.basename(file_path)}")
    data = np.load(file_path)
    
    # 兼容 81/82 维
    if data.shape[1] == 81:
        data_ext = np.zeros((data.shape[0], 1), dtype=np.float32)
        data = np.concatenate((data, data_ext), axis=1)

    data_sensor = data[:, 0:75]
    data_prop = data[:, 75:] 
    
    # 1. 准备滑动窗口输入
    input_tensor = prepare_lstm_windows(data_sensor, seq_len).to(device)
    cali_flag = torch.tensor([False]).to(device)
    
    # 2. 对齐真实标签
    valid_frames = input_tensor.size(0)
    target_prop = data_prop[seq_len - 1 : seq_len - 1 + valid_frames]
    
    # 直接提取真实的 Gamma 角度（度），不经过任何 sin/cos 转换
    gamma_true_deg = target_prop[:, -2] 

    # 3. 运行模型静默推理
    model.eval()
    with torch.no_grad():
        pos_pred, ori_pred, _ = model((cali_flag, input_tensor))
        
        # ★ 核心护城河：对预测的姿态向量进行 L2 归一化 ★
        ori_pred[:, 4:6] = F.normalize(ori_pred[:, 4:6], p=2, dim=1)
        
        gamma_sin = ori_pred[:, 4].cpu().numpy()
        gamma_cos = ori_pred[:, 5].cpu().numpy()
        
        # ★ 纯净解码：直接 arctan2，绝对不再除以 2 ★
        gamma_pred_rad = np.arctan2(gamma_sin, gamma_cos)
        gamma_pred_deg = np.degrees(gamma_pred_rad)

    # 4. 纯后台静默绘图
    plt.figure(figsize=(12, 6))
    
    plt.plot(gamma_true_deg, label='Ground Truth (Simulator)', 
             color='#1f77b4', linewidth=3, alpha=0.8)
    
    plt.plot(gamma_pred_deg, label='LSTM Tracking Prediction', 
             color='#ff7f0e', linewidth=2, linestyle='--')
    
    plt.axhline(y=90, color='r', linestyle=':', alpha=0.5, label='Deadzone (+90°)')
    plt.axhline(y=-90, color='r', linestyle=':', alpha=0.5, label='Deadzone (-90°)')
    
    plt.title(f'Temporal 6-DoF Tracking Across Ambiguity Zone\n(File: {os.path.basename(file_path)})', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Time Step (Frames)', fontsize=12)
    plt.ylabel('Gamma Angle (Degrees)', fontsize=12)
    plt.ylim(-190, 190)
    plt.yticks(np.arange(-180, 181, 45))
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 直接落盘保存图片，严禁 plt.show()
    os.makedirs("./results/plots", exist_ok=True)
    save_path = f"./results/plots/trajectory_{os.path.basename(file_path)[:-4]}.png"
    plt.savefig(save_path, dpi=300)
    plt.close() # 释放内存
    print(f"✅ 高清曲线图已静默保存至: {save_path}")


if __name__ == "__main__":
    # ===== 用户配置区 (请核对路径) =====
    DATASET_DIR = "/mnt/backup/Opposing-Magnet Pair System/dataset"  
    MODEL_PATH = "/mnt/backup/Opposing-Magnet Pair System/results/opposing-magne_10mm/best_test_model.pt"
    SEQ_LEN = 5
    GPU_ID = "0"
    # =================================

    device = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")
    print(f"[*] 启动纯后台静默推理脚本，使用设备: {device}")

    # 1. 加载模型结构与权重
    model = MagneticLSTMTracker(seq_len=SEQ_LEN, freeze_bn=False)
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"❌ 找不到模型权重文件: {MODEL_PATH}")
    
    try:
        from utils.layer_op import transfer_model
        model = transfer_model(MODEL_PATH, model, device)
    except Exception as e:
        print(f"⚠️ transfer_model 加载失败 ({e})，尝试手动加载...")
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    model.to(device)
    print("✅ 巅峰模型加载完毕！")

    # 2. 自动寻猎测试集中的“翻滚”极品轨迹
    target_files = auto_hunt_target_episodes(DATASET_DIR)

    if not target_files:
        print("⚠️ 未找到跨越 180 度的剧烈翻滚轨迹，随便挑第一个文件画图...")
        all_test_files = glob.glob(os.path.join(DATASET_DIR, "test_*.npy"))
        if not all_test_files:
             raise FileNotFoundError(f"❌ 目录下没有测试文件！")
        all_test_files.sort()
        target_files = [all_test_files[0]]

    # 3. 挑出最完美的 2 个文件静默画图展示
    for file_path in target_files[:2]:
        run_inference_and_plot(file_path, model, device, seq_len=SEQ_LEN)
    
    print("\n🎉 全部推理验证执行完毕！请通过 SSH/SCP 下载 ./results/plots/ 下的图片查看。")