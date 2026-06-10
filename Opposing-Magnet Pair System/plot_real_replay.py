import os
import torch
import numpy as np

# ========== 服务器静默画图核心配置 ==========
import matplotlib
matplotlib.use('Agg')  # 强制静默后台绘图
import matplotlib.pyplot as plt
# ==========================================

import torch.nn.functional as F
from model import MagneticLSTMTracker

def load_and_preprocess_real_data(data_path, baseline_path, seq_len=5, scale_factor=1000.0):
    """
    读取真实硬件 txt 数据，扣除环境底噪，并切分为 LSTM 滑动窗口
    """
    print(f"[*] 正在加载真实硬件数据: {data_path}")
    data = np.loadtxt(data_path, delimiter=',')
    
    if data.ndim == 1:
        data = data.reshape(1, -1)
        
    if data.shape[1] != 75:
        raise ValueError(f"[错误] 数据列数不对！期望 75 列，实际有 {data.shape[1]} 列。")

    # 1. 扣除地磁底噪
    if baseline_path and os.path.exists(baseline_path):
        print(f"[*] 正在加载并扣除底噪文件: {baseline_path}")
        baseline_data = np.loadtxt(baseline_path, delimiter=',')
        if baseline_data.ndim > 1:
            baseline_data = np.mean(baseline_data, axis=0) 
        data = data - baseline_data
    else:
        print("[!] ⚠️ 警告：未提供底噪文件，解算可能会发生偏移！")

    # 2. 同步量纲
    data = data / scale_factor

    # 3. 切分 LSTM 时序滑动窗口
    num_frames = data.shape[0]
    valid_frames = num_frames - seq_len + 1
    
    if valid_frames <= 0:
        raise ValueError(f"[错误] 数据太短！")

    windows = np.zeros((valid_frames, seq_len, 75), dtype=np.float32)
    for i in range(valid_frames):
        windows[i] = data[i : i + seq_len]
    
    windows_tensor = torch.from_numpy(windows).view(valid_frames, seq_len, 3, 5, 5)
    return windows_tensor, valid_frames

def run_6dof_inference_and_export(data_path, baseline_path, model, device, seq_len=5):
    """
    执行 6-DoF 重放推理，导出 CSV 数据并绘制双层轨迹图
    """
    # 1. 数据预处理
    input_tensor, valid_frames = load_and_preprocess_real_data(data_path, baseline_path, seq_len, scale_factor=1000.0)
    input_tensor = input_tensor.to(device)
    cali_flag = torch.tensor([False]).to(device)

    # 2. 运行模型推理
    model.eval()
    with torch.no_grad():
        print("[*] 正在执行 6-DoF LSTM 时序全景解算...")
        pos_pred, ori_pred, _ = model((cali_flag, input_tensor))
        
        # 提取 3D 位置 (X, Y, Z)
        pos_numpy = pos_pred.cpu().numpy()
        pos_x = pos_numpy[:, 0]
        pos_y = pos_numpy[:, 1]
        pos_z = pos_numpy[:, 2]
        
        # ★ 核心护城河：姿态向量 L2 归一化 ★
        ori_pred[:, 0:2] = F.normalize(ori_pred[:, 0:2], p=2, dim=1) # Alpha 向量
        ori_pred[:, 2:4] = F.normalize(ori_pred[:, 2:4], p=2, dim=1) # Beta 向量
        ori_pred[:, 4:6] = F.normalize(ori_pred[:, 4:6], p=2, dim=1) # Gamma 向量
        
        ori_numpy = ori_pred.cpu().numpy()
        
        # 纯净解码：统一使用 arctan2
        alpha_deg = np.degrees(np.arctan2(ori_numpy[:, 0], ori_numpy[:, 1]))
        beta_deg  = np.degrees(np.arctan2(ori_numpy[:, 2], ori_numpy[:, 3]))
        gamma_deg = np.degrees(np.arctan2(ori_numpy[:, 4], ori_numpy[:, 5]))

    # ==========================================
    # 成果一：CSV 数据落盘
    # ==========================================
    frames_arr = np.arange(valid_frames).reshape(-1, 1)
    
    # 拼接成 Nx7 的矩阵: [Frame, X, Y, Z, Alpha, Beta, Gamma]
    csv_data = np.hstack((
        frames_arr, 
        pos_x.reshape(-1, 1), pos_y.reshape(-1, 1), pos_z.reshape(-1, 1),
        alpha_deg.reshape(-1, 1), beta_deg.reshape(-1, 1), gamma_deg.reshape(-1, 1)
    ))
    
    os.makedirs("./results/csv_data", exist_ok=True)
    csv_save_path = f"./results/csv_data/6DoF_{os.path.basename(data_path)[:-4]}.csv"
    
    # 保存为 CSV，添加清晰的表头
    np.savetxt(csv_save_path, csv_data, delimiter=",", fmt="%.3f",
               header="Frame,X(mm),Y(mm),Z(mm),Alpha(deg),Beta(deg),Gamma(deg)", comments="")
    print(f"✅ [成果 1] 6-DoF 原始数据已导出至: {csv_save_path}")

    # ==========================================
    # 成果二：方案 A 上下双层时序图绘制
    # ==========================================
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    # --- 上半图：3D 位置 (X, Y, Z) ---
    ax1.plot(pos_x, label='X Position', color='#d62728', linewidth=2)
    ax1.plot(pos_y, label='Y Position', color='#2ca02c', linewidth=2)
    ax1.plot(pos_z, label='Z Position', color='#1f77b4', linewidth=2)
    
    ax1.set_title(f'Sim-to-Real: 6-DoF Temporal Tracking\n(Data: {os.path.basename(data_path)})', 
                  fontsize=16, fontweight='bold')
    ax1.set_ylabel('Position (mm)', fontsize=12)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # --- 下半图：3D 姿态 (Alpha, Beta, Gamma) ---
    # ✅ Correct (Added 'r' before the strings)
    ax2.plot(alpha_deg, label=r'Alpha ($\alpha$)', color='#9467bd', linewidth=2, alpha=0.8)
    ax2.plot(beta_deg,  label=r'Beta ($\beta$)',  color='#8c564b', linewidth=2, alpha=0.8)
    ax2.plot(gamma_deg, label=r'Gamma ($\gamma$) [Ambiguity Target]', color='#ff7f0e', linewidth=3)
    
    # 盲区辅助线 (主要针对 Gamma)
    ax2.axhline(y=90, color='r', linestyle=':', alpha=0.5)
    ax2.axhline(y=-90, color='r', linestyle=':', alpha=0.5)
    ax2.axhline(y=180, color='gray', linestyle='--', alpha=0.5)
    ax2.axhline(y=-180, color='gray', linestyle='--', alpha=0.5)
    
    ax2.set_xlabel('Time Step (Frames)', fontsize=12)
    ax2.set_ylabel('Orientation (Degrees)', fontsize=12)
    ax2.set_ylim(-190, 190)
    ax2.set_yticks(np.arange(-180, 181, 45))
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 落盘保存图片
    os.makedirs("./results/plots", exist_ok=True)
    img_save_path = f"./results/plots/6DoF_view_{os.path.basename(data_path)[:-4]}.png"
    plt.savefig(img_save_path, dpi=300)
    plt.close()
    print(f"✅ [成果 2] 6-DoF 上下双层曲线图已保存至: {img_save_path}")


if __name__ == "__main__":
    # ===== 用户配置区 =====
    REAL_DATA_FILE = "/mnt/backup/Opposing-Magnet Pair System/data_2.txt"  
    BASELINE_FILE = "/mnt/backup/Opposing-Magnet Pair System/data_background.txt"
    MODEL_PATH = "/mnt/backup/Opposing-Magnet Pair System/results/opposing-magne_10mm/best_test_model.pt"
    
    SEQ_LEN = 5
    GPU_ID = "0"
    # =====================

    device = torch.device(f"cuda:{GPU_ID}" if torch.cuda.is_available() else "cpu")
    print(f"[*] 启动全景 6-DoF 实机重放脚本，使用设备: {device}")

    # 加载模型
    model = MagneticLSTMTracker(seq_len=SEQ_LEN, freeze_bn=False)
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"❌ 找不到模型权重: {MODEL_PATH}")
    
    try:
        from utils.layer_op import transfer_model
        model = transfer_model(MODEL_PATH, model, device)
    except Exception:
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    
    model.to(device)
    print("✅ 模型加载完毕！")

    # 运行解算并输出双成果
    run_6dof_inference_and_export(REAL_DATA_FILE, BASELINE_FILE, model, device, seq_len=SEQ_LEN)
    print("\n🎉 任务圆满完成！请前往 ./results/csv_data/ 和 ./results/plots/ 查收你的数据和图表。")