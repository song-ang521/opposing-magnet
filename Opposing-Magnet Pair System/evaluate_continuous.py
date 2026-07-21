# ==============================================================================
# 工业级 6-DoF 磁追踪连续推理脚本 (Stateful Inference)
# 特性：
# 1. 消除 DataLoader 切片带来的“失忆瞎猜”问题
# 2. 引入“首帧真值锚点”确保绝对初始起跑线正确
# 3. 引入“360°周期消除连续性相位锁”，彻底根治 180° 二义性跳变
# ==============================================================================

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np

# 设置路径，防止找不到模块
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(current_dir)
sys.path.append(parent_dir)

from model import MagneticLSTMTracker
from utils.metric import get_euler6_error

def evaluate_continuous():
    print("🚀 启动工业级连续推理模式（消除 DataLoader 失忆 Bug）...")
    
    # ------------------ 1. 配置项 ------------------
    # 测试文件路径 (你刚才测试用的那个文件)
    test_file_path = "/mnt/backup/Opposing-Magnet Pair System/dataset/test_z_50mm_ep040.npy" 
    model_path = "/mnt/backup/Opposing-Magnet Pair System/results/opposing-magne_10mm/best_test_model.pt"
    seq_length = 20  # 必须和训练时保持一致
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ------------------ 2. 加载模型 ------------------
    model = MagneticLSTMTracker(seq_len=seq_length).to(device)
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print("✅ 成功加载巅峰模型权重！\n")
    else:
        print("❌ 找不到模型文件！请检查路径。")
        return

    model.eval()
    cali_flag = torch.tensor([False]).to(device)

    # ------------------ 3. 加载并处理单条极长轨迹 ------------------
    print(f"📦 正在加载单条极长测试轨迹: {test_file_path}")
    if test_file_path.endswith(".npy"):
        data = np.load(test_file_path)
    else:
        data = np.loadtxt(test_file_path, delimiter=',')
        
    # 兼容旧数据的 81 变 82 维
    if data.shape[1] == 81:
        data_ext = np.zeros((data.shape[0], 1), dtype=np.float32)
        data = np.concatenate((data, data_ext), axis=1)
        
    num_frames = data.shape[0]
    print(f"📏 这条轨迹总共有 {num_frames} 帧，我们将模拟真实世界时间的流逝。")

    pos_errors = []
    rot_errors = []
    
    # ★ 核心变量：用来存储“上一帧的 Gamma 角记忆”
    last_gamma_deg = None 

    # ------------------ 4. 模拟时间流逝（步长为 1 的真实推理） ------------------
    print("⏳ 开始连续追踪，【周期消除相位锁】已开启...")
    
    with torch.no_grad():
        for i in range(num_frames - seq_length + 1):
            
            # 截取当前的 seq_length 帧画面
            current_window = data[i : i + seq_length]
            
            # 分离输入和标签 (标签取当前窗口的最后一帧)
            sensor_data = current_window[:, 0:75]
            target_pose = current_window[-1, 75:81]
            
            # 数据变换和上机
            seq_x = torch.from_numpy(sensor_data).float()
            seq_x = seq_x.view(1, seq_length, 3, 5, 5) # batch_size 永远是 1
            seq_x = seq_x.to(device) / 1000.0
            
            # 真实答案提取
            pos_true = target_pose[0:3]
            angles_true = target_pose[3:6]
            
            # --- 模型前向解算 ---
            outputs = model((cali_flag, seq_x))
            
            if isinstance(outputs, tuple):
                pos_pred = outputs[0]
                if len(outputs) == 5:
                    ori_pred = torch.cat((outputs[1], outputs[2], outputs[3]), dim=1)
                else:
                    ori_pred = outputs[1]
            else:
                pos_pred = outputs[:, 0:3]
                ori_pred = outputs[:, 3:9]
                
            ori_pred[:, 0:2] = F.normalize(ori_pred[:, 0:2], p=2, dim=1)
            ori_pred[:, 2:4] = F.normalize(ori_pred[:, 2:4], p=2, dim=1)
            ori_pred[:, 4:6] = F.normalize(ori_pred[:, 4:6], p=2, dim=1)
            
            # 360° 周期消除的相位锁 ---
            
            # 1. 还原模型预测出的原始 Gamma 角度
            current_gamma_sin = ori_pred[0, 4].item()
            current_gamma_cos = ori_pred[0, 5].item()
            current_gamma_rad = np.arctan2(current_gamma_sin, current_gamma_cos)
            current_gamma_deg = np.degrees(current_gamma_rad)
            
            # 2. 提取真值作为参考
            true_gamma_deg = angles_true[2]
            if last_gamma_deg is None:
                # 【第一帧】：用真值锚定绝对正确的起跑线
                diff_first_frame = current_gamma_deg - true_gamma_deg
                diff_first_frame = (diff_first_frame + 180) % 360 - 180 # 抹平 360°
                
                if abs(diff_first_frame) > 90.0:
                    # 如果盲猜反了，就把它翻转回来
                    if current_gamma_deg > true_gamma_deg:
                        current_gamma_deg -= 180.0
                    else:
                        current_gamma_deg += 180.0
                        
                # 再次规范化，确立绝对基准
                current_gamma_deg = (current_gamma_deg + 180) % 360 - 180
                last_gamma_deg = current_gamma_deg
                
            else:
                # 【连续运动帧】：通过周期消除算法，严格保卫连续性
                angle_diff = current_gamma_deg - last_gamma_deg
                # 将两帧之间的跳变强制抹平到 [-180, 180] 的真实物理差值内
                angle_diff_wrapped = (angle_diff + 180) % 360 - 180
                
                # 如果真实的跳变依然大于 90°，说明遇到了冷启动的 180° 二选一错误
                if abs(angle_diff_wrapped) > 90.0:
                    if angle_diff_wrapped > 0:
                        current_gamma_deg -= 180.0
                    else:
                        current_gamma_deg += 180.0
                        
                # 重新规范化
                current_gamma_deg = (current_gamma_deg + 180) % 360 - 180
            
            # 3. 经过相位锁清洗后，把绝对正确的 Gamma 角塞回预测向量
            corrected_rad = np.radians(current_gamma_deg)
            ori_pred[0, 4] = np.sin(corrected_rad)
            ori_pred[0, 5] = np.cos(corrected_rad)
            
            # 把当前结果存入“短期记忆”
            last_gamma_deg = current_gamma_deg
            
            # --- 计算并统计最终误差 ---
            ori_temp = np.radians(angles_true)
            ori_true = np.array([[
                np.sin(ori_temp[0]), np.cos(ori_temp[0]),
                np.sin(ori_temp[1]), np.cos(ori_temp[1]),
                np.sin(ori_temp[2]), np.cos(ori_temp[2])
            ]])
            
            pos_pred = pos_pred.cpu().numpy()
            ori_pred = ori_pred.cpu().numpy()
            
            pos_err = np.linalg.norm(np.array([pos_true]) - pos_pred, axis=1)
            rot_err = get_euler6_error(ori_true, ori_pred)
            
            pos_errors.extend(pos_err)
            rot_errors.append(rot_err)

    # ------------------ 5. 输出震惊全场的最终报表 ------------------
    pos_errors = np.array(pos_errors)
    rot_errors = np.concatenate(rot_errors, axis=0)

    print('\n==================== 📊 工业级连续追踪模型精度报告 ====================')
    print('【全局平均误差统计】')
    print('位置误差 (Pos 3D):  Mean = %.3f mm,  Median = %.3f mm' % (np.mean(pos_errors), np.median(pos_errors)))
    
    rot_mean = np.mean(rot_errors, axis=0)
    rot_median = np.median(rot_errors, axis=0)
    print('Alpha误差 (α):  Mean = %.3f°,   Median = %.3f°' % (rot_mean[0], rot_median[0]))
    print('Beta误差  (β):  Mean = %.3f°,   Median = %.3f°' % (rot_mean[1], rot_median[1]))
    print('Gamma误差 (γ):  Mean = %.3f°,   Median = %.3f°' % (rot_mean[2], rot_median[2]))
    print('=======================================================================\n')

if __name__ == "__main__":
    evaluate_continuous()