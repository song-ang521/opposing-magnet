'''
基于双极奇异点正则化与 Sim-to-Real 物理保真度重构的 LSTM 训练数据生成器
核心亮点：5大纯净物理教案 / 万向节死锁彻底消除 / 硬件公差与饱和模拟
'''
import math
import numpy as np
import argparse
from scipy.spatial.transform import Rotation as R
from datetime import datetime
import os
from magnet_model import MagnetModel, OpposingMagnetPair

# 传感器坐标系 (保持真实的 50mm 间距，绝对不可篡改)
sensor_positions = np.array([
    [0.1005, 0.0996, 0.0017],[0.0507, 0.1000, 0.0011],[0.0014, 0.0995, 0.0008],[-0.0489, 0.0997, 0.0006],[-0.0990, 0.0991, 0.0008], 
    [0.1005, 0.0504, 0.0012],[0.0509, 0.0498, 0.0011],[0.0012, 0.0497, 0.0008],[-0.0489, 0.0494, 0.0007],[-0.0990, 0.0490, 0.0010], 
    [0.1007, 0.0005, 0.0011],[0.0509, -0.0000, 0.0010],[0.0012, -0.0001, 0.0009],[-0.0488, -0.0006, 0.0008],[-0.0990, -0.0009, 0.0011], 
    [0.1009, -0.0497, 0.0010],[0.0510, -0.0500, 0.0011],[0.0012, -0.0500, 0.0010],[-0.0488, -0.0505, 0.0009],[-0.0987, -0.0508, 0.0014], 
    [0.1010, -0.0999, 0.0012],[0.0511, -0.0999, 0.0014],[0.0012, -0.1001, 0.0011],[-0.0488, -0.1004, 0.0013],[-0.0985, -0.1006, 0.0019] 
])

def generate_smooth_trajectory(num_frames, traj_type="static", z_start=0.08):
    poses = np.zeros((num_frames, 6)) 
    
    # =================================================================
    # 第一层流水线：5 大教案场景轨迹生成 (附带中间层 % 360 防溢出)
    # =================================================================
    if traj_type == "static":
        # 1. 绝对死寂 (20%)：全空间范围随机姿态，400 帧死死锁定不产生任何漂移
        base_pose = np.array([
            np.random.uniform(-0.08, 0.08), 
            np.random.uniform(-0.08, 0.08), 
            z_start, 
            np.random.uniform(0, 360), 
            np.random.uniform(0, 180), # Beta 全范围覆盖，包含两极奇异点
            np.random.uniform(0, 360)
        ])
        for i in range(num_frames):
            poses[i] = base_pose.copy()

    elif traj_type == "upright_translation":
        # 2. 直立平移 (15%)：α=0, β=0。核心：γ 在集内固定，仅 X/Y 扫描全图
        curr_x = np.random.uniform(-0.05, 0.05)
        curr_y = np.random.uniform(-0.05, 0.05)
        vx = np.random.uniform(-0.003, 0.003)
        vy = np.random.uniform(-0.003, 0.003)
        # ⚠️ 根除过度拟合隐患：每集随机一个不变的偏航角
        gamma_fixed = np.random.uniform(0, 360) 

        for i in range(num_frames):
            curr_x += vx
            curr_y += vy
            if abs(curr_x) > 0.09: vx *= -1; curr_x += vx
            if abs(curr_y) > 0.09: vy *= -1; curr_y += vy

            poses[i, 0:3] = [curr_x, curr_y, z_start]
            poses[i, 3:6] = [0.0, 0.0, gamma_fixed]

    elif traj_type == "upright_rotation":
        # 3. 直立自转 (5%)：位置死锁。α=0, β=0。仅 γ 转满 360 度
        fixed_x = np.random.uniform(-0.06, 0.06)
        fixed_y = np.random.uniform(-0.06, 0.06)
        gamma_start = np.random.uniform(0, 360)
        for i in range(num_frames):
            poses[i, 0:3] = [fixed_x, fixed_y, z_start]
            poses[i, 3:5] = [0.0, 0.0]
            poses[i, 5] = (gamma_start + (i / num_frames) * 360.0) % 360

    elif traj_type == "safe_rotation":
        # 4. 安全角度回归 (20%)：位置死锁。β 限制在安全区，α/γ 剧烈旋转
        fixed_x = np.random.uniform(-0.06, 0.06)
        fixed_y = np.random.uniform(-0.06, 0.06)
        alpha_start = np.random.uniform(0, 360)
        gamma_start = np.random.uniform(0, 360)
        for i in range(num_frames):
            t = i / num_frames * 2 * np.pi 
            poses[i, 0:3] = [fixed_x, fixed_y, z_start]
            poses[i, 3] = (alpha_start + (i / num_frames) * 720.0) % 360  
            poses[i, 4] = 45.0 + 30.0 * math.sin(t * 2)  # [15, 75] 安全区
            poses[i, 5] = (gamma_start + (i / num_frames) * 1080.0) % 360 

    elif traj_type == "random_walk":
        # 5. 复合受限游走 (40%)：避开两极死区 [0, 5] 和 [175, 180]
        current_pose = np.array([0.0, 0.0, z_start, 
                                 np.random.uniform(0, 360), np.random.uniform(10, 80), np.random.uniform(0, 360)])
        velocity = np.array([0.001, -0.001, 0.0002, 1.0, -1.0, 3.0]) 
        
        for i in range(num_frames):
            velocity[:3] += np.random.normal(0, 0.0003, 3)  
            velocity[3:] += np.random.normal(0, 0.8, 3)     
            
            velocity[0:2] = np.clip(velocity[0:2], -0.005, 0.005) 
            velocity[2] = np.clip(velocity[2], -0.002, 0.002)     
            velocity[3:] = np.clip(velocity[3:], -8.0, 8.0)       
            
            current_pose += velocity
            
            current_pose[0] = np.clip(current_pose[0], -0.08, 0.08)  
            current_pose[1] = np.clip(current_pose[1], -0.08, 0.08)  
            current_pose[2] = np.clip(current_pose[2], 0.05, 0.15)   
            current_pose[3] = current_pose[3] % 360
            # ⚠️ 护栏：强制限制 Beta 在 5 ~ 175 度之间
            current_pose[4] = np.clip(current_pose[4], 5.0, 175.0)  
            current_pose[5] = current_pose[5] % 360                  
            
            poses[i] = current_pose.copy()

    # =================================================================
    # 第二层流水线：双极奇异点绝对正则化 (Vectorized)
    # =================================================================
    # 为了防止 360/0 交界，对 Beta 先取模
    beta_mod = poses[:, 4] % 360
    
    # 捕捉 0度 奇异点 (包含 359.5 ~ 0.5)
    mask_0_total = (np.abs(beta_mod) < 0.5) | (np.abs(beta_mod - 360) < 0.5)
    # 捕捉 180度 奇异点 (包含 179.5 ~ 180.5)
    mask_180 = np.abs(beta_mod - 180) < 0.5
    
    # 💥 正则化法则 1：直立死锁 (同向叠加)
    poses[mask_0_total, 5] = (poses[mask_0_total, 5] + poses[mask_0_total, 3]) % 360
    poses[mask_0_total, 3] = 0.0
    
    # 💥 正则化法则 2：倒立死锁 (反向叠加)
    poses[mask_180, 5] = (poses[mask_180, 5] - poses[mask_180, 3]) % 360
    poses[mask_180, 3] = 0.0

    # =================================================================
    # 第三层流水线：数值映射至 [-180, 180] 完美对齐 arctan2 输出
    # =================================================================
    poses[:, 3:6] = ((poses[:, 3:6] + 180) % 360) - 180

    # =================================================================
    # 第四层流水线：注入物理传感器的高频电噪声
    # =================================================================
    poses[:, 0:3] += np.random.normal(0, 0.0001, (num_frames, 3)) 
    poses[:, 3:6] += np.random.normal(0, 0.1, (num_frames, 3))    
            
    return poses

def arg_config(): 
    parser = argparse.ArgumentParser(description='LSTM Magnetic data generation for Opposing Magnet Pairs')
    parser.add_argument('--status', type=str, default="train", help='train or test') 
    parser.add_argument('--dataset_dir', type=str, 
                        default="/mnt/backup/Opposing-Magnet Pair System/dataset", help='save dir') 
    return parser.parse_args() 

if __name__ == '__main__': 
    print("Hello, Python - 启动究极物理重构版 LSTM 数据生成器") 
    
    t_start = datetime.now() 
    config = arg_config() 
    os.makedirs(config.dataset_dir, exist_ok=True) 
    
    if config.status == "train": 
        print("status: train") 
        z_range = np.array([50, 150]) * 1e-3  
        num_episodes = 5000 
    elif config.status == "test":
        print("status: test") 
        z_range = np.array([50, 150]) * 1e-3 
        num_episodes = 100  
    else: 
        print("不支持的 status") 
        exit() 

    # 1. 基础物理参数严格锁定
    r = 5 * 10**-3         
    h = 10 * 10**-3        
    M_true = 950000        
    frames_per_episode = 400 

    # [Sim-to-Real] 全局测试集硬件绑定：模拟一块带有特定制造公差的实体 PCB 板
    if config.status == "test":
        test_gain_matrix = np.random.uniform(0.97, 1.03, 75)

    for ep in range(num_episodes): 
        z_start = np.random.uniform(z_range[0], z_range[1]) 
        
        # 💥 5 大教案场景概率分配
        traj_type = np.random.choice(
                ["static", "upright_translation", "upright_rotation", "safe_rotation", "random_walk"], 
                p=[0.20, 0.15, 0.05, 0.20, 0.40] 
            )
        
        M_temp = M_true * np.random.uniform(0.98, 1.02) 
        magnet1 = MagnetModel(radius=r, height=h, M=M_temp) 
        magnet2 = MagnetModel(radius=r, height=h, M=M_temp) 
        magnet_pair = OpposingMagnetPair(magnet1, magnet2) 

        # 计算理论环境全磁通量系数，存入网络属性中
        Bt = (4 * np.pi * 10**-7 * magnet1.mu_r * M_temp / (4 * np.pi)) * (math.pi * r**2 * h)

        poses_real = generate_smooth_trajectory(frames_per_episode, traj_type, z_start) 
        
        episode_sensor_data = np.zeros((frames_per_episode, 82), dtype=np.float32)
        
        # [Sim-to-Real] 训练集 Domain Randomization：每集强制更换一块 PCB 模拟板
        if config.status == "train":
            gain_matrix = np.random.uniform(0.97, 1.03, 75)
        else:
            gain_matrix = test_gain_matrix

        for i in range(frames_per_episode): 
            pos_vec = poses_real[i, 0:3] 
            ori_vec = poses_real[i, 3:6] 
            
            clean_field = magnet_pair.compute_total_field(np.append(pos_vec, ori_vec), sensor_positions) 
            
            # -------------------------------------------------------------
            # [Sim-to-Real] 物理信号链仿真核心区 (严格遵守物理顺序)
            # -------------------------------------------------------------
            # 1. Tesla 转 uT
            iframe_sensor_data = clean_field.flatten() * 1e6 
            # 2. 传感器量程饱和限幅 (Hardware Saturation Clipping)
            iframe_sensor_data = np.clip(iframe_sensor_data, -1250.0, 1250.0)
            # 3. 乘入各个 ADC 转换通道的物理增益制造误差 (Gain Error)
            iframe_sensor_data *= gain_matrix
            # -------------------------------------------------------------
            
            magnet_pose = np.append(pos_vec * 1e3, ori_vec)  
            magnet_prop = np.append(magnet_pose, Bt * 1e8) 
            
            episode_sensor_data[i, :] = np.append(iframe_sensor_data, magnet_prop)
            
        file_name = f"{config.status}_z_{int(z_start*1e3)}mm_ep{ep:03d}.npy" 
        path_name = os.path.join(config.dataset_dir, file_name) 
        
        np.save(path_name, episode_sensor_data) 
        
        if (ep + 1) % 10 == 0: 
            print(f"已生成 {ep + 1}/{num_episodes} 组时序轨迹, 当前教案: {traj_type}")
            
    t_end = datetime.now() 
    print(f"\n✅ 数据集生成完毕！总耗时: {t_end - t_start}") 
    print(f"数据存放路径: {config.dataset_dir}")