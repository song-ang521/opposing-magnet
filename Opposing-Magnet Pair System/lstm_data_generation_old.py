'''
基于 annular_data_generation.py 规范重构的 LSTM 时序训练数据生成器
使用相同的传感器坐标、放缩比例和 .npy 保存格式
'''
import math
import numpy as np
import argparse
from scipy.spatial.transform import Rotation as R# 导入旋转工具（虽然本文件未直接使用，但通常用于姿态处理）
from datetime import datetime
import os
from magnet_model import MagnetModel, OpposingMagnetPair # 从本地文件导入之前定义的磁铁物理模型类



sensor_positions = np.array([ # 定义一个包含25个传感器三维坐标的 NumPy 数组 (单位: 米)
    [0.1005, 0.0996, 0.0017],[0.0507, 0.1000, 0.0011],[0.0014, 0.0995, 0.0008],[-0.0489, 0.0997, 0.0006],[-0.0990, 0.0991, 0.0008], # 第一行传感器坐标
    [0.1005, 0.0504, 0.0012],[0.0509, 0.0498, 0.0011],[0.0012, 0.0497, 0.0008],[-0.0489, 0.0494, 0.0007],[-0.0990, 0.0490, 0.0010], # 第二行传感器坐标
    [0.1007, 0.0005, 0.0011],[0.0509, -0.0000, 0.0010],[0.0012, -0.0001, 0.0009],[-0.0488, -0.0006, 0.0008],[-0.0990, -0.0009, 0.0011], # 第三行传感器坐标
    [0.1009, -0.0497, 0.0010],[0.0510, -0.0500, 0.0011],[0.0012, -0.0500, 0.0010],[-0.0488, -0.0505, 0.0009],[-0.0987, -0.0508, 0.0014], # 第四行传感器坐标
    [0.1010, -0.0999, 0.0012],[0.0511, -0.0999, 0.0014],[0.0012, -0.1001, 0.0011],[-0.0488, -0.1004, 0.0013],[-0.0985, -0.1006, 0.0019] # 第五行传感器坐标
])

def generate_smooth_trajectory(num_frames, traj_type="circle", z_start=0.08):
        """
        用连续的时间轨迹替代原来的网格遍历 (for z, for x...)
        包含四种模式：圆形 (circle)、直线 (line)、随机游走 (random_walk)、静态悬停 (static)
        单位：位置(米), 角度(度)
        """
        poses = np.zeros((num_frames, 6)) 
        
        if traj_type == "circle":
            radius = 0.04 
            for i in range(num_frames):
                t = i / num_frames * 2 * np.pi 
                poses[i, 0] = radius * math.cos(t) 
                poses[i, 1] = radius * math.sin(t) 
                poses[i, 2] = z_start + 0.005 * math.sin(t*3)  
                
                # 角度变化：强制 Gamma 角转动 360 度，跨越二义性盲区
                poses[i, 3] = 90.0 * math.sin(t) 
                poses[i, 4] = 89.0 * math.cos(t) 
                poses[i, 5] = (i / num_frames * 360.0) % 360 
                
        elif traj_type == "line":
            for i in range(num_frames):
                progress = i / num_frames 
                poses[i, 0] = -0.05 + progress * 0.10 
                poses[i, 1] = 0.02                    
                poses[i, 2] = z_start                 
                
                poses[i, 3] = 20.0 + progress * 40.0  
                poses[i, 4] = 30.0 - progress * 20.0  
                poses[i, 5] = (progress * 720.0) % 360 

        elif traj_type == "random_walk":
            # 【新增】无规则平滑游走：模拟人手的不规则拐弯、急刹车、加速
            current_pose = np.array([0.0, 0.0, z_start, 0.0, 0.0, 0.0])
            # 初始速度 (位置 m/frame, 角度 deg/frame)
            velocity = np.array([0.001, -0.001, 0.0002, 1.0, -1.0, 3.0]) 
            
            for i in range(num_frames):
                # 1. 累加随机加速度，使速度产生不可预测但平滑的变化 
                velocity[:3] += np.random.normal(0, 0.0003, 3)  # 平移加速度
                velocity[3:] += np.random.normal(0, 0.8, 3)     # 旋转加速度
                
                # 2. 限制最高速度，防止磁铁像子弹一样“飞”出传感器范围
                velocity[0:2] = np.clip(velocity[0:2], -0.005, 0.005) # XY 速度上限 (单帧最大移动5mm)
                velocity[2] = np.clip(velocity[2], -0.002, 0.002)     # Z向速度上限
                velocity[3:] = np.clip(velocity[3:], -8.0, 8.0)       # 角度变化率上限
                
                # 3. 速度积分得到当前位置
                current_pose += velocity
                
                # 4. 物理边界反弹约束 (把磁铁圈定在实验室追踪范围内)
                current_pose[0] = np.clip(current_pose[0], -0.08, 0.08)  # X 限定在 ±8cm
                current_pose[1] = np.clip(current_pose[1], -0.08, 0.08)  # Y 限定在 ±8cm
                current_pose[2] = np.clip(current_pose[2], 0.05, 0.15)   # Z 限定在 5~15cm
                current_pose[3] = np.clip(current_pose[3], -90.0, 90.0)  # Alpha 限制
                current_pose[4] = np.clip(current_pose[4], -89.0, 89.0)  # Beta 限制 (防死锁)
                current_pose[5] = current_pose[5] % 360                  # Gamma 保持自转
                
                poses[i] = current_pose.copy()

        elif traj_type == "static":
            # 【新增】极慢悬停：模拟手拿着磁铁尽量不动时的缓慢重心漂移
            base_pose = np.array([0.0, 0.0, z_start, 
                                  np.random.uniform(-45, 45), 
                                  np.random.uniform(-45, 45), 
                                  np.random.uniform(0, 360)])
            for i in range(num_frames):
                # 位置漂移：控制在 ±0.5 毫米以内
                drift_x = math.sin(i / 100.0) * 0.0005 
                drift_y = math.cos(i / 80.0) * 0.0005
                drift_z = math.sin(i / 120.0) * 0.0002 # Z轴人手一般比较稳，±0.2毫米
                
                # 角度漂移：控制在 ±1 度以内
                drift_alpha = math.sin(i / 50.0) * 1.0
                drift_beta = math.cos(i / 60.0) * 1.0
                drift_gamma = math.sin(i / 40.0) * 2.0
                
                poses[i] = base_pose + np.array([drift_x, drift_y, drift_z, drift_alpha, drift_beta, drift_gamma])
                poses[i, 5] = poses[i, 5] % 360
                
        # 统一添加环境高频底噪 (模拟传感器电子噪声和手部的极小高频颤抖)
        poses[:, 0:3] += np.random.normal(0, 0.0005, (num_frames, 3)) 
        poses[:, 3:6] += np.random.normal(0, 0.5, (num_frames, 3))    
                
        return poses

def arg_config(): # 定义解析命令行参数的函数
    parser = argparse.ArgumentParser(description='LSTM Magnetic data generation for Opposing Magnet Pairs')
    parser.add_argument('--status', type=str, default="train", help='train or test') 
    parser.add_argument('--dataset_dir', type=str, 
                        default="/mnt/backup/Opposing-Magnet Pair System/dataset", help='save dir') 
    return parser.parse_args() 

if __name__ == '__main__': 
    print("Hello, Python - 启动 LSTM 时序轨迹生成器") 
    
    t_start = datetime.now() # 记录程序开始时间
    config = arg_config() # 获取命令行配置参数
    os.makedirs(config.dataset_dir, exist_ok=True) 
    
    if config.status == "train": 
        print("status: train") 
        z_range = np.array([50, 150]) * 1e-3  # 训练集Z轴范围：50mm 到 150mm
        num_episodes = 5000 
    elif config.status == "test":
        print("status: test") 
        z_range = np.array([50, 150]) * 1e-3 
        num_episodes = 100  
    else: 
        print("不支持的 status") 
        exit() 

    # ==========================================
    # 1. 基础物理参数严格锁定
    # ==========================================
    r = 5 * 10**-3         # 圆柱半径 5mm 
    h = 10 * 10**-3        # 圆柱总高度 10mm (修复了之前 a*2=20mm 的 Bug)
    M_true = 950000        # 我们经过台架物理标定出的绝对真实充磁强度 (A/m)
    
    all_sensor_data = np.zeros((0, 82), dtype=np.float32) 
    frames_per_episode = 400 

   # 提前定义好每一帧的数据维度，避免在循环中不断 append
    frames_per_episode = 400 

    for ep in range(num_episodes): 
        z_start = np.random.uniform(z_range[0], z_range[1]) 
        
        traj_type = np.random.choice(
                ["circle", "line", "random_walk", "static"], 
                p=[0.35, 0.35, 0.20, 0.10]
            )
        
        M_temp = M_true * np.random.uniform(0.98, 1.02) 
        
        magnet1 = MagnetModel(radius=r, height=h, M=M_temp) 
        magnet2 = MagnetModel(radius=r, height=h, M=M_temp) 
        magnet_pair = OpposingMagnetPair(magnet1, magnet2) 

        Bt = (4 * np.pi * 10**-7 * magnet1.mu_r * M_temp / (4 * np.pi)) * (math.pi * r**2 * h)

        poses_real = generate_smooth_trajectory(frames_per_episode, traj_type, z_start) 
        
        # 【优化点 1】：在每一集开头，直接预先分配好一块 (400, 82) 的内存空间
        episode_sensor_data = np.zeros((frames_per_episode, 82), dtype=np.float32)
        
        for i in range(frames_per_episode): 
            pos_vec = poses_real[i, 0:3] 
            ori_vec = poses_real[i, 3:6] 
            
            clean_field = magnet_pair.compute_total_field(np.append(pos_vec, ori_vec), sensor_positions) 
            iframe_sensor_data = clean_field.flatten() * 1e6 
            
            magnet_pose = np.append(pos_vec * 1e3, ori_vec)  
            magnet_prop = np.append(magnet_pose, Bt * 1e8) 
            
            # 【优化点 2】：直接通过索引 [i] 赋值，不使用极慢的 np.append
            episode_sensor_data[i, :] = np.append(iframe_sensor_data, magnet_prop)
            
        # 保存轨迹数据
        file_name = f"{config.status}_z_{int(z_start*1e3)}mm_ep{ep:03d}.npy" 
        path_name = os.path.join(config.dataset_dir, file_name) 
        
        # 直接保存填满的矩阵
        np.save(path_name, episode_sensor_data) 
        
        if (ep + 1) % 10 == 0: 
            print(f"已生成 {ep + 1}/{num_episodes} 组时序轨迹, 当前 Z 高度: {z_start*1e3:.2f} mm")
    t_end = datetime.now() 
    print(f"\n✅ 数据集生成完毕！总耗时: {t_end - t_start}") 
    print(f"数据存放路径: {config.dataset_dir}")