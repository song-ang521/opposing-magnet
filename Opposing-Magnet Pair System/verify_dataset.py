import numpy as np
import matplotlib.pyplot as plt
import os

def verify_dataset(file_path):
    print(f"🔍 正在质检数据文件: {file_path}")
    if not os.path.exists(file_path):
        print("❌ 文件不存在，请检查路径！")
        return

    # 1. 加载数据
    data = np.load(file_path)
    num_frames = data.shape[0]#(N, 82)
    print(f"✅ 成功加载！总帧数: {num_frames}, 特征维度: {data.shape[1]}")

    # 2. 解析特征
    sensor_data = data[:, 0:75] 
    center_sensor_Bx = sensor_data[:, 12*3 + 0]
    center_sensor_By = sensor_data[:, 12*3 + 1]
    center_sensor_Bz = sensor_data[:, 12*3 + 2]

    pos_x = data[:, 75]
    pos_y = data[:, 76]
    pos_z = data[:, 77]

    alpha = data[:, 78]
    beta = data[:, 79]
    gamma = data[:, 80]

    # 3. 绘制 3 组质检图
    fig, axs = plt.subplots(3, 1, figsize=(14, 12))
    time_axis = np.arange(num_frames)

    # --- 图 1：位置平移轨迹 ---
    axs[0].plot(time_axis, pos_x, label='X (mm)', linewidth=2)
    axs[0].plot(time_axis, pos_y, label='Y (mm)', linewidth=2)
    axs[0].plot(time_axis, pos_z, label='Z (mm)', linewidth=2, linestyle='--')
    axs[0].set_title('Spatial Trajectory (Position X, Y, Z)')
    axs[0].set_ylabel('Position (mm)')
    axs[0].legend(loc='upper right')
    axs[0].grid(True)

    # --- 图 2：姿态旋转轨迹 ---
    axs[1].plot(time_axis, alpha, label='Alpha (deg)')
    axs[1].plot(time_axis, beta, label='Beta (deg)')
    axs[1].plot(time_axis, gamma, label='Gamma (deg)', color='red', linewidth=2)
    axs[1].set_title('Angular Trajectory (Watch the Gamma spin & Alpha/Beta limits)')
    axs[1].set_ylabel('Angle (Degree)')
    axs[1].legend(loc='upper right')
    axs[1].grid(True)

    # --- 图 3：传感器磁场响应 ---
    axs[2].plot(time_axis, center_sensor_Bx, label='Bx (uT)')
    axs[2].plot(time_axis, center_sensor_By, label='By (uT)')
    axs[2].plot(time_axis, center_sensor_Bz, label='Bz (uT)')
    axs[2].set_title('Center Sensor Magnetic Field Response')
    axs[2].set_xlabel('Time Steps (Frames)')
    axs[2].set_ylabel('Magnetic Field (uT)')
    axs[2].legend(loc='upper right')
    axs[2].grid(True)

    plt.tight_layout()
    # 把图片保存在当前目录下，名字叫 check_plot.png
    plt.savefig("check_plot.png", dpi=300) 
    print("📸 图表已成功保存为 check_plot.png，请查看！")

if __name__ == "__main__":
   
    test_file = "/mnt/backup/Opposing-Magnet Pair System/dataset/test_z_79mm_ep019.npy" 
    verify_dataset(test_file)