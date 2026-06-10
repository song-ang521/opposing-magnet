"""
对称对置圆柱磁铁对的磁偶极子模型 (Symmetric Opposing-Magnet Pair)
基于 Song 等人 2017 - IEEE Sensors Journal
"""

import numpy as np
from math import pi

class MagnetModel:
    def __init__(self, radius, height, M=1010000, mu_r=1.0997785406):
        """
        单个圆柱形磁铁的磁偶极子模型
        注：默认充磁强度 M 改为 1010000 (N52级别)，与你生成数据的参数保持一致
        """
        self.radius = radius          # 米 (m)
        self.height = height          # 米 (m)
        self.M = M                    # 充磁强度 (A/m)
        self.Vm = pi * radius**2 * height  # 磁铁体积
        self.mu_0 = 4 * pi * 1e-7  #计算真空磁导率
        self.mu_r = mu_r#计算相对磁导率
        
        # 磁矩 m = μᵣ · M · Vm (A·m²)
        self.magnetic_moment = self.mu_r * M * self.Vm
        # K = μ₀ · m / (4π) = μ₀ · μᵣ · M · Vm / (4π) (T·m³)
        self.K = self.mu_0 * self.magnetic_moment / (4 * pi)

    def compute_field_vectorized(self, magnet_pos, magnet_ori, sensor_pos):
        """
        向量化计算单个磁铁在多个传感器位置处产生的磁场
        """
        #将位置和角度展平成一维数组，然后与sensor_pos进行广播计算
        magnet_pos = np.asarray(magnet_pos, dtype=np.float64).flatten()
        magnet_ori = np.asarray(magnet_ori, dtype=np.float64).flatten()
        sensor_pos = np.asarray(sensor_pos, dtype=np.float64)

        # 确保 magnet_ori 为单位向量（数值稳定性）
        magnet_ori = magnet_ori / (np.linalg.norm(magnet_ori) + 1e-12)

        # dP = (x_i - a, y_i - b, z_i - c)
        dP = sensor_pos - magnet_pos  # (N, 3)

        # 计算距离
        # 对每一行内部的所有元素计算范数，也就是计算出每一个传感器距离磁铁的距离（根据欧几里得公式）
        R = np.linalg.norm(dP, axis=1, keepdims=True)  # (N, 1)

        # 避免除以 0 的情况（加上极小值 epsilon）
        R_safe = R + 1e-12
        R3 = R_safe**3
        R5 = R_safe**5

        # 向量点乘 H · P，并调整为列向量格式，方便后续进行矩阵广播运算
        #@ 运算符: 在 NumPy 中表示矩阵乘法或向量点积。点乘得到的是一个数
        # .reshape(-1, 1)：改变维度形状：将一维数组N变成二维数组(N, 1)
        HdP = (dP @ magnet_ori).reshape(-1, 1)  # (N, 1)

        # 偶极子模型公式计算，计算出每个传感器处产生的磁场向量
        B = self.K * (3 * HdP * dP / R5 - magnet_ori / R3)
        return B


class OpposingMagnetPair:
    """
    对称对置磁铁对系统 (两个大小相等、磁矩相反的圆柱形磁铁)

    坐标系几何定义：
        - Xt 轴：穿过两个磁铁中心的连线方向 (从 Magnet 1 指向 Magnet 2)
        - Yt 轴：Magnet2的磁矩方向 (Magnet 1 的磁矩则为 -Yt)
        - Zt 轴：Xt × Yt（右手定则）
    """ 

    def __init__(self, magnet1: MagnetModel, magnet2: MagnetModel):
        self.magnet1 = magnet1
        self.magnet2 = magnet2
        self.K1 = magnet1.K  
        self.K2 = magnet2.K  
        
        # 对于并排贴合的相同圆柱磁铁，其中心距离 D 等于两者半径之和
        self.D = magnet1.radius + magnet2.radius
    def pose_6d_to_magnets(self, pose_6d):
        """
        将目标整体的 6D 姿态解算为两个独立磁铁在全局坐标系下的位置和朝向。

        参数：
            pose_6d: (6,) [x, y, z, alpha, beta, gamma]
                    (x, y, z) 为整体中心点位置，单位：米
                    (alpha, beta, gamma) 为欧拉角，单位：度

        返回：
            pos1 (3,), ori1 (3,), pos2 (3,), ori2 (3,)
        """
        
        a, b, c = pose_6d[:3]
        alpha, beta, gamma = pose_6d[3:6]

        # 转换为弧度
        alpha_rad = np.deg2rad(alpha)
        beta_rad = np.deg2rad(beta)
        gamma_rad = np.deg2rad(gamma)

        # Yt：Magnet 2 磁矩的方向，标准的三维球坐标公式。Yt=(x,y,z) 表示磁矩方向的单位向量
        Yt = np.array([
            np.sin(beta_rad) * np.cos(alpha_rad),
            np.sin(beta_rad) * np.sin(alpha_rad),
            np.cos(beta_rad)
        ])
        # 确保 Yt 为单位向量（数值稳定性）
        Yt = Yt / (np.linalg.norm(Yt) + 1e-12)


        #直接使用欧拉角推导基准向量 Xt0
        Xt0 = np.array([
            np.cos(alpha_rad) * np.cos(beta_rad),
            np.sin(alpha_rad) * np.cos(beta_rad),
            -np.sin(beta_rad)
        ])
        Xt0 = Xt0 / (np.linalg.norm(Xt0) + 1e-12)
        k = Yt
        v = Xt0
        Xt = v * np.cos(gamma_rad) + np.cross(k, v) * np.sin(gamma_rad) + k * np.dot(k, v) * (1 - np.cos(gamma_rad))
        Xt = Xt / (np.linalg.norm(Xt) + 1e-12)

        # 计算两个磁铁各自的物理状态
        center = np.array([a, b, c])

        # 沿 Xt 轴将两个磁铁向两侧推开 D/2 的距离
        pos1 = center + (self.D / 2) * Xt
        pos2 = center - (self.D / 2) * Xt
        
        # 磁矩相互对置
        ori1 = -Yt
        ori2 = Yt

        # 检查位置单位是否合理：如果坐标绝对值普遍大于1，可能是以 mm 为单位输入（提示用户）
        if np.max(np.abs(center)) > 1.0:
            print("⚠️ pose_6d 中位置值绝对值>1，可能以 mm 为单位。请在调用前将 mm 转为 m。")

        return pos1, ori1, pos2, ori2

    def compute_total_field(self, pose_6d, sensor_pos):
        """
        计算给定 6D 姿态下，两个对称磁铁叠加后产生的总磁场。，先解析磁铁，再计算总磁场
        """
        pos1, ori1, pos2, ori2 = self.pose_6d_to_magnets(pose_6d)

        B1 = self.magnet1.compute_field_vectorized(pos1, ori1, sensor_pos)
        B2 = self.magnet2.compute_field_vectorized(pos2, ori2, sensor_pos)

        return B1 + B2

    def compute_total_field_from_magnets(self, pos1, ori1, pos2, ori2, sensor_pos):
        """
        根据已经解算好的单个磁铁位置和方向计算总磁场（供优化追踪算法底层调用）。
        """
        B1 = self.magnet1.compute_field_vectorized(pos1, ori1, sensor_pos)
        B2 = self.magnet2.compute_field_vectorized(pos2, ori2, sensor_pos)
        return B1 + B2