import torch
from torch.utils.data import Dataset
from torchvision import transforms
import numpy as np
import os
import time

def get_statistics(data_sensor):
    sensor_data = data_sensor.ravel()
    data_mean = np.mean(sensor_data)
    data_std = np.std(sensor_data)

    return data_mean, data_std

def cubic_root(data_sensor):
    data_sensor = np.cbrt(data_sensor)
    return data_sensor
    # return data**(1/3)

def filter_saturation(data_sensor, threshold=1250):
    data_sensor1 = np.where(data_sensor<=threshold, data_sensor, threshold)
    data_sensor2 = np.where(data_sensor1>=-threshold, data_sensor1, -threshold)
    return data_sensor2



class MagneticDataset2D(Dataset):
    def __init__(self, dir_path, key_word, data_cali=False, resize=None, filter_satur=False) -> None:
        super().__init__()
        # 数据加载及预处理
        file_list = self.search(dir_path, key_word)
        file_list.sort()
        data_all = np.zeros((0, 82))        # 3 pos + 3 euler angle + 1 bt
        for file_name in file_list:
            # 1-compatible with .npy and txt files
            if file_name.endswith(".npy"):
                data = np.load(file_name)
            else:
                data = np.loadtxt(file_name, delimiter=',')

            # 2-compatible with 81 and 82 cols
            if data.shape[1] == 81:
                print("[Warning] extend col dim of data from 81 to 82")
                data_ext = np.zeros((data.shape[0], 1))
                data = np.append(data, data_ext, axis=1)
            elif data.shape[1] == 75:   # for interference
                print("[Warning] extend col dim of data from 75 to 82")
                data_ext = np.zeros((data.shape[0], 7))
                data = np.append(data, data_ext, axis=1)
            data_all = np.append(data_all, data, axis=0)
        print("data_all shape: ", data_all.shape)
        data_sensor = data_all[:, 0:75]# 提取前 75 维作为图像特征 (X)
        data_prop = data_all[:, 75:]    # 提取后 6+ 维作为回归标签 (Y)
        if filter_satur:
            data_sensor = filter_saturation(data_sensor)
        # 将 75 维特征转化为 3通道 5x5 的图像张量 
        data_sensor = data_sensor.reshape(-1, 5, 5, 3).transpose(0, 3, 1, 2)

        self.data_cali = torch.tensor(data_cali, dtype=torch.bool)
        if resize is None:
            self.resize = None
        else:
            self.resize = transforms.Resize(resize)     # for resnet inputs
        
        # 相关变量初始化
        self.len = data_all.shape[0]
        # self.len = 100
        self.data_sensor = torch.from_numpy(data_sensor).float()
        self.data_prop = torch.from_numpy(data_prop).float()     # pose+Bt -> property
        print("data_sensor shape", self.data_sensor.shape)
        print("*"*40)
        # time.sleep(2)
        # input("Press Enter to continue...")
    
    def __getitem__(self, index):
        if self.resize is None:
            return self.data_cali, self.data_sensor[index], self.data_prop[index]
        else:
            return self.data_cali, self.resize(self.data_sensor[index]), self.data_prop[index]

    def __len__(self):
        return self.len

    def search(self, dir, word):
        file_list = []
        for filename in os.listdir(dir):
            fp = os.path.join(dir, filename)
            if os.path.isfile(fp) and word in filename:
                file_list.append(fp)
            elif os.path.isdir(fp):
                # search(fp, word)
                print("Warning..., it has subdirectory in ", dir)
        return file_list


class MagneticDataset1D(Dataset):
    def __init__(self, dir_path, key_word) -> None:
        super().__init__()
        
        file_list = self.search(dir_path, key_word)
        file_list.sort()
        data_all = np.zeros((0, 82))
        for file_name in file_list:
            # 1-compatible with .npy and txt files
            if file_name.endswith(".npy"):
                data = np.load(file_name)
            else:
                data = np.loadtxt(file_name, delimiter=',')

            # 2-compatible with 81 and 82 cols
            if data.shape[1] == 81:
                print("[Warning] extend col dim of data from 81 to 82")
                data_ext = np.zeros((data.shape[0], 1))
                data = np.append(data, data_ext, axis=1)
            data_all = np.append(data_all, data, axis=0)
        print("data_all shape: ", data_all.shape)
        data_mean, data_std = get_statistics(data_all)
        print("data_mean=%.3f, data_std=%.3f" % (data_mean, data_std))
        data_sensor = data_all[:, 0:75]
        # data_sensor = (data_sensor - data_mean) / data_std

        # 相关变量初始化
        self.len = data_all.shape[0]
        # self.len = 400
        self.data_sensor = torch.from_numpy(data_sensor).float()
        self.data_pose = torch.from_numpy(data_all[:, 75:]).float()
        print("data_sensor shape", self.data_sensor.shape)
        print("*"*40)
        # input("Press Enter to continue...")
    
    def __getitem__(self, index):
        return self.data_sensor[index], self.data_pose[index]

    def __len__(self):
        return self.len

    def search(self, dir, word):
        file_list = []
        for filename in os.listdir(dir):
            fp = os.path.join(dir, filename)
            if os.path.isfile(fp) and word in filename:
                file_list.append(fp)
            elif os.path.isdir(fp):
                # search(fp, word)
                print("Warning..., it has subdirectory in ", dir)
        return file_list

class SimpleMagneticDataset(torch.utils.data.Dataset):
    """简化的数据集类，仅包含传感器数据"""
    def __init__(self, dir_path, key_word="data_sequ_271718"):
        super(SimpleMagneticDataset, self).__init__()
        self.data = []
        
        # 读取数据文件
        full_path = os.path.join(dir_path, f"{key_word}.txt")
        print(f"Loading data from: {full_path}")
        
        try:
            with open(full_path, 'r') as f:
                lines = f.readlines()
        except FileNotFoundError:
            print(f"错误: 文件 {full_path} 不存在!")
            return
            
        # 解析数据
        for line in lines:
            line = line.strip()
            if not line:  # 跳过空行
                continue
                
            # 使用逗号分隔
            values = line.split(',')
            # 转换为浮点数
            try:
                frame_values = [float(v.strip()) for v in values if v.strip()]
            except ValueError as e:
                print(f"警告: 行数据转换失败: {line[:50]}...")
                continue
            
            # 检查数据长度
            if len(frame_values) != 75:
                print(f"警告: 行数据长度不为75: {len(frame_values)}")
                continue
                
            # 重塑为 (3, 5, 5) 形状
            try:
                # 首先转换为 (25, 3) 
                sensor_data = np.array(frame_values).reshape(25, 3)
                
                # 重塑为3个5x5的网格
                channel1 = sensor_data[:, 0].reshape(5, 5)  # Bx分量（类似R通道）
                channel2 = sensor_data[:, 1].reshape(5, 5)  # By分量（类似G通道）
                channel3 = sensor_data[:, 2].reshape(5, 5)  # Bz分量（类似B通道）
                
                # 组合为 (3, 5, 5)
                sensor_3d = np.stack([channel1, channel2, channel3], axis=0)
                
                self.data.append(sensor_3d)
            except Exception as e:
                print(f"警告: 数据重塑失败: {e}")
        
        print(f"成功加载 {len(self.data)} 帧数据，每个样本形状: {self.data[0].shape if self.data else '无数据'}")
        
        if len(self.data) == 0:
            print(f"警告: 没有加载任何数据!")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        # 获取传感器数据 (3, 5, 5)
        sensor_data = self.data[idx]
        
        # 转换为torch张量
        sensor_tensor = torch.tensor(sensor_data, dtype=torch.float32)
        
        # 创建校准数据的占位符 (3, 5, 5)
        cali_tensor = torch.zeros_like(sensor_tensor)
        
        # 创建位姿标签的占位符 (7,)
        prop_tensor = torch.zeros(7, dtype=torch.float32)
        
        return cali_tensor, sensor_tensor, prop_tensor


class MagneticLSTMDataset(Dataset):
    """
    专为 LSTM 时序网络设计的数据集加载器 (滑动窗口机制)，引入时间代码
    """

    def __init__(self, dir_path, key_word, seq_len=5, filter_satur=False):
        super().__init__()
        self.seq_len = seq_len  # 滑动窗口的长度 (比如连续看 5 帧)

        # 1. 查找并加载文件
        file_list = self.search(dir_path, key_word)
        file_list.sort()
        
        # --- 👇 核心修改开始：极速加载优化 👇 ---
        data_list = []  # 建立一个空袋子，只存指针，速度极快
        print(f"🚀 找到 {len(file_list)} 个 '{key_word}' 数据文件，正在快速加载...")

        for file_name in file_list:
            if file_name.endswith(".npy"):
                data = np.load(file_name)
            else:
                data = np.loadtxt(file_name, delimiter=',')

            # 兼容旧数据的 81 维变 82 维
            if data.shape[1] == 81:
                data_ext = np.zeros((data.shape[0], 1), dtype=np.float32)
                data = np.concatenate((data, data_ext), axis=1) # 换成高效的 concatenate
            
            data_list.append(data)  # 将当前文件的数据直接扔进袋子

        # 安全校验：防止文件夹里什么都没有导致后面报错
        if len(data_list) == 0:
            raise ValueError(f"❌ 在 {dir_path} 目录下没有找到包含 '{key_word}' 的数据文件！")

        print("📦 所有文件读取完毕，正在进行内存一次性拼接...")
        data_all = np.concatenate(data_list, axis=0)  # 终极合并，只分配一次内存
        # --- 👆 核心修改结束 👆 ---

        print(f"✅ 载入原始时序数据形状: {data_all.shape}")

        # 2. 划分特征(X)和标签(Y)
        data_sensor = data_all[:, 0:75]
        data_pose = data_all[:, 75:81]  # 只取前6维作为 6D 位姿

        if filter_satur:
            data_sensor = filter_saturation(data_sensor)

        self.data_sensor = torch.from_numpy(data_sensor).float()
        self.data_pose = torch.from_numpy(data_pose).float()

        # 3. 关键改变：数据集的长度变短了 (因为要留出窗口长度)
        self.len = data_all.shape[0] - self.seq_len + 1
        print(f"📏 滑动窗口切分后，可用样本数: {self.len}, 窗口长度: {self.seq_len}")
        print("*" * 40)

    def __getitem__(self, index):
        # 取出连续的 seq_len 帧作为输入 X
        # 形状: (seq_len, 75)
        sequence_x = self.data_sensor[index: index + self.seq_len]

        # 取出这连续几帧中的【最后一帧】的位姿作为标签 Y
        # 形状: (6,)
        target_y = self.data_pose[index + self.seq_len - 1]

        return sequence_x, target_y

    def __len__(self):
        return self.len

    def search(self, dir, word):
        file_list = []
        for filename in os.listdir(dir):
            fp = os.path.join(dir, filename)
            if os.path.isfile(fp) and word in filename:
                file_list.append(fp)
        return file_list

if __name__ == "__main__":
    a = np.random.randint(-5, 5, (5, 5))
    print(a)

    b = filter_saturation(a, threshold=3)
    print(b)
