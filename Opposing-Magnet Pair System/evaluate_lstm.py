# 为了兼容你的终端显示习惯，所有注释均采用详尽的逐行解释
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader

# 1. 路径环境配置：将当前目录和上一级目录加入系统路径，防止找不到本地的其他 Python 模块
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(current_dir)
sys.path.append(parent_dir)

# 2. 导入自定义模块
from data_loader import MagneticLSTMDataset
from model import MagneticLSTMTracker
from utils.metric import get_euler6_error # 导入你熟悉的 6D 角度误差计算工具

def evaluate_lstm_model():
    # ------------------ 第一步：路径和测试集配置 ------------------
    dataset_dir = "/mnt/backup/Opposing-Magnet Pair System/dataset"
    seq_length = 20  # 定义滑动窗口的长度（需与训练时保持绝对一致）
    model_path = "/mnt/backup/Opposing-Magnet Pair System/results/opposing-magne_10mm/best_test_model.pt"

    print("🚀 正在加载测试集（滑动窗口时序模式）...")
    # 实例化测试集，调用最新优化过的、极速加载的 __init__ 函数
    test_dataset = MagneticLSTMDataset(dir_path=dataset_dir, key_word="test", seq_len=seq_length)
    # 创建 DataLoader 进行批量加载，此处设置 num_workers 提升读取速度
    test_loader = DataLoader(dataset=test_dataset, batch_size=512, shuffle=False, num_workers=4)

    # ------------------ 第二步：初始化网络并加载模型权重 ------------------
    # 自动检测服务器是否有可用的 GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 【修复 1】：完美适配你的 MagneticLSTMTracker，使用无参初始化
    model = MagneticLSTMTracker(seq_len=seq_length).to(device)

    # 检查模型权重文件是否存在
    if os.path.exists(model_path):
        # 先将整个“全家桶”（checkpoint）加载到内存或显存中
        checkpoint = torch.load(model_path, map_location=device)
        
        # 【修复 2】：精准提取纯净的模型权重。如果字典里有 model_state_dict，就只读取它
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            # 兼容老版本，防止你的 pt 文件只是单纯的 state_dict
            model.load_state_dict(checkpoint)
        print(f"\n✅ 成功读取巅峰时序模型权重: {model_path}\n")
    else:
        print(f"❌ 未找到模型权重文件: {model_path}，请确认路径！")
        sys.exit()

    # ------------------ 第三步：执行模型推理与误差计算 ------------------
    # 创建空列表，用于高速收集每一个批次算出来的误差结果
    pos_errors = []
    rot_errors = []
    z_true_list = []

    # 开启模型的评估模式（这会关闭 Dropout 和 BatchNorm 的动态更新，保证测试准确）
    model.eval()
    print("🔮 正在通过显卡进行全量数据解算...")
    cali_flag = torch.tensor([False]).to(device)
    
    # 使用 no_grad() 关闭梯度计算，大幅节省显存并提升推理速度
    with torch.no_grad():
        for seq_x, target_y in test_loader:
            # 将时序输入数据移动到 GPU 上
            seq_x = seq_x.to(device)

            # 【核心修复】：将平铺的 75 维传感器数据，还原为 (通道3, 高5, 宽5) 的物理阵列矩阵
            batch_size = seq_x.size(0)
            seq_len = seq_x.size(1)
            seq_x = seq_x.view(batch_size, seq_len, 3, 5, 5)
            seq_x = seq_x / 1000.0  # 【务必加上这一行！】与训练时的数据尺度保持绝对一致
            # 解析真实的标签数据（从 DataLoader 中取出的 target_y 包含位置和角度）
            pos_true = target_y[:, 0:3].numpy()  # 前 3 维是真实的 XYZ 位置
            angles_true = target_y[:, 3:6].numpy() # 后 3 维是真实的 Alpha, Beta, Gamma (度)
            
            # --- 执行前向传播计算 ---
            outputs = model((cali_flag, seq_x))
            
            # 【修复 3】：动态自适应解包。兼容你模型 forward 函数的各种可能返回值
            if isinstance(outputs, tuple):
                # 如果返回的是一个元组（对应你的多头 FC 层结构）
                pos_pred = outputs[0]  # 第一个必定是位置预测 fc_pos
                if len(outputs) == 5:
                    # 如果分别返回了 (pos, ori1, ori2, ori3, bt)
                    # 我们把 ori1, ori2, ori3 在特征维度（dim=1）上拼接起来，还原成 6D 姿态
                    ori_pred = torch.cat((outputs[1], outputs[2], outputs[3]), dim=1)
                else:
                    # 如果返回的是 (pos, ori, bt)
                    ori_pred = outputs[1]
            else:
                # 如果模型直接返回了一个整体的张量
                pos_pred = outputs[:, 0:3]
                ori_pred = outputs[:, 3:9] 
            
            # 严格遵照你原有的数学逻辑：对预测出来的 6D 姿态张量进行 L2 范数归一化，确保 sin² + cos² = 1
            ori_pred[:, 0:2] = F.normalize(ori_pred[:, 0:2], p=2, dim=1)
            ori_pred[:, 2:4] = F.normalize(ori_pred[:, 2:4], p=2, dim=1)
            ori_pred[:, 4:6] = F.normalize(ori_pred[:, 4:6], p=2, dim=1)

            # --- 转换真实角度为 6D 张量 ---
            # 为了使用你的 get_euler6_error 函数，需要把真实的欧拉角(度)转成与预测值相同的 6D 格式
            ori_temp = torch.deg2rad(target_y[:, 3:6]) # 先把度转成弧度
            ori_true = torch.cat((
                torch.sin(ori_temp[:, 0]).reshape(-1, 1), torch.cos(ori_temp[:, 0]).reshape(-1, 1), 
                torch.sin(ori_temp[:, 1]).reshape(-1, 1), torch.cos(ori_temp[:, 1]).reshape(-1, 1), 
                torch.sin(ori_temp[:, 2]).reshape(-1, 1), torch.cos(ori_temp[:, 2]).reshape(-1, 1)
            ), axis=1)

            # 将计算图上的张量转移到 CPU 并转为 NumPy 数组，准备进行纯数学运算
            pos_pred = pos_pred.cpu().numpy()
            ori_pred = ori_pred.cpu().numpy()
            
            # 计算这一批次的三维位置欧氏距离误差 (预测值与真实值的直线距离)
            batch_pos_err = np.linalg.norm(pos_true - pos_pred, axis=1)
            # 调用你原有的底层评估函数，计算角度误差
            batch_rot_err = get_euler6_error(ori_true, ori_pred)

            # 将本批次的误差结果追加到总体列表中
            pos_errors.extend(batch_pos_err)
            rot_errors.append(batch_rot_err)
            z_true_list.extend(pos_true[:, 2]) # 记录真实的 Z 轴高度，用于后续分段统计

    # 循环结束后，将收集到的所有列表转换成 NumPy 数组，方便求平均值和中位数
    pos_errors = np.array(pos_errors)
    rot_errors = np.concatenate(rot_errors, axis=0) # 把多个 N x 3 的二维数组垂直拼接到一起
    z_true_arr = np.array(z_true_list)

    # ------------------ 第四步：格式化输出评估报表 ------------------
    print('\n==================== 📊 LSTM 追踪模型精度报告 ====================')
    print('【全局平均误差统计】')
    # 打印位置的平均误差和中位数误差
    print('位置误差 (Pos 3D):  Mean = %.3f mm,  Median = %.3f mm' % (np.mean(pos_errors), np.median(pos_errors)))
    
    # 沿着列方向（axis=0）求每一列（Alpha, Beta, Gamma）的平均值和中位数
    rot_mean = np.mean(rot_errors, axis=0)
    rot_median = np.median(rot_errors, axis=0)
    print('Alpha误差 (α):  Mean = %.3f°,   Median = %.3f°' % (rot_mean[0], rot_median[0]))
    print('Beta误差  (β):  Mean = %.3f°,   Median = %.3f°' % (rot_mean[1], rot_median[1]))
    print('Gamma误差 (γ):  Mean = %.3f°,   Median = %.3f°' % (rot_mean[2], rot_median[2]))
    print('-----------------------------------------------------------------')

    print('【Z轴不同高度层下的 Gamma 角真实表现】')
    # 定义高度划分区间（从 50mm 一直到 150mm，每隔 20mm 一个统计区间）
    intervals = [(50, 70), (70, 90), (90, 110), (110, 130), (130, 150)]
    
    for low, high in intervals:
        # 制作掩码（True / False），找出当前高度区间内的所有样本
        mask = (z_true_arr >= low) & (z_true_arr < high)
        if np.sum(mask) > 0: # 如果该区间内有数据
            # 提取该区间对应的 Gamma 角误差（索引为 2）和位置误差
            sub_gamma = rot_errors[mask, 2]
            sub_pos = pos_errors[mask]
            
            # 打印该区间的具体统计指标
            print(f'🎯 [{low:3d} <= Z < {high:3d} mm] -> 样本数: {len(sub_gamma):5d} | '
                  f'位置 Mean: {np.mean(sub_pos):.2f}mm | '
                  f'Gamma Mean: {np.mean(sub_gamma):.3f}°, Median: {np.median(sub_gamma):.3f}°')
            
    print('=================================================================\n')
    # ------------------ 追加的真实追踪精度揭秘代码 ------------------
    
    # 1. 提取所有的 Gamma 误差（rot_errors 是个二维矩阵，第 3 列索引为 2 就是 Gamma）
    # 举例：这就像把全班所有人的物理成绩单独拿出来排成一列
    all_gamma_errors = rot_errors[:, 2]
    
    # 2. 制作一个“过滤器”：只保留误差小于 90 度的样本
    # 举例：因为物理二义性翻转的误差通常接近 180 度。我们把这部分因为“冷启动失忆”而完全猜反的极端离群值踢掉，看看模型正常发挥时的水平。
    correct_branch_mask = all_gamma_errors < 90.0
    
    # 3. 用过滤器把正常的样本挑出来
    # 举例：把符合条件的真实追踪误差装进一个新的数组 normal_gamma_errors 里
    normal_gamma_errors = all_gamma_errors[correct_branch_mask]
    
    # 4. 打印剔除瞎猜后的真实成绩
    print('\n==================== 🏆 剔除失忆瞎猜后的真实追踪精度 ====================')
    # 计算模型猜对半区（未发生 180度 翻转）的成功率
    success_rate = len(normal_gamma_errors) / len(all_gamma_errors) * 100
    print('👉 模型锁定正确物理分支的样本占比: %.2f%%' % success_rate)
    
    # 打印剔除离群值后的纯净均值
    print('🎯 真实追踪 Gamma 均值 (Mean): %.3f°' % np.mean(normal_gamma_errors))
    print('========================================================================\n')

# 确保只有在直接运行该脚本时，才触发评估函数
if __name__ == "__main__":

    evaluate_lstm_model()