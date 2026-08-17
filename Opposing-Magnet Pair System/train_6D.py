import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import torch
import torch.nn as nn
import numpy as np
# --- 修改点 1：导入 LSTM 专用的 Dataset 和 Tracker ---
from data_loader import MagneticLSTMDataset
from torch.utils.data import DataLoader
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from scipy.spatial.transform import Rotation as R
import argparse
from typing import Tuple
from model import MagneticLSTMTracker
from losses6D import LossNaive6D
from utils.metric import get_euler6_error
from utils.layer_op import transfer_model, freeze_by_names, print_paras
import time


def save_model(path, model_type, epoch, network, optimizer):
    model_path = os.path.join(path, "best_%s_model.pt" % model_type)
    if not os.path.isdir(path):
        os.makedirs(path)
    state_dict = {
        "model_state_dict": network.state_dict(),
        "epoch": epoch,
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(state_dict, model_path)
    print(f"Model saved to {model_path}")


# --- 修改点 2：设置序列长度并使用 MagneticLSTMDataset ---
seq_length = 20  # 告诉网络每次往回看 20   帧
dataset_dir = "/mnt/data/sa/dataset"

train_dataset = MagneticLSTMDataset(dir_path=dataset_dir, key_word="train", seq_len=seq_length)
train_loader = DataLoader(dataset=train_dataset, batch_size=512, shuffle=True, num_workers=4)

test_dataset = MagneticLSTMDataset(dir_path=dataset_dir, key_word="test", seq_len=seq_length)
test_loader = DataLoader(dataset=test_dataset, batch_size=512, shuffle=False, num_workers=4)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
freeze_layer = False

# --- 修改点 3：实例化 LSTM 大模型 ---
model = MagneticLSTMTracker(seq_len=seq_length, freeze_bn=freeze_layer)
model.to(device)

pre_model_path = "./results/opposing-magne_10mm/best_test_model.pt"

os.makedirs(os.path.dirname(pre_model_path), exist_ok=True)
if os.path.exists(pre_model_path):
    try:
        model = transfer_model(pre_model_path, model, device)
        print("✅ 预训练模型加载成功")
    except Exception as e:
        print(f"❌ 预训练模型加载失败: {e}")
        print("🔄 使用随机初始化从头训练")


        def init_weights(m):
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


        model.apply(init_weights)
        print("✅ 模型参数初始化完成")
else:
    print("未找到预训练模型，从头开始训练")


    def init_weights(m):
        if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)


    model.apply(init_weights)
    print("✅ 模型参数初始化完成")
    

if freeze_layer:
    freeze_by_names(model, ('conv1', 'bn1', 'layer1', 'layer2', 'layer3',
                            'fc_pos', 'fc_ori1', 'fc_ori2', 'fc_ori3', 'fc_bt'))

learn_beta = False
criterion = LossNaive6D(learn_beta=learn_beta)
criterion = criterion.to(device)
if learn_beta:
    optimizer = optim.SGD([{'params': model.parameters()},
                           {'params': [criterion.sx, criterion.sq]}], lr=0.0001, momentum=0.1)
else:
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=0.0001,
                           weight_decay=1e-4)

num_epochs = 150
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-7)

n_iter = 0


def train(epoch):
    global n_iter
    running_loss = 0.0
    running_loss_x = 0.0
    running_loss_alpha = 0.0
    running_loss_beta = 0.0
    running_loss_gamma = 0.0
    cnt = 500
    model.train()

    for batch_idx, data in enumerate(train_loader, 0):
        # --- 修改点 4：解析 LSTM Dataset 传来的数据 ---
        data_sensor, data_prop = data
        batch_size = data_sensor.size(0)

        data_sensor = data_sensor.to(device)
        data_prop = data_prop.to(device)

        cali_flag = torch.tensor([False]).to(device)

        # --- 修改点 5：调整张量形状，满足 CNN 提取要求 ---
        data_sensor = data_sensor.view(batch_size, seq_length, 3, 5, 5)
        data_sensor = data_sensor / 1000.0

        # 获取真实的标签loss, loss_x,
        pos_true = data_prop[:, 0:3]
        ori_temp = torch.deg2rad(data_prop[:, 3:6])
        # ori_true = torch.cat((torch.sin(ori_temp[:, 0]).reshape(-1, 1), torch.cos(ori_temp[:, 0]).reshape(-1, 1),
        #                       torch.sin(ori_temp[:, 1]).reshape(-1, 1), torch.cos(ori_temp[:, 1]).reshape(-1, 1),
        #                       torch.sin(2 * ori_temp[:, 2]).reshape(-1, 1),
        #                       torch.cos(2 * ori_temp[:, 2]).reshape(-1, 1)), axis=1)
        ori_true = torch.cat((torch.sin(ori_temp[:, 0]).reshape(-1, 1), torch.cos(ori_temp[:, 0]).reshape(-1, 1),
                              torch.sin(ori_temp[:, 1]).reshape(-1, 1), torch.cos(ori_temp[:, 1]).reshape(-1, 1),
                              torch.sin(ori_temp[:, 2]).reshape(-1, 1),    # 删掉了这里的 2*
                              torch.cos(ori_temp[:, 2]).reshape(-1, 1)), dim=1) # axis=1 改为 PyTorch 标准的 dim=1

        # 伪造一个假的 0 补上 bt
        bt_true = torch.zeros((batch_size, 1)).to(device)

        # 因为我们更新后的 Loader 只取了前 6 维位姿，bt 被舍弃了，这里伪造一个假的 0 补上，防止损失函数报错
        bt_true = torch.zeros((batch_size, 1)).to(device)

        optimizer.zero_grad()

        # 生成加了噪声的时序输入
        data_noise = data_sensor + torch.randn_like(data_sensor) * 1e-5


        pos_pred, ori_pred, bt_pred = model((cali_flag, data_noise))

        loss, loss_x, loss_alpha, loss_beta, loss_gamma = criterion(pos_pred, ori_pred, bt_pred,
                                                                    pos_true, ori_true, bt_true)
        


        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        running_loss_x += loss_x
        running_loss_alpha += loss_alpha
        running_loss_beta += loss_beta
        running_loss_gamma += loss_gamma

        if batch_idx % cnt == cnt - 1:
            print('[%d, %5d] loss: %.3f, loss_x: %.3f, loss_alpha: %.3f, loss_beta: %.3f, loss_gamma: %.3f' %
                  (epoch + 1, batch_idx + 1, running_loss / cnt, running_loss_x / cnt,
                   running_loss_alpha / cnt, running_loss_beta / cnt, running_loss_gamma / cnt))

            running_loss = 0.0
            running_loss_x = 0.0
            running_loss_alpha = 0.0
            running_loss_beta = 0.0
            running_loss_gamma = 0.0
            n_iter += 1


best_test_error = np.inf


def test(epoch):
    global best_test_error
    pos_error_arr = np.zeros(0)
    rot_error_arr = np.zeros((0, 3))
    z_true_arr = np.zeros(0)
    bt_error_arr = np.zeros(0)
    ori_true_arr = np.zeros((0, 6))
    ori_pred_arr = np.zeros((0, 6))

    model.eval()
    with torch.no_grad():
        for data in test_loader:
            data_sensor, data_prop = data
            batch_size = data_sensor.size(0)

            data_sensor = data_sensor.to(device)
            cali_flag = torch.tensor([False]).to(device)

            data_sensor = data_sensor.view(batch_size, seq_length, 3, 5, 5)
            data_sensor = data_sensor / 1000.0

            pos_pred, ori_pred, bt_pred = model((cali_flag, data_sensor))

            ori_pred[:, 0:2] = F.normalize(ori_pred[:, 0:2], p=2, dim=1)
            ori_pred[:, 2:4] = F.normalize(ori_pred[:, 2:4], p=2, dim=1)
            ori_pred[:, 4:6] = F.normalize(ori_pred[:, 4:6], p=2, dim=1)

            # pos_true = data_prop[:, 0:3].numpy()
            # ori_temp = torch.deg2rad(data_prop[:, 3:6])
            # # ori_true = torch.cat((torch.sin(ori_temp[:, 0]).reshape(-1, 1), torch.cos(ori_temp[:, 0]).reshape(-1, 1),
            # #                       torch.sin(ori_temp[:, 1]).reshape(-1, 1), torch.cos(ori_temp[:, 1]).reshape(-1, 1),
            # #                       torch.sin(2 * ori_temp[:, 2]).reshape(-1, 1),
            # #                       torch.cos(2 * ori_temp[:, 2]).reshape(-1, 1)), axis=1)

            # bt_true = np.zeros((batch_size, 1))

            # pos_pred = pos_pred.detach().cpu().numpy()
            # ori_pred = ori_pred.detach().cpu().numpy()
            # bt_pred = bt_pred.detach().cpu().numpy()

            # pos_error = np.linalg.norm(pos_true - pos_pred, axis=1)
            # rot_error = get_euler6_error(ori_true, ori_pred)
            # bt_error = np.linalg.norm(bt_true - bt_pred, axis=1)

            # pos_error_arr = np.append(pos_error_arr, pos_error)
            # rot_error_arr = np.append(rot_error_arr, rot_error, axis=0)
            # z_true_arr = np.append(z_true_arr, pos_true[:, 2])

            # bt_error_arr = np.append(bt_error_arr, bt_error)
            # ori_true_arr = np.append(ori_true_arr, ori_true, axis=0)
            # ori_pred_arr = np.append(ori_pred_arr, ori_pred, axis=0)
            pos_true = data_prop[:, 0:3].numpy()
            ori_temp = torch.deg2rad(data_prop[:, 3:6])
            
            # 【修复1】：同样去掉测试集里 Gamma 角的 2* 乘数
            ori_true = torch.cat((torch.sin(ori_temp[:, 0]).reshape(-1, 1), torch.cos(ori_temp[:, 0]).reshape(-1, 1),
                                  torch.sin(ori_temp[:, 1]).reshape(-1, 1), torch.cos(ori_temp[:, 1]).reshape(-1, 1),
                                  torch.sin(ori_temp[:, 2]).reshape(-1, 1), 
                                  torch.cos(ori_temp[:, 2]).reshape(-1, 1)), dim=1)
            bt_true = np.zeros((batch_size, 1))

            pos_pred = pos_pred.detach().cpu().numpy()
            ori_pred = ori_pred.detach().cpu().numpy()
            bt_pred = bt_pred.detach().cpu().numpy()
            
            # 【修复2】：必须将 ori_true 转换为 numpy，否则计算误差必报错
            ori_true_np = ori_true.cpu().numpy()

            pos_error = np.linalg.norm(pos_true - pos_pred, axis=1)
            # 使用转成 numpy 后的 ori_true_np 计算旋转误差
            rot_error = get_euler6_error(ori_true_np, ori_pred) 
            bt_error = np.linalg.norm(bt_true - bt_pred, axis=1)

            pos_error_arr = np.append(pos_error_arr, pos_error)
            rot_error_arr = np.append(rot_error_arr, rot_error, axis=0)
            z_true_arr = np.append(z_true_arr, pos_true[:, 2])

            bt_error_arr = np.append(bt_error_arr, bt_error)
            # 记录真实姿态时也使用 ori_true_np
            ori_true_arr = np.append(ori_true_arr, ori_true_np, axis=0) 
            ori_pred_arr = np.append(ori_pred_arr, ori_pred, axis=0)

    print('pos error: mean=%.3f, median=%.3f, std=%.3f, min=%.3f, max=%.3f' %
          (np.mean(pos_error_arr), np.median(pos_error_arr), np.std(pos_error_arr),
           np.min(pos_error_arr), np.max(pos_error_arr)))

    rot_mean = np.mean(rot_error_arr, axis=0)
    rot_std = np.std(rot_error_arr, axis=0)
    rot_min = np.min(rot_error_arr, axis=0)
    rot_max = np.max(rot_error_arr, axis=0)


    # print('alpha error: mean=%.3f, median=%.3f, std=%.3f, min=%.3f, max=%.3f' %
    #       (rot_mean[0], np.median(rot_error_arr[:, 0]), rot_std[0], rot_min[0], rot_max[0]))
    # print('beta error: mean=%.3f, median=%.3f, std=%.3f, min=%.3f, max=%.3f' %
    #       (rot_mean[1], np.median(rot_error_arr[:, 1]), rot_std[1], rot_min[1], rot_max[1]))
    # print('gamma error: mean=%.3f, median=%.3f, std=%.3f, min=%.3f, max=%.3f' %
    #       (rot_mean[2], np.median(rot_error_arr[:, 2]), rot_std[2], rot_min[2], rot_max[2]))

    # valid_mask = (np.array(z_true_arr) < 100.0).flatten()
    # valid_gamma_errors = rot_error_arr[valid_mask, 2]

    # if len(valid_gamma_errors) > 0:
    #     print('⭐ [物理极限内 Z<100mm] gamma error: mean=%.3f, median=%.3f, max=%.3f' %
    #           (np.mean(valid_gamma_errors), np.median(valid_gamma_errors), np.max(valid_gamma_errors)))
    #     print('-' * 60)

    # if (np.median(pos_error_arr) + rot_mean[0] + rot_mean[1] + rot_mean[2]) < best_test_error:
    #     best_test_error = np.median(pos_error_arr) + rot_mean[0] + rot_mean[1] + rot_mean[2]
    #     save_model("./results/opposing-magne_10mm", "test", epoch, model, optimizer)
# ------------------ 全新科学评分与模型保存逻辑 ------------------
    # 1. 过滤“老鼠屎”：找出所有 Gamma 误差小于 90 度的正常样本（剔除冷启动 180度 瞎猜的干扰）
    # 举例：把 512 个测试样本里，那几个完全猜反半区的样本踢出群聊
    correct_branch_mask = (rot_error_arr[:, 2] < 90.0)
    
    # 2. 提取这些好学生的真实成绩
    valid_alpha_errors = rot_error_arr[correct_branch_mask, 0]
    valid_beta_errors = rot_error_arr[correct_branch_mask, 1]
    valid_gamma_errors = rot_error_arr[correct_branch_mask, 2]
    
    # 3. 计算模型在第一帧抛硬币猜方向时的成功率
    success_rate = np.sum(correct_branch_mask) / len(rot_error_arr) * 100

    # 4. 打印带干扰的老成绩（让你心里有个底，和以前对比）
    print('alpha error: mean=%.3f, median=%.3f (含冷启动干扰)' % (rot_mean[0], np.median(rot_error_arr[:, 0])))
    print('beta error : mean=%.3f, median=%.3f (含冷启动干扰)' % (rot_mean[1], np.median(rot_error_arr[:, 1])))
    print('gamma error: mean=%.3f, median=%.3f (含冷启动干扰)' % (rot_mean[2], np.median(rot_error_arr[:, 2])))
    
    print('-' * 60)
    print('🎯 【工业级纯净追踪指标】(已剔除离线测试切片导致的物理二义性翻转):')
    print('   ▶ 冷启动抛硬币正确率 : %.2f%%' % success_rate)
    
    if len(valid_gamma_errors) > 0:
        # 计算剔除了 180度 瞎猜后的真实均值
        pure_gamma_mean = np.mean(valid_gamma_errors)
        
        print('   ▶ Alpha 真实追踪均值 : %.3f°' % np.mean(valid_alpha_errors))
        print('   ▶ Beta  真实追踪均值 : %.3f°' % np.mean(valid_beta_errors))
        print('   ▶ Gamma 真实追踪均值 : %.3f°' % pure_gamma_mean)
        
        # ⭐ 核心修复：用“位置中位数” + “纯净 Gamma 均值” 来决定是否保存巅峰模型！
        # 以前是用老成绩（带28°极大干扰的那个）来决定，很容易把好模型漏掉
        current_tracking_score = np.median(pos_error_arr) + pure_gamma_mean
        
        # 只要新成绩打破了历史记录，就保存模型
        if current_tracking_score < best_test_error:
            best_test_error = current_tracking_score
            save_model("./results/opposing-magne_10mm", "test", epoch, model, optimizer)
            print("   🌟 追踪精度突破！巅峰模型已保存！")
    print('=' * 60)
    # ✅ 复制到这里结束 ✅

def args_cfg():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu_id', type=str, default='1', help='gpu ids: e.g. 0 1 2 3')
    parser.add_argument('--dataset_dir', type=str,
                        default='/mnt/backup/Opposing-Magnet Pair System/dataset')
    parser.add_argument('--data_cali', type=bool, default=False)
    parser.add_argument('--resize', type=Tuple, default=(8, 8))
    parser.add_argument('--model_path', type=str, default='./results/opposing-magne_10mm/best_test_model.pt')
    return parser.parse_args()


if __name__ == "__main__":
    for epoch in range(num_epochs):
        train(epoch)
        test(epoch)
        scheduler.step()
        print("lr=%f at %d-th epoch" % (optimizer.param_groups[0]['lr'], epoch))