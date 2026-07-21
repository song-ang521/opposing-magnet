
import torch
import torch.nn.functional as F



class LossNaive6D(torch.nn.Module):
    def __init__(self, sx=0.0, sq=-5.0, learn_beta=False):
        super(LossNaive6D, self).__init__()
        self.sx = torch.nn.Parameter(torch.Tensor([sx]), requires_grad=learn_beta)
        self.sq = torch.nn.Parameter(torch.Tensor([sq]), requires_grad=learn_beta)

    def forward(self, pred_x, pred_q, pred_bt, target_x, target_q, target_bt):
        # =========================================================
        # 第一步：计算每个样本独立的极度严苛的 L1 误差（保住 0.3° 的 Median）
        # reduction='none' 保证我们能拿到 512 个样本各自的真实误差
        # =========================================================
        loss_x_each = F.l1_loss(pred_x, target_x, reduction='none').mean(dim=1)

        pred_alpha = F.normalize(pred_q[:, 0:2], p=2, dim=1)
        pred_beta  = F.normalize(pred_q[:, 2:4], p=2, dim=1)
        pred_gamma = F.normalize(pred_q[:, 4:6], p=2, dim=1)

        loss_alpha_each = F.l1_loss(pred_alpha, target_q[:, 0:2], reduction='none').mean(dim=1)
        loss_beta_each  = F.l1_loss(pred_beta,  target_q[:, 2:4], reduction='none').mean(dim=1)
        loss_gamma_each = F.l1_loss(pred_gamma, target_q[:, 4:6], reduction='none').mean(dim=1)
        loss_bt_each = F.l1_loss(pred_bt, target_bt, reduction='none').mean(dim=1)

        # 算出每个样本的综合得分
        loss_total_each = loss_x_each + 20.0 * (loss_alpha_each + loss_beta_each) + 80.0 * loss_gamma_each + 0 * loss_bt_each

        # =========================================================
        # 第二步：核心黑科技 —— 空间距离感知降权（解决 Mean 偏高的问题）
        # =========================================================
        # 提取真实的 Z 轴高度 (假设 target_x 里的坐标单位是 mm)
        z_true = target_x[:, 2]

        # 初始化一个全 1.0 的权重矩阵 (默认大家都公平)
        weights = torch.ones_like(loss_total_each)

        # 找到那些近场畸变 (Z<70) 和远场信号衰减 (Z>130) 的“物理失真区”
        outlier_mask = (z_true < 70.0) | (z_true > 130.0)
        
        # 将这些失真区的惩罚权重强行降至 10% (0.1)
        # 这样它们那些十几度的巨大误差，就再也无法产生庞大的梯度去干扰主流模型的训练了
        weights[outlier_mask] = 0.1

        # 计算最终加权后的总 Loss，用于反向传播
        final_loss = (loss_total_each * weights).mean()

        # 为了让你在终端依然能看到全局的真实表现，我们返回未加权的各项误差均值
        return final_loss, loss_x_each.mean().item(), loss_alpha_each.mean().item(), loss_beta_each.mean().item(), loss_gamma_each.mean().item()



# class LossNaive6D(torch.nn.Module):
#     def __init__(self, sx=0.0, sq=-5.0, learn_beta=False):
#         super(LossNaive6D, self).__init__()
#         self.sx = torch.nn.Parameter(torch.Tensor([sx]), requires_grad=learn_beta)
#         self.sq = torch.nn.Parameter(torch.Tensor([sq]), requires_grad=learn_beta)

#     def forward(self, pred_x, pred_q, pred_bt, target_x, target_q, target_bt):
#         # 1. 位置误差 
#         loss_x = F.l1_loss(pred_x, target_x)

#         # 2. 角度误差 (严格 L2 归一化)
#         pred_alpha = F.normalize(pred_q[:, 0:2], p=2, dim=1)
#         pred_beta  = F.normalize(pred_q[:, 2:4], p=2, dim=1)
#         pred_gamma = F.normalize(pred_q[:, 4:6], p=2, dim=1)

#         loss_alpha = F.l1_loss(pred_alpha, target_q[:, 0:2])
#         loss_beta  = F.l1_loss(pred_beta,  target_q[:, 2:4])
#         loss_gamma = F.l1_loss(pred_gamma, target_q[:, 4:6])

#         # 3. 偏置误差
#         loss_bt = F.l1_loss(pred_bt, target_bt)

#         # # 比例平衡：位置不缩放，角度放大10倍，bt极小化
#         # # loss = loss_x + 50.0 * (loss_alpha + loss_beta + loss_gamma) + 0.001 * loss_bt
#         loss = loss_x + 20.0 * (loss_alpha + loss_beta )+ + 80*loss_gamma+ 0 * loss_bt

#         return loss, loss_x.item(), loss_alpha.item(), loss_beta.item(), loss_gamma.item()















# import torch
# import torch.nn.functional as F
# import numpy as np
# import math

# class LossNaive6D(torch.nn.Module):
#     def __init__(self, sx=0.0, sq=-5.0, learn_beta=False):
#         super(LossNaive6D, self).__init__()
            
#         self.sx = torch.nn.Parameter(torch.Tensor([sx]), requires_grad=learn_beta)
#         self.sq = torch.nn.Parameter(torch.Tensor([sq]), requires_grad=learn_beta)


#     def forward(self, pred_x, pred_q, pred_bt, target_x, target_q, target_bt):
#         loss_x = F.l1_loss(pred_x, target_x)#对位置误差更严格

#         # loss_x = F.smooth_l1_loss(pred_x, target_x, beta=1.0)

#         loss_alpha = F.l1_loss(pred_q[:, 0:2], target_q[:, 0:2])
#         loss_beta = F.l1_loss(pred_q[:, 2:4], target_q[:, 2:4])
#         loss_gamma = F.l1_loss(pred_q[:, 4:6], target_q[:, 4:6])

#         loss_bt = F.l1_loss(pred_bt, target_bt)

#         loss =80*loss_x + 1*(loss_alpha + loss_beta + loss_gamma) + 0.001*loss_bt

#         return loss, loss_x.item(), loss_alpha.item(), loss_beta.item(), loss_gamma.item()

