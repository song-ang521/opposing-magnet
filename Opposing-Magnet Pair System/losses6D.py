
#代码精度跑出来的是：pos1mm  α和β是0.3-0.4  γ是在28°左右
import torch
import torch.nn.functional as F

class LossNaive6D(torch.nn.Module):
    def __init__(self, sx=0.0, sq=-5.0, learn_beta=False):
        super(LossNaive6D, self).__init__()
        self.sx = torch.nn.Parameter(torch.Tensor([sx]), requires_grad=learn_beta)
        self.sq = torch.nn.Parameter(torch.Tensor([sq]), requires_grad=learn_beta)

    def forward(self, pred_x, pred_q, pred_bt, target_x, target_q, target_bt):
        # 1. 位置误差 
        loss_x = F.l1_loss(pred_x, target_x)

        # 2. 角度误差 (严格 L2 归一化)
        pred_alpha = F.normalize(pred_q[:, 0:2], p=2, dim=1)
        pred_beta  = F.normalize(pred_q[:, 2:4], p=2, dim=1)
        pred_gamma = F.normalize(pred_q[:, 4:6], p=2, dim=1)

        loss_alpha = F.l1_loss(pred_alpha, target_q[:, 0:2])
        loss_beta  = F.l1_loss(pred_beta,  target_q[:, 2:4])
        loss_gamma = F.l1_loss(pred_gamma, target_q[:, 4:6])

        # 3. 偏置误差
        loss_bt = F.l1_loss(pred_bt, target_bt)

        # # 比例平衡：位置不缩放，角度放大10倍，bt极小化
        # # loss = loss_x + 50.0 * (loss_alpha + loss_beta + loss_gamma) + 0.001 * loss_bt
        loss = loss_x + 20.0 * (loss_alpha + loss_beta )+ + 80*loss_gamma+ 0 * loss_bt

        return loss, loss_x.item(), loss_alpha.item(), loss_beta.item(), loss_gamma.item()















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

