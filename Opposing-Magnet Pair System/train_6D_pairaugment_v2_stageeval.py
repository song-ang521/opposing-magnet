# -*- coding: utf-8 -*-
"""
MagneticLSTMTracker V2
Physics-Symmetry 6D Pair Augmentation + Z-Stage Evaluation

V2 目的
=======
V1 只对 Gamma / Gamma+180° 添加相对关系约束：
    L_pair = 1 + dot(g_A, g_B)

V2 不再使用额外 Gamma Pair Loss，而是把经过物理审计确认的
对称状态作为“完整 6D 有标签训练样本”加入 batch。

物理预审计已经验证，在当前完全对称 synthetic 模型和完整
预处理链中：

    B(P, alpha, beta, gamma+180°) = -B(P, alpha, beta, gamma)

因此，对 batch 中随机 pair_fraction 的原始序列构造：

    X_pair = -X

完整标签为：

    Position_pair = Position_original
    Alpha_pair    = Alpha_original
    Beta_pair     = Beta_original
    Gamma_pair    = Gamma_original + 180°

在当前二维角度标签中：
    [sin(gamma), cos(gamma)]
        ->
    [-sin(gamma), -cos(gamma)]

训练损失
========
原始样本与 Pair 样本拼接后，统一使用“原来的 LossNaive6D”：

    [X_original, X_pair]
          |
          v
        model
          |
          v
    LossNaive6D(
        [pred_original, pred_pair],
        [target_original, target_pair]
    )

没有：
    - GammaPairBranchLoss
    - pair_lambda
    - 额外 Gamma 特殊权重

因此 V2 的训练机制变化只有：
    “增加完整 6D 物理对称训练样本”。

保持不变
========
    - MagneticLSTMTracker 结构
    - CNN / LSTM / fc_ori3
    - fixed 75D -> 5x5x3 -> 3x5x5 reshape
    - seq_len
    - LossNaive6D
    - Z 权重策略
    - Adam
    - gradient clipping
    - 测试集不做 Pair augmentation
    - Z-stage 评价方式

Pair 比例
========
默认 pair_fraction=0.25 的含义与 V1 一致：
    原始 batch=512 时，额外加入约 128 个 Pair 样本。

最终 forward 样本数约 640，
因此 Pair 占最终 augmented batch 的约 20%。

Scheduler
=========
为了先做短周期审计、同时保持与 V1 前 30 epoch 相同的慢速
CosineAnnealing 学习率轨迹：

    epochs         默认 30
    scheduler_tmax 默认 200

如果 V2 在 E20/E30 有明确优势，可用 --resume 从 last_model.pt
继续到 60 / 100 epoch，而不需要重新训练。
"""

import os
import sys
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

# ---------------------------------------------------------
# 工程路径
# ---------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from data_loader import MagneticLSTMDataset
from model import MagneticLSTMTracker
from losses6D import LossNaive6D
from utils.metric import get_euler6_error


# =========================================================
# 1. 基础工具
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_float(x):
    if torch.is_tensor(x):
        return x.detach().item()
    return float(x)


def init_weights(m):
    """
    保持 fixed-reshape baseline 的初始化方式。
    LSTM 保持 PyTorch 默认初始化。
    """
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(
            m.weight,
            mode="fan_out",
            nonlinearity="relu",
        )

        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

    elif isinstance(m, nn.BatchNorm2d):
        if m.weight is not None:
            nn.init.constant_(m.weight, 1)

        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


def reshape_sensor_sequence(data_sensor):
    """
    输入：
        [B,T,75]

    原始 75D：
        [Bx0,By0,Bz0, Bx1,By1,Bz1, ...]

    正确 CNN 排列：
        [B,T,75]
        -> [B,T,5,5,3]
        -> [B,T,3,5,5]

    训练数据单位：
        uT / 1000
    """
    if data_sensor.ndim != 3:
        raise ValueError(
            f"data_sensor 应为 [B,T,75]，当前 shape={tuple(data_sensor.shape)}"
        )

    B, T, D = data_sensor.shape

    if D != 75:
        raise ValueError(
            f"最后一维必须为 75，当前 D={D}"
        )

    data_sensor = data_sensor.reshape(B, T, 5, 5, 3)
    data_sensor = data_sensor.permute(
        0, 1, 4, 2, 3
    ).contiguous()

    data_sensor = data_sensor / 1000.0

    return data_sensor


def build_orientation_target(data_prop):
    """
    data_prop:
        [x,y,z,alpha,beta,gamma]

    输出：
        [sin(alpha), cos(alpha),
         sin(beta),  cos(beta),
         sin(gamma), cos(gamma)]
    """
    ori_temp = torch.deg2rad(
        data_prop[:, 3:6]
    )

    ori_true = torch.cat(
        (
            torch.sin(ori_temp[:, 0]).reshape(-1, 1),
            torch.cos(ori_temp[:, 0]).reshape(-1, 1),

            torch.sin(ori_temp[:, 1]).reshape(-1, 1),
            torch.cos(ori_temp[:, 1]).reshape(-1, 1),

            torch.sin(ori_temp[:, 2]).reshape(-1, 1),
            torch.cos(ori_temp[:, 2]).reshape(-1, 1),
        ),
        dim=1,
    )

    return ori_true


def build_pair_targets(
    pos_true,
    ori_true,
    bt_true,
    pair_idx,
):
    """
    V2 完整 6D 对称标签。

    对称变换：
        Position 不变
        Alpha    不变
        Beta     不变
        Gamma    +180°

    Gamma 的二维标签：
        [sin(gamma), cos(gamma)]
            ->
        [-sin(gamma), -cos(gamma)]
    """
    pair_pos_true = pos_true[
        pair_idx
    ].clone()

    pair_ori_true = ori_true[
        pair_idx
    ].clone()

    # Alpha/Beta 0:4 保持不变。
    # Gamma 4:6 取反 = gamma + 180°。
    pair_ori_true[:, 4:6] *= -1.0

    pair_bt_true = bt_true[
        pair_idx
    ].clone()

    return (
        pair_pos_true,
        pair_ori_true,
        pair_bt_true,
    )


def save_model(
    output_dir,
    file_name,
    epoch,
    network,
    optimizer,
    scheduler=None,
    extra=None,
):
    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    model_path = os.path.join(
        output_dir,
        file_name,
    )

    state_dict = {
        "model_state_dict": network.state_dict(),
        "epoch": epoch,
        "optimizer_state_dict": optimizer.state_dict(),
    }

    if scheduler is not None:
        state_dict[
            "scheduler_state_dict"
        ] = scheduler.state_dict()

    if extra is not None:
        state_dict.update(extra)

    torch.save(
        state_dict,
        model_path,
    )

    print(
        f"✅ Model saved to: {model_path}"
    )


def angle_error_2d(pred, target):
    """
    pred / target: [N,2]
    返回每个样本 0~180° 的二维方向夹角。
    只用于训练日志，不参与反向传播。
    """
    pred = F.normalize(
        pred,
        p=2,
        dim=1,
    )

    target = F.normalize(
        target,
        p=2,
        dim=1,
    )

    dot = torch.sum(
        pred * target,
        dim=1,
    ).clamp(-1.0, 1.0)

    return torch.rad2deg(
        torch.acos(dot)
    )


@torch.no_grad()
def pair_supervision_statistics(
    pos_original_pred,
    ori_original_pred,
    pair_idx,
    pos_pair_pred,
    ori_pair_pred,
    pair_pos_true,
    pair_ori_true,
):
    """
    V2 Pair 样本监控，不参与 Loss。

    监控两个层面：

    1) Pair 的直接完整标签误差：
       Position / Alpha / Beta / Gamma

    2) A/B Gamma 分支关系：
       sep 应接近 180°
       collapse(<90°) 应降低

    注意：
    V2 并没有显式优化 sep/collapse。
    它们只是观察完整 6D 监督是否自然学出了正确分支关系。
    """
    pos_pair_error = torch.linalg.norm(
        pos_pair_pred - pair_pos_true,
        dim=1,
    ).mean().item()

    alpha_pair_error = angle_error_2d(
        ori_pair_pred[:, 0:2],
        pair_ori_true[:, 0:2],
    ).mean().item()

    beta_pair_error = angle_error_2d(
        ori_pair_pred[:, 2:4],
        pair_ori_true[:, 2:4],
    ).mean().item()

    gamma_pair_target_error = angle_error_2d(
        ori_pair_pred[:, 4:6],
        pair_ori_true[:, 4:6],
    ).mean().item()

    gamma_a = F.normalize(
        ori_original_pred[
            pair_idx,
            4:6,
        ],
        p=2,
        dim=1,
    )

    gamma_b = F.normalize(
        ori_pair_pred[:, 4:6],
        p=2,
        dim=1,
    )

    pair_dot = torch.sum(
        gamma_a * gamma_b,
        dim=1,
    ).clamp(-1.0, 1.0)

    pair_sep_deg = torch.rad2deg(
        torch.acos(pair_dot)
    )

    pair_sep_mean = (
        pair_sep_deg.mean().item()
    )

    pair_collapse_rate = (
        (pair_sep_deg < 90.0)
        .float()
        .mean()
        .item()
        * 100.0
    )

    return {
        "pair_pos_error": pos_pair_error,
        "pair_alpha_error": alpha_pair_error,
        "pair_beta_error": beta_pair_error,
        "pair_gamma_target_error": gamma_pair_target_error,
        "pair_sep_mean": pair_sep_mean,
        "pair_collapse_rate": pair_collapse_rate,
    }


# =========================================================
# 2. 单轮训练
# =========================================================
def train_one_epoch(
    epoch,
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    seq_length,
    pair_fraction,
    log_interval=100,
):
    model.train()

    running_total_loss = 0.0

    # 统一 augmented batch 的未加权 component monitor。
    running_loss_x = 0.0
    running_loss_alpha = 0.0
    running_loss_beta = 0.0
    running_loss_gamma = 0.0

    # 为了审计 V2，额外记录原样本和 Pair 样本各自的
    # LossNaive6D 标量，但它们只做日志，不单独反向传播。
    running_original_monitor_loss = 0.0
    running_pair_monitor_loss = 0.0

    running_pair_pos_error = 0.0
    running_pair_alpha_error = 0.0
    running_pair_beta_error = 0.0
    running_pair_gamma_target_error = 0.0
    running_pair_sep = 0.0
    running_pair_collapse = 0.0

    running_count = 0
    running_pair_batches = 0

    cali_flag = torch.tensor(
        [False],
        dtype=torch.bool,
        device=device,
    )

    for batch_idx, (
        data_sensor,
        data_prop,
    ) in enumerate(train_loader):

        data_sensor = data_sensor.to(
            device,
            non_blocking=True,
        )

        data_prop = data_prop.to(
            device,
            non_blocking=True,
        )

        # -----------------------------
        # fixed reshape
        # -----------------------------
        data_sensor = reshape_sensor_sequence(
            data_sensor
        )

        if (
            data_sensor.shape[1]
            != seq_length
        ):
            raise ValueError(
                f"实际序列长度 "
                f"{data_sensor.shape[1]} "
                f"!= 配置 seq_length "
                f"{seq_length}"
            )

        batch_size = data_sensor.size(0)

        pos_true = data_prop[:, 0:3]

        ori_true = build_orientation_target(
            data_prop
        )

        bt_true = torch.zeros(
            (batch_size, 1),
            device=device,
        )

        # -----------------------------
        # 原始 batch：
        # 保持 baseline / V1 的极小输入噪声。
        # -----------------------------
        original_input = (
            data_sensor
            + torch.randn_like(
                data_sensor
            )
            * 1e-5
        )

        # -----------------------------
        # V2：完整 6D 物理对称数据增强
        #
        # 整个 20 帧序列取负：
        #   X_pair(t) = -X(t)
        #
        # Pair 标签：
        #   P/A/B 不变
        #   Gamma 二维标签取负
        #
        # Pair 输入使用独立极小噪声，
        # 模拟两次独立测量，而不是机械复制。
        # -----------------------------
        if pair_fraction > 0.0:
            pair_count = max(
                1,
                int(
                    round(
                        batch_size
                        * pair_fraction
                    )
                ),
            )

            pair_count = min(
                pair_count,
                batch_size,
            )

            pair_idx = torch.randperm(
                batch_size,
                device=device,
            )[:pair_count]

            pair_sensor_clean = (
                -data_sensor[
                    pair_idx
                ]
            )

            pair_input = (
                pair_sensor_clean
                + torch.randn_like(
                    pair_sensor_clean
                )
                * 1e-5
            )

            (
                pair_pos_true,
                pair_ori_true,
                pair_bt_true,
            ) = build_pair_targets(
                pos_true,
                ori_true,
                bt_true,
                pair_idx,
            )

            # 一次 forward：
            # 原始样本 + 额外的完整监督 Pair 样本
            network_input = torch.cat(
                (
                    original_input,
                    pair_input,
                ),
                dim=0,
            )

            pos_target_all = torch.cat(
                (
                    pos_true,
                    pair_pos_true,
                ),
                dim=0,
            )

            ori_target_all = torch.cat(
                (
                    ori_true,
                    pair_ori_true,
                ),
                dim=0,
            )

            bt_target_all = torch.cat(
                (
                    bt_true,
                    pair_bt_true,
                ),
                dim=0,
            )

        else:
            pair_count = 0
            pair_idx = None

            network_input = original_input

            pos_target_all = pos_true
            ori_target_all = ori_true
            bt_target_all = bt_true

        optimizer.zero_grad(
            set_to_none=True
        )

        pos_all, ori_all, bt_all = model(
            (
                cali_flag,
                network_input,
            )
        )

        # -----------------------------
        # V2 唯一训练 Loss
        #
        # 不分 Base / Pair 两套反传。
        # 所有样本统一使用原 LossNaive6D。
        #
        # 这意味着 pair_fraction=0 时，
        # 本训练损失机制退化回 baseline。
        # -----------------------------
        (
            total_loss,
            loss_x,
            loss_alpha,
            loss_beta,
            loss_gamma,
        ) = criterion(
            pos_all,
            ori_all,
            bt_all,
            pos_target_all,
            ori_target_all,
            bt_target_all,
        )

        total_loss.backward()

        # 保持 baseline gradient clip
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        # -----------------------------
        # 日志监控：
        # 只查看，不参与梯度。
        # -----------------------------
        with torch.no_grad():
            original_pos_pred = (
                pos_all[:batch_size]
                .detach()
            )
            original_ori_pred = (
                ori_all[:batch_size]
                .detach()
            )
            original_bt_pred = (
                bt_all[:batch_size]
                .detach()
            )

            (
                original_monitor_loss,
                _,
                _,
                _,
                _,
            ) = criterion(
                original_pos_pred,
                original_ori_pred,
                original_bt_pred,
                pos_true,
                ori_true,
                bt_true,
            )

            if pair_count > 0:
                pair_pos_pred = (
                    pos_all[
                        batch_size:
                    ]
                    .detach()
                )

                pair_ori_pred = (
                    ori_all[
                        batch_size:
                    ]
                    .detach()
                )

                pair_bt_pred = (
                    bt_all[
                        batch_size:
                    ]
                    .detach()
                )

                (
                    pair_monitor_loss,
                    _,
                    _,
                    _,
                    _,
                ) = criterion(
                    pair_pos_pred,
                    pair_ori_pred,
                    pair_bt_pred,
                    pair_pos_true,
                    pair_ori_true,
                    pair_bt_true,
                )

                pstats = (
                    pair_supervision_statistics(
                        pos_original_pred=original_pos_pred,
                        ori_original_pred=original_ori_pred,
                        pair_idx=pair_idx,
                        pos_pair_pred=pair_pos_pred,
                        ori_pair_pred=pair_ori_pred,
                        pair_pos_true=pair_pos_true,
                        pair_ori_true=pair_ori_true,
                    )
                )

            else:
                pair_monitor_loss = torch.zeros(
                    (),
                    device=device,
                )
                pstats = None

        running_total_loss += to_float(
            total_loss
        )

        running_loss_x += float(
            loss_x
        )
        running_loss_alpha += float(
            loss_alpha
        )
        running_loss_beta += float(
            loss_beta
        )
        running_loss_gamma += float(
            loss_gamma
        )

        running_original_monitor_loss += (
            to_float(
                original_monitor_loss
            )
        )

        if pair_count > 0:
            running_pair_monitor_loss += (
                to_float(
                    pair_monitor_loss
                )
            )

            running_pair_pos_error += (
                pstats[
                    "pair_pos_error"
                ]
            )

            running_pair_alpha_error += (
                pstats[
                    "pair_alpha_error"
                ]
            )

            running_pair_beta_error += (
                pstats[
                    "pair_beta_error"
                ]
            )

            running_pair_gamma_target_error += (
                pstats[
                    "pair_gamma_target_error"
                ]
            )

            running_pair_sep += (
                pstats[
                    "pair_sep_mean"
                ]
            )

            running_pair_collapse += (
                pstats[
                    "pair_collapse_rate"
                ]
            )

            running_pair_batches += 1

        running_count += 1

        if (
            batch_idx + 1
        ) % log_interval == 0:

            print(
                f"[Epoch {epoch + 1:03d}] "
                f"[Batch "
                f"{batch_idx + 1:05d}/"
                f"{len(train_loader):05d}] "
                f"aug_loss="
                f"{running_total_loss / running_count:.6f} | "
                f"orig_monitor="
                f"{running_original_monitor_loss / running_count:.6f} | "
                f"x="
                f"{running_loss_x / running_count:.6f} | "
                f"alpha="
                f"{running_loss_alpha / running_count:.6f} | "
                f"beta="
                f"{running_loss_beta / running_count:.6f} | "
                f"gamma="
                f"{running_loss_gamma / running_count:.6f}"
            )

            if running_pair_batches > 0:
                print(
                    f"    V2 Pair monitor: "
                    f"pair_loss="
                    f"{running_pair_monitor_loss / running_pair_batches:.6f} | "
                    f"pos_err="
                    f"{running_pair_pos_error / running_pair_batches:.2f} mm | "
                    f"A_err="
                    f"{running_pair_alpha_error / running_pair_batches:.2f}° | "
                    f"B_err="
                    f"{running_pair_beta_error / running_pair_batches:.2f}° | "
                    f"G_target_err="
                    f"{running_pair_gamma_target_error / running_pair_batches:.2f}° | "
                    f"A/B_G_sep="
                    f"{running_pair_sep / running_pair_batches:.2f}° | "
                    f"collapse="
                    f"{running_pair_collapse / running_pair_batches:.2f}%"
                )

            running_total_loss = 0.0

            running_loss_x = 0.0
            running_loss_alpha = 0.0
            running_loss_beta = 0.0
            running_loss_gamma = 0.0

            running_original_monitor_loss = 0.0
            running_pair_monitor_loss = 0.0

            running_pair_pos_error = 0.0
            running_pair_alpha_error = 0.0
            running_pair_beta_error = 0.0
            running_pair_gamma_target_error = 0.0
            running_pair_sep = 0.0
            running_pair_collapse = 0.0

            running_count = 0
            running_pair_batches = 0


# =========================================================
# 3. 测试
# =========================================================
def subset_metrics(
    pos_error_arr,
    rot_error_arr,
    mask,
):
    """
    对指定 Z/Beta 区间统计完整性能。
    用于组会分阶段展示，不参与训练梯度。
    """
    if not np.any(mask):
        return {
            "samples": 0,
            "pos_mean": float("inf"),
            "pos_median": float("inf"),
            "alpha_mean": float("inf"),
            "alpha_median": float("inf"),
            "beta_mean": float("inf"),
            "beta_median": float("inf"),
            "gamma_mean": float("inf"),
            "gamma_median": float("inf"),
            "branch_success": 0.0,
            "severe_180_rate": 100.0,
        }

    pos_sub = pos_error_arr[mask]
    rot_sub = rot_error_arr[mask]

    alpha_sub = rot_sub[:, 0]
    beta_sub = rot_sub[:, 1]
    gamma_sub = rot_sub[:, 2]

    return {
        "samples": int(mask.sum()),

        "pos_mean": float(np.mean(pos_sub)),
        "pos_median": float(np.median(pos_sub)),

        "alpha_mean": float(np.mean(alpha_sub)),
        "alpha_median": float(np.median(alpha_sub)),

        "beta_mean": float(np.mean(beta_sub)),
        "beta_median": float(np.median(beta_sub)),

        "gamma_mean": float(np.mean(gamma_sub)),
        "gamma_median": float(np.median(gamma_sub)),

        "branch_success": float(
            np.mean(gamma_sub < 90.0) * 100.0
        ),

        "severe_180_rate": float(
            np.mean(gamma_sub > 150.0) * 100.0
        ),
    }


def print_stage_line(name, m):
    print(
        f"{name:<18} | "
        f"N={m['samples']:5d} | "
        f"pos_med={m['pos_median']:7.3f} mm | "
        f"A_med={m['alpha_median']:7.3f}° | "
        f"B_med={m['beta_median']:7.3f}° | "
        f"G_mean={m['gamma_mean']:7.3f}° | "
        f"G_med={m['gamma_median']:7.3f}° | "
        f"branch={m['branch_success']:7.3f}% | "
        f">150={m['severe_180_rate']:7.3f}%"
    )


@torch.no_grad()
def evaluate(
    epoch,
    model,
    test_loader,
    device,
    seq_length,
    workspace_z_min,
    stage_z1,
    stage_z2,
    workspace_z_max,
    demo_beta_min,
    demo_beta_max,
):
    model.eval()

    pos_error_list = []
    rot_error_list = []

    z_true_list = []
    beta_true_list = []

    cali_flag = torch.tensor(
        [False],
        dtype=torch.bool,
        device=device,
    )

    for (
        data_sensor,
        data_prop,
    ) in test_loader:

        data_sensor = data_sensor.to(
            device,
            non_blocking=True,
        )

        data_sensor = reshape_sensor_sequence(
            data_sensor
        )

        if (
            data_sensor.shape[1]
            != seq_length
        ):
            raise ValueError(
                f"测试实际序列长度 "
                f"{data_sensor.shape[1]} "
                f"!= 配置 seq_length "
                f"{seq_length}"
            )

        pos_pred, ori_pred, bt_pred = model(
            (
                cali_flag,
                data_sensor,
            )
        )

        pos_true = (
            data_prop[:, 0:3]
            .numpy()
        )

        ori_true = (
            build_orientation_target(
                data_prop
            )
            .numpy()
        )

        pos_pred_np = (
            pos_pred
            .detach()
            .cpu()
            .numpy()
        )

        ori_pred_np = (
            ori_pred
            .detach()
            .cpu()
            .numpy()
        )

        pos_error = np.linalg.norm(
            pos_true - pos_pred_np,
            axis=1,
        )

        rot_error = get_euler6_error(
            ori_true,
            ori_pred_np,
        )

        pos_error_list.append(
            pos_error
        )

        rot_error_list.append(
            rot_error
        )

        z_true_list.append(
            data_prop[:, 2]
            .numpy()
        )

        beta_true_list.append(
            data_prop[:, 4]
            .numpy()
        )

    pos_error_arr = np.concatenate(
        pos_error_list,
        axis=0,
    )

    rot_error_arr = np.concatenate(
        rot_error_list,
        axis=0,
    )

    z_true_arr = np.concatenate(
        z_true_list,
        axis=0,
    )

    beta_true_arr = np.concatenate(
        beta_true_list,
        axis=0,
    )

    alpha_err = rot_error_arr[:, 0]
    beta_err = rot_error_arr[:, 1]
    gamma_err = rot_error_arr[:, 2]

    pos_mean = float(
        np.mean(pos_error_arr)
    )

    pos_median = float(
        np.median(pos_error_arr)
    )

    alpha_mean = float(
        np.mean(alpha_err)
    )

    beta_mean = float(
        np.mean(beta_err)
    )

    gamma_mean_full = float(
        np.mean(gamma_err)
    )

    gamma_median_full = float(
        np.median(gamma_err)
    )

    branch_success_rate = float(
        np.mean(
            gamma_err < 90.0
        )
        * 100.0
    )

    branch_fail_rate = (
        100.0
        - branch_success_rate
    )

    severe_180_rate = float(
        np.mean(
            gamma_err > 150.0
        )
        * 100.0
    )

    correct_branch_mask = (
        gamma_err < 90.0
    )

    if np.any(
        correct_branch_mask
    ):
        gamma_mean_correct_branch = float(
            np.mean(
                gamma_err[
                    correct_branch_mask
                ]
            )
        )

    else:
        gamma_mean_correct_branch = float(
            "inf"
        )

    tracking_score = (
        pos_median
        + gamma_mean_full
    )

    # -----------------------------
    # Z 分阶段评价
    #
    # 训练仍使用完整训练集；这里只做测试/展示。
    #
    # 区间定义（互不重叠）：
    #   Near : [50, 85)
    #   Core : [85, 110)
    #   Far  : [110, 150]
    #
    # 另外保留 Core + Normal Beta，
    # 用于实际演示 checkpoint 选择。
    # -----------------------------
    workspace_mask = (
        (z_true_arr >= workspace_z_min)
        & (z_true_arr <= workspace_z_max)
    )

    stage_near_mask = (
        (z_true_arr >= workspace_z_min)
        & (z_true_arr < stage_z1)
    )

    stage_core_mask = (
        (z_true_arr >= stage_z1)
        & (z_true_arr < stage_z2)
    )

    stage_far_mask = (
        (z_true_arr >= stage_z2)
        & (z_true_arr <= workspace_z_max)
    )

    demo_normal_mask = (
        stage_core_mask
        & (beta_true_arr >= demo_beta_min)
        & (beta_true_arr <= demo_beta_max)
    )

    workspace_metrics = subset_metrics(
        pos_error_arr,
        rot_error_arr,
        workspace_mask,
    )

    near_metrics = subset_metrics(
        pos_error_arr,
        rot_error_arr,
        stage_near_mask,
    )

    core_metrics = subset_metrics(
        pos_error_arr,
        rot_error_arr,
        stage_core_mask,
    )

    far_metrics = subset_metrics(
        pos_error_arr,
        rot_error_arr,
        stage_far_mask,
    )

    demo_normal_metrics = subset_metrics(
        pos_error_arr,
        rot_error_arr,
        demo_normal_mask,
    )

    print(
        "\n"
        + "=" * 76
    )

    print(
        f"Epoch {epoch + 1} "
        f"Test Result"
    )

    print(
        "-" * 76
    )

    print(
        f"Position error : "
        f"mean={pos_mean:.4f} mm | "
        f"median={pos_median:.4f} mm | "
        f"max={np.max(pos_error_arr):.4f} mm"
    )

    print(
        f"Alpha mean     : "
        f"{alpha_mean:.4f}°"
    )

    print(
        f"Beta mean      : "
        f"{beta_mean:.4f}°"
    )

    print(
        f"Gamma FULL     : "
        f"mean={gamma_mean_full:.4f}° | "
        f"median={gamma_median_full:.4f}°"
    )

    print(
        f"Gamma <90°     : "
        f"mean="
        f"{gamma_mean_correct_branch:.4f}°"
    )

    print(
        f"Branch success : "
        f"{branch_success_rate:.3f}%"
    )

    print(
        f"Branch fail    : "
        f"{branch_fail_rate:.3f}%"
    )

    print(
        f">150° jump rate: "
        f"{severe_180_rate:.3f}%"
    )

    print(
        "-" * 76
    )

    print("Z-STAGE REPORT")
    print("-" * 126)

    print_stage_line(
        f"ALL {workspace_z_min:.0f}-{workspace_z_max:.0f}",
        workspace_metrics,
    )

    print_stage_line(
        f"NEAR {workspace_z_min:.0f}-<{stage_z1:.0f}",
        near_metrics,
    )

    print_stage_line(
        f"CORE {stage_z1:.0f}-<{stage_z2:.0f}",
        core_metrics,
    )

    print_stage_line(
        f"FAR {stage_z2:.0f}-{workspace_z_max:.0f}",
        far_metrics,
    )

    print_stage_line(
        (
            f"DEMO CORE "
            f"B{demo_beta_min:.0f}-{demo_beta_max:.0f}"
        ),
        demo_normal_metrics,
    )

    print(
        "=" * 76
    )

    metrics = {
        "tracking_score": tracking_score,

        "pos_mean": pos_mean,
        "pos_median": pos_median,

        "alpha_mean": alpha_mean,
        "beta_mean": beta_mean,

        "gamma_mean_full": gamma_mean_full,
        "gamma_median_full": gamma_median_full,
        "gamma_mean_correct_branch": gamma_mean_correct_branch,

        "branch_success_rate": branch_success_rate,
        "branch_fail_rate": branch_fail_rate,
        "severe_180_rate": severe_180_rate,

        # 50~150 全工作区
        "workspace_samples": workspace_metrics["samples"],
        "workspace_pos_median": workspace_metrics["pos_median"],
        "workspace_alpha_median": workspace_metrics["alpha_median"],
        "workspace_beta_median": workspace_metrics["beta_median"],
        "workspace_gamma_mean": workspace_metrics["gamma_mean"],
        "workspace_gamma_median": workspace_metrics["gamma_median"],
        "workspace_branch_success": workspace_metrics["branch_success"],
        "workspace_severe_180_rate": workspace_metrics["severe_180_rate"],

        # 50~85
        "near_samples": near_metrics["samples"],
        "near_pos_median": near_metrics["pos_median"],
        "near_alpha_median": near_metrics["alpha_median"],
        "near_beta_median": near_metrics["beta_median"],
        "near_gamma_mean": near_metrics["gamma_mean"],
        "near_gamma_median": near_metrics["gamma_median"],
        "near_branch_success": near_metrics["branch_success"],
        "near_severe_180_rate": near_metrics["severe_180_rate"],

        # 85~110
        "core_samples": core_metrics["samples"],
        "core_pos_median": core_metrics["pos_median"],
        "core_alpha_median": core_metrics["alpha_median"],
        "core_beta_median": core_metrics["beta_median"],
        "core_gamma_mean": core_metrics["gamma_mean"],
        "core_gamma_median": core_metrics["gamma_median"],
        "core_branch_success": core_metrics["branch_success"],
        "core_severe_180_rate": core_metrics["severe_180_rate"],

        # 110~150
        "far_samples": far_metrics["samples"],
        "far_pos_median": far_metrics["pos_median"],
        "far_alpha_median": far_metrics["alpha_median"],
        "far_beta_median": far_metrics["beta_median"],
        "far_gamma_mean": far_metrics["gamma_mean"],
        "far_gamma_median": far_metrics["gamma_median"],
        "far_branch_success": far_metrics["branch_success"],
        "far_severe_180_rate": far_metrics["severe_180_rate"],

        # 85~110 + normal beta，用于演示模型选择
        "demo_normal_samples": demo_normal_metrics[
            "samples"
        ],
        "demo_normal_pos_median": demo_normal_metrics[
            "pos_median"
        ],
        "demo_normal_alpha_median": demo_normal_metrics[
            "alpha_median"
        ],
        "demo_normal_beta_median": demo_normal_metrics[
            "beta_median"
        ],
        "demo_normal_gamma_mean": demo_normal_metrics[
            "gamma_mean"
        ],
        "demo_normal_gamma_median": demo_normal_metrics[
            "gamma_median"
        ],
        "demo_normal_branch_success": demo_normal_metrics[
            "branch_success"
        ],
        "demo_normal_severe_180_rate": demo_normal_metrics[
            "severe_180_rate"
        ],
    }

    return metrics



# =========================================================
# 4. 参数
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fixed reshape MagneticLSTMTracker "
            "+ V2 Physics-Symmetry 6D Pair Augmentation"
        )
    )

    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=(
            "/home/sa/"
            "Opposing-Magnet Pair System/"
            "dataset"
        ),
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=(
            "./results/"
            "opposing-magne_10mm_pairaugment_v2_stageeval"
        ),
    )

    parser.add_argument(
        "--seq_len",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=512,
    )

    # 第一阶段只跑到 30 epoch 做审计。
    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="本次运行的总目标 epoch；默认先审计到 30",
    )

    # 与 V1 的 200E 学习率轨迹保持一致。
    parser.add_argument(
        "--scheduler_tmax",
        type=int,
        default=200,
        help="CosineAnnealingLR 的 T_max，默认保持 200",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--gpu_id",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    # 与 V1 相同定义：
    # 从原 batch 中抽这个比例，并“额外加入”对称样本。
    parser.add_argument(
        "--pair_fraction",
        type=float,
        default=0.25,
        help=(
            "相对于原始 batch 额外加入的 "
            "完整6D对称样本比例"
        ),
    )

    # 可选续训。默认空字符串 = 从头训练。
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help=(
            "可选：从 V2 last_model.pt 继续训练；"
            "epochs 表示续训后的总目标 epoch"
        ),
    )

    # -----------------------------
    # 50~150 mm 工作区 + 三段展示
    # -----------------------------
    parser.add_argument(
        "--workspace_z_min",
        type=float,
        default=50.0,
    )

    parser.add_argument(
        "--stage_z1",
        type=float,
        default=85.0,
        help="Near/Core 分界",
    )

    parser.add_argument(
        "--stage_z2",
        type=float,
        default=110.0,
        help="Core/Far 分界",
    )

    parser.add_argument(
        "--workspace_z_max",
        type=float,
        default=150.0,
    )

    parser.add_argument(
        "--demo_beta_min",
        type=float,
        default=20.0,
    )

    parser.add_argument(
        "--demo_beta_max",
        type=float,
        default=160.0,
    )

    # -----------------------------
    # Demo checkpoint 成熟度门槛
    #
    # 只影响“保存哪个模型用于演示”，
    # 完全不参与训练和测试指标计算。
    #
    # V1 已经出现：
    #   >150 很低，但 Gamma/Alpha 尚未收敛
    # 却占住 best_demo 的情况。
    # 因此 V2 修正 checkpoint 选择逻辑。
    # -----------------------------
    parser.add_argument(
        "--demo_pos_gate",
        type=float,
        default=6.0,
        help="best_demo 候选要求：Position median <= 此值(mm)",
    )

    parser.add_argument(
        "--demo_alpha_gate",
        type=float,
        default=30.0,
        help="best_demo 候选要求：Alpha median <= 此值(deg)",
    )

    parser.add_argument(
        "--demo_beta_gate",
        type=float,
        default=15.0,
        help="best_demo 候选要求：Beta median <= 此值(deg)",
    )

    parser.add_argument(
        "--demo_gamma_gate",
        type=float,
        default=15.0,
        help="best_demo 候选要求：Gamma median <= 此值(deg)",
    )

    return parser.parse_args()


def demo_is_mature(metrics, cfg):
    """
    只用于 best_demo checkpoint 筛选。
    不影响训练。
    """
    return (
        metrics["demo_normal_pos_median"]
        <= cfg.demo_pos_gate

        and metrics["demo_normal_alpha_median"]
        <= cfg.demo_alpha_gate

        and metrics["demo_normal_beta_median"]
        <= cfg.demo_beta_gate

        and metrics["demo_normal_gamma_median"]
        <= cfg.demo_gamma_gate
    )


def load_resume_checkpoint(
    resume_path,
    model,
    optimizer,
    scheduler,
    device,
):
    checkpoint = torch.load(
        resume_path,
        map_location=device,
    )

    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ]
    )

    optimizer.load_state_dict(
        checkpoint[
            "optimizer_state_dict"
        ]
    )

    if (
        scheduler is not None
        and "scheduler_state_dict"
        in checkpoint
    ):
        scheduler.load_state_dict(
            checkpoint[
                "scheduler_state_dict"
            ]
        )

    start_epoch = int(
        checkpoint.get(
            "epoch",
            -1,
        )
    ) + 1

    best_score = float(
        checkpoint.get(
            "best_score",
            float("inf"),
        )
    )

    best_branch_success = float(
        checkpoint.get(
            "best_branch_success",
            -1.0,
        )
    )

    best_demo_key = checkpoint.get(
        "best_demo_key",
        None,
    )

    if best_demo_key is not None:
        best_demo_key = tuple(
            best_demo_key
        )

    return (
        start_epoch,
        best_score,
        best_branch_success,
        best_demo_key,
    )


# =========================================================
# 5. 主程序
# =========================================================
def main():
    cfg = parse_args()

    if not (
        0.0
        <= cfg.pair_fraction
        <= 1.0
    ):
        raise ValueError(
            "--pair_fraction 必须在 [0,1] 内"
        )

    if cfg.epochs <= 0:
        raise ValueError(
            "--epochs 必须 > 0"
        )

    if cfg.scheduler_tmax <= 0:
        raise ValueError(
            "--scheduler_tmax 必须 > 0"
        )

    if not (
        cfg.workspace_z_min
        < cfg.stage_z1
        < cfg.stage_z2
        < cfg.workspace_z_max
    ):
        raise ValueError(
            "Z 分段必须满足: "
            "workspace_z_min < stage_z1 < "
            "stage_z2 < workspace_z_max"
        )

    if (
        cfg.demo_beta_min
        > cfg.demo_beta_max
    ):
        raise ValueError(
            "demo_beta_min 不能大于 demo_beta_max"
        )

    for name in [
        "demo_pos_gate",
        "demo_alpha_gate",
        "demo_beta_gate",
        "demo_gamma_gate",
    ]:
        if getattr(cfg, name) <= 0:
            raise ValueError(
                f"--{name} 必须 > 0"
            )

    set_seed(
        cfg.seed
    )

    if torch.cuda.is_available():
        device = torch.device(
            f"cuda:{cfg.gpu_id}"
        )
    else:
        device = torch.device(
            "cpu"
        )

    final_pair_share = (
        cfg.pair_fraction
        / (1.0 + cfg.pair_fraction)
        * 100.0
        if cfg.pair_fraction > 0
        else 0.0
    )

    print(
        "=" * 88
    )

    print(
        "MagneticLSTMTracker "
        "V2 Physics-Symmetry 6D Pair Augmentation "
        "+ Z-Stage Evaluation"
    )

    print(
        f"device          : {device}"
    )

    print(
        f"dataset_dir     : {cfg.dataset_dir}"
    )

    print(
        f"output_dir      : {cfg.output_dir}"
    )

    print(
        f"seq_len         : {cfg.seq_len}"
    )

    print(
        f"batch_size      : {cfg.batch_size}"
    )

    print(
        f"epochs target   : {cfg.epochs}"
    )

    print(
        f"scheduler T_max : {cfg.scheduler_tmax}"
    )

    print(
        f"pair_fraction   : "
        f"{cfg.pair_fraction:.3f} "
        f"(relative to original batch)"
    )

    print(
        f"final pair share: "
        f"{final_pair_share:.2f}% "
        f"(in augmented batch)"
    )

    print(
        "training loss   : "
        "ONE unified original LossNaive6D"
    )

    print(
        "extra Gamma loss: NONE"
    )

    print(
        f"workspace       : "
        f"Z={cfg.workspace_z_min:.0f}~"
        f"{cfg.workspace_z_max:.0f} mm"
    )

    print(
        f"stage report    : "
        f"[{cfg.workspace_z_min:.0f},{cfg.stage_z1:.0f}) | "
        f"[{cfg.stage_z1:.0f},{cfg.stage_z2:.0f}) | "
        f"[{cfg.stage_z2:.0f},{cfg.workspace_z_max:.0f}] mm"
    )

    print(
        f"demo region     : "
        f"Core Z={cfg.stage_z1:.0f}~{cfg.stage_z2:.0f} mm, "
        f"Beta={cfg.demo_beta_min:.0f}~"
        f"{cfg.demo_beta_max:.0f}°"
    )

    print(
        "demo maturity   : "
        f"pos<={cfg.demo_pos_gate:.1f} mm | "
        f"A<={cfg.demo_alpha_gate:.1f}° | "
        f"B<={cfg.demo_beta_gate:.1f}° | "
        f"G<={cfg.demo_gamma_gate:.1f}°"
    )

    if cfg.resume:
        print(
            f"resume          : {cfg.resume}"
        )
    else:
        print(
            "resume          : NONE (from scratch)"
        )

    print(
        "=" * 88
    )

    # -----------------------------
    # 数据
    # -----------------------------
    train_dataset = MagneticLSTMDataset(
        dir_path=cfg.dataset_dir,
        key_word="train",
        seq_len=cfg.seq_len,
    )

    test_dataset = MagneticLSTMDataset(
        dir_path=cfg.dataset_dir,
        key_word="test",
        seq_len=cfg.seq_len,
    )

    pin_memory = (
        torch.cuda.is_available()
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )

    # -----------------------------
    # 模型
    # -----------------------------
    model = MagneticLSTMTracker(
        seq_len=cfg.seq_len,
        freeze_bn=False,
    ).to(device)

    # -----------------------------
    # Loss：
    # 严格使用 baseline 原 LossNaive6D。
    # -----------------------------
    criterion = LossNaive6D(
        learn_beta=False
    ).to(device)

    # -----------------------------
    # Optimizer / Scheduler
    # -----------------------------
    optimizer = optim.Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters(),
        ),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=cfg.scheduler_tmax,
            eta_min=1e-7,
        )
    )

    # -----------------------------
    # 初始化 / 续训
    # -----------------------------
    if cfg.resume:
        if not os.path.isfile(
            cfg.resume
        ):
            raise FileNotFoundError(
                f"resume checkpoint 不存在: {cfg.resume}"
            )

        (
            start_epoch,
            best_score,
            best_branch_success,
            best_demo_key,
        ) = load_resume_checkpoint(
            resume_path=cfg.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )

        print(
            f"✅ Resume loaded: "
            f"start from Epoch {start_epoch + 1}"
        )

        print(
            f"   restored best_score="
            f"{best_score:.6f} | "
            f"best_branch="
            f"{best_branch_success:.3f}% | "
            f"best_demo_key="
            f"{best_demo_key}"
        )

    else:
        model.apply(
            init_weights
        )

        start_epoch = 0
        best_score = float(
            "inf"
        )
        best_branch_success = -1.0
        best_demo_key = None

        print(
            "✅ 模型结构不变，随机初始化，从头训练"
        )

    if start_epoch >= cfg.epochs:
        print(
            f"当前 checkpoint 已到 Epoch {start_epoch}，"
            f"不小于目标 epochs={cfg.epochs}，无需继续。"
        )
        return

    # -----------------------------
    # Epoch loop
    # -----------------------------
    for epoch in range(
        start_epoch,
        cfg.epochs,
    ):
        print(
            f"\n\n"
            f"################ "
            f"Epoch "
            f"{epoch + 1}/"
            f"{cfg.epochs} "
            f"################"
        )

        train_one_epoch(
            epoch=epoch,
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            seq_length=cfg.seq_len,
            pair_fraction=cfg.pair_fraction,
        )

        metrics = evaluate(
            epoch=epoch,
            model=model,
            test_loader=test_loader,
            device=device,
            seq_length=cfg.seq_len,
            workspace_z_min=cfg.workspace_z_min,
            stage_z1=cfg.stage_z1,
            stage_z2=cfg.stage_z2,
            workspace_z_max=cfg.workspace_z_max,
            demo_beta_min=cfg.demo_beta_min,
            demo_beta_max=cfg.demo_beta_max,
        )

        current_score = metrics[
            "tracking_score"
        ]

        current_branch_success = metrics[
            "branch_success_rate"
        ]

        # 先 scheduler.step()，使所有 checkpoint
        # 保存的 scheduler state 都能直接用于“下一 epoch”续训。
        scheduler.step()

        # -----------------------------
        # best_test_model
        # 与 baseline / V1 的 tracking_score
        # 规则保持一致。
        # -----------------------------
        if (
            current_score
            < best_score
        ):
            best_score = (
                current_score
            )

            save_model(
                output_dir=cfg.output_dir,
                file_name="best_test_model.pt",
                epoch=epoch,
                network=model,
                optimizer=optimizer,
                scheduler=scheduler,
                extra={
                    "experiment": "V2_6D_pair_augmentation",
                    "best_score": best_score,
                    "best_branch_success": best_branch_success,
                    "best_demo_key": best_demo_key,
                    "pair_fraction": cfg.pair_fraction,
                    "scheduler_tmax": cfg.scheduler_tmax,
                    **metrics,
                },
            )

            print(
                f"🌟 Best overall model 更新："
                f"score="
                f"{best_score:.6f}"
            )

        # -----------------------------
        # best_branch_model
        # 与 baseline / V1 规则保持一致。
        # -----------------------------
        if (
            current_branch_success
            > best_branch_success
        ):
            best_branch_success = (
                current_branch_success
            )

            save_model(
                output_dir=cfg.output_dir,
                file_name="best_branch_model.pt",
                epoch=epoch,
                network=model,
                optimizer=optimizer,
                scheduler=scheduler,
                extra={
                    "experiment": "V2_6D_pair_augmentation",
                    "best_score": best_score,
                    "best_branch_success": best_branch_success,
                    "best_demo_key": best_demo_key,
                    "pair_fraction": cfg.pair_fraction,
                    "scheduler_tmax": cfg.scheduler_tmax,
                    **metrics,
                },
            )

            print(
                f"🎯 Best branch model 更新："
                f"success="
                f"{best_branch_success:.3f}%"
            )

        # -----------------------------
        # best_demo_model
        #
        # 先经过“成熟度门槛”，避免 V1 中出现的：
        # >150 很低，但 Alpha/Gamma/Position 还很差，
        # 却永久占住 best_demo 的问题。
        #
        # 通过门槛后，再按：
        # 1) >150 最低
        # 2) branch success 最高
        # 3) Gamma median 最低
        # 4) Position median 最低
        # -----------------------------
        current_demo_mature = (
            demo_is_mature(
                metrics,
                cfg,
            )
        )

        if current_demo_mature:
            current_demo_key = (
                metrics[
                    "demo_normal_severe_180_rate"
                ],
                -metrics[
                    "demo_normal_branch_success"
                ],
                metrics[
                    "demo_normal_gamma_median"
                ],
                metrics[
                    "demo_normal_pos_median"
                ],
            )

            if (
                best_demo_key is None
                or current_demo_key
                < best_demo_key
            ):
                best_demo_key = (
                    current_demo_key
                )

                save_model(
                    output_dir=cfg.output_dir,
                    file_name="best_demo_model.pt",
                    epoch=epoch,
                    network=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    extra={
                        "experiment": "V2_6D_pair_augmentation",
                        "best_score": best_score,
                        "best_branch_success": best_branch_success,
                        "best_demo_key": best_demo_key,
                        "pair_fraction": cfg.pair_fraction,
                        "scheduler_tmax": cfg.scheduler_tmax,
                        "workspace_z_min": cfg.workspace_z_min,
                        "stage_z1": cfg.stage_z1,
                        "stage_z2": cfg.stage_z2,
                        "workspace_z_max": cfg.workspace_z_max,
                        "demo_beta_min": cfg.demo_beta_min,
                        "demo_beta_max": cfg.demo_beta_max,
                        "demo_pos_gate": cfg.demo_pos_gate,
                        "demo_alpha_gate": cfg.demo_alpha_gate,
                        "demo_beta_gate": cfg.demo_beta_gate,
                        "demo_gamma_gate": cfg.demo_gamma_gate,
                        **metrics,
                    },
                )

                print(
                    f"🧪 Best demo model 更新："
                    f">150="
                    f"{metrics['demo_normal_severe_180_rate']:.3f}% | "
                    f"branch="
                    f"{metrics['demo_normal_branch_success']:.3f}% | "
                    f"pos_med="
                    f"{metrics['demo_normal_pos_median']:.3f} mm | "
                    f"A_med="
                    f"{metrics['demo_normal_alpha_median']:.3f}° | "
                    f"B_med="
                    f"{metrics['demo_normal_beta_median']:.3f}° | "
                    f"G_med="
                    f"{metrics['demo_normal_gamma_median']:.3f}°"
                )

        else:
            print(
                "🧪 Demo checkpoint 暂不参与竞争："
                "尚未同时通过成熟度门槛 | "
                f"pos={metrics['demo_normal_pos_median']:.3f}/"
                f"{cfg.demo_pos_gate:.1f} mm | "
                f"A={metrics['demo_normal_alpha_median']:.3f}/"
                f"{cfg.demo_alpha_gate:.1f}° | "
                f"B={metrics['demo_normal_beta_median']:.3f}/"
                f"{cfg.demo_beta_gate:.1f}° | "
                f"G={metrics['demo_normal_gamma_median']:.3f}/"
                f"{cfg.demo_gamma_gate:.1f}°"
            )

        # -----------------------------
        # last_model
        #
        # scheduler 已完成本 epoch 的 step，
        # 所以 resume 后可直接训练下一 epoch。
        # -----------------------------
        save_model(
            output_dir=cfg.output_dir,
            file_name="last_model.pt",
            epoch=epoch,
            network=model,
            optimizer=optimizer,
            scheduler=scheduler,
            extra={
                "experiment": "V2_6D_pair_augmentation",
                "best_score": best_score,
                "best_branch_success": best_branch_success,
                "best_demo_key": best_demo_key,
                "pair_fraction": cfg.pair_fraction,
                "scheduler_tmax": cfg.scheduler_tmax,
                **metrics,
            },
        )

        print(
            f"next_lr="
            f"{optimizer.param_groups[0]['lr']:.8f} | "
            f"best_score="
            f"{best_score:.6f} | "
            f"best_branch="
            f"{best_branch_success:.3f}% | "
            f"best_demo_key="
            f"{best_demo_key}"
        )


if __name__ == "__main__":
    main()
