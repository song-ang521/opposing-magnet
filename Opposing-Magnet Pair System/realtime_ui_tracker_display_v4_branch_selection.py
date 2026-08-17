# -*- coding: utf-8 -*-
"""
realtime_ui_tracker_display_v4_branch_selection.py

本地 Windows 实时推理 + 6DoF 对称分支连续性选择 V4
------------------------------------------
在 V3 原始物理姿态审计基础上，增加“仅针对严格物理等价分支”的连续性选择。

保持不变：
1. 串口协议、75D 读取顺序、背景扣除、单位缩放均不改。
2. fixed reshape 与 seq_len=20 不改。
3. 模型加载、模型原始输出和 CSV 保存链路不改。
4. 不做 Gamma 180°人工修正，不做姿态滤波，不修改模型 RAW 输出。

V4 核心改动：
1. 模型 RAW Alpha/Beta/Gamma、Raw75、Clean75、V3 RAW 审计全部保留不变。
2. 对每帧构造两个严格物理等价候选：A=(Xt,Yt,Zt)，B=(-Xt,-Yt,Zt)。
3. 从第二帧开始，以“相对上一帧已选姿态的 SO(3) 跳变最小”为准选择 A/B。
4. 首帧在竖直实验模式下优先选择 Yt_z>=0 的等价分支，仅用于确定初始表示。
5. 右侧 3D 显示 SELECTED 分支；不做任何低通、均值、SLERP 等姿态滤波。
6. CSV 同时保存 RAW 与 SELECTED 姿态、候选跳变、分支选择和修正后 jump，用于定量验证。
7. +26° 仍只作为世界 Z 轴 UI 显示零位，不参与 branch 选择。
"""

import os
import sys
import time
import struct
import threading
import datetime
import json
from queue import Queue, Empty
from collections import deque

import numpy as np

from PyQt5.QtWidgets import QApplication, QMainWindow, QHBoxLayout, QWidget, QLabel
from PyQt5.QtCore import QThread, pyqtSignal
import pyqtgraph as pg
import pyqtgraph.opengl as gl

import torch
import torch.nn.functional as F
import serial

from model import MagneticLSTMTracker
from utils.layer_op import transfer_model


# ============================================================
# 0. 本地配置：平时只需要改这里
# ============================================================

# 你的本地串口
LOCAL_PORT = "COM8"

# 你的本地模型
LOCAL_MODEL_PATH = (
    r"C:\Users\songangwork.DESKTOP-E7SDGCJ\Desktop\Opposing-Magnet"
    r"\Opposing-Magnet Pair System\results\opposing-magne_10mm"
    r"\best_branch_model.pt"
)

# 新 fixedreshape / PairLoss V1 / PairAugment V2:
#     "fixed"
#
# 只有最早那个直接 view(...,3,5,5) 训练的旧 baseline 才使用:
#     "legacy"
RESHAPE_MODE = "fixed"

SEQ_LEN = 20

# 采集前磁铁远离板子，取多少帧做背景
CALIBRATION_FRAMES = 50

# 归一化之后最后一帧 |B| 总和小于该值，认为无有效磁体
FIELD_THRESHOLD = 0.1

# 连续多少个低场 packet 后清空 LSTM 窗口
LOW_FIELD_CLEAR_FRAMES = 3

# Gamma jump 审计阈值
GAMMA_JUMP_WARN = 120.0
GAMMA_JUMP_SEVERE = 150.0

# ------------------------------------------------------------
# UI-only 显示配置
# ------------------------------------------------------------
# 重要：这个 26° 不再加到 Gamma 上。
# 先用原始 Alpha/Beta/Gamma 得到 Xt/Yt/Zt，再把整个三维姿态
# 绕“世界坐标 Z 轴”刚性旋转 26°。因此它只负责显示零位对齐，
# 不改变 raw pose，也不会改变任意两帧之间的 3D 夹角。
APPLY_WORLD_YAW_DISPLAY_OFFSET = True
WORLD_YAW_DISPLAY_OFFSET_DEG = 26.0

# 完整姿态审计阈值（只做报警/记录，不修正模型输出）
PAIR_HEADING_JUMP_WARN_DEG = 45.0
POSE_FRAME_JUMP_WARN_DEG = 45.0
YT_VECTOR_JUMP_WARN_DEG = 90.0
UPRIGHT_TILT_WARN_DEG = 25.0

# 当前真实实验：磁铁竖直放在定位板上，只做板面内旋转。
# 以后如果做任意 6DoF 倾斜实验，把它改成 False，避免 Tilt 报警。
UPRIGHT_EXPERIMENT_MODE = True

# 与数据生成器 / magnet_model 的真实几何一致：
# r=5 mm, h=10 mm, 两磁铁中心距 D=r1+r2=10 mm。
MAGNET_RADIUS_MM = 5.0
MAGNET_HEIGHT_MM = 10.0
MAGNET_CENTER_DISTANCE_MM = 10.0

# 左侧轨迹最多保留的显示点数，只影响 UI。
TRAJECTORY_MAX_POINTS = 500

# 队列最多积压几个 packet
QUEUE_SIZE = 5

# ------------------------------------------------------------
# V4：严格物理等价分支连续性选择
# ------------------------------------------------------------
# 只允许在 A=(Xt,Yt,Zt) 与 B=(-Xt,-Yt,Zt) 两个“同磁场严格等价”状态间选择。
# 不允许为了让曲线好看而任意给 Gamma 加/减 180°。
BRANCH_SELECTION_ENABLED = True

# 首帧没有历史可比较。当前竖直实验下，优先把 Yt 选到 +Z 半球作为初始表示。
# 后续帧不再强制半球，只按 SO(3) 连续性选择，因此不会在穿越赤道时人工翻转。
BRANCH_INIT_POSITIVE_YT_Z_WHEN_UPRIGHT = True


# ============================================================
# 1. 工具函数
# ============================================================

def circular_delta_deg(current_deg, previous_deg):
    """
    最短圆周角差，输出范围 [-180, 180)
    例如：
      -179 -> +179 = -2°
      +79  -> -98  = -177°
    """
    return (float(current_deg) - float(previous_deg) + 180.0) % 360.0 - 180.0



def _normalize_vec3(vec, eps=1e-12):
    """把 3D 向量归一化；仅用于 UI 几何。"""
    vec = np.asarray(vec, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        raise ValueError(f"无法归一化近零向量: {vec}")
    return vec / norm


def pose_axes_from_tracker(alpha_deg, beta_deg, gamma_deg):
    """
    严格复用 magnet_model.py 的姿态几何定义。

    输入：
        alpha, beta, gamma，单位 deg。

    返回：
        Xt : 两个磁铁中心连线方向（Magnet 1 -> 正 Xt；Magnet 2 -> 负 Xt）
        Yt : Magnet 2 的磁矩方向；Magnet 1 的磁矩为 -Yt
        Zt : Xt × Yt，仅用于辅助显示

    注意：
        这不是普通 Rx/Ry/Rz Euler 连乘。
        Gamma 是绕 Yt 对 Xt0 做 Rodrigues 旋转。
    """
    alpha = np.deg2rad(float(alpha_deg))
    beta = np.deg2rad(float(beta_deg))
    gamma = np.deg2rad(float(gamma_deg))

    # 与 magnet_model.py 完全相同的 Yt 定义
    Yt = np.array([
        np.sin(beta) * np.cos(alpha),
        np.sin(beta) * np.sin(alpha),
        np.cos(beta),
    ], dtype=np.float64)
    Yt = _normalize_vec3(Yt)

    # 与 magnet_model.py 完全相同的 Xt0 定义
    Xt0 = np.array([
        np.cos(alpha) * np.cos(beta),
        np.sin(alpha) * np.cos(beta),
        -np.sin(beta),
    ], dtype=np.float64)
    Xt0 = _normalize_vec3(Xt0)

    # Rodrigues: Xt0 绕 Yt 旋转 gamma
    k = Yt
    v = Xt0
    Xt = (
        v * np.cos(gamma)
        + np.cross(k, v) * np.sin(gamma)
        + k * np.dot(k, v) * (1.0 - np.cos(gamma))
    )
    Xt = _normalize_vec3(Xt)

    # 右手系辅助轴；数值上再次正交化，避免长期显示中的浮点漂移。
    Zt = _normalize_vec3(np.cross(Xt, Yt))
    Yt = _normalize_vec3(np.cross(Zt, Xt))

    return Xt, Yt, Zt


def rotation_matrix_world_z(angle_deg):
    """世界坐标 Z 轴刚性旋转矩阵；仅用于 UI 零位对齐。"""
    a = np.deg2rad(float(angle_deg))
    c = float(np.cos(a))
    s = float(np.sin(a))
    return np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def rotate_pose_axes_for_display(Xt, Yt, Zt):
    """
    对完整 Xt/Yt/Zt 做统一的世界 Z 轴显示旋转。
    这是纯坐标显示变换：保持长度、正交性以及帧间夹角不变。
    """
    if not APPLY_WORLD_YAW_DISPLAY_OFFSET:
        return Xt.copy(), Yt.copy(), Zt.copy()

    Rz = rotation_matrix_world_z(WORLD_YAW_DISPLAY_OFFSET_DEG)
    return (
        _normalize_vec3(Rz @ Xt),
        _normalize_vec3(Rz @ Yt),
        _normalize_vec3(Rz @ Zt),
    )


def vector_angle_deg(a, b, undirected=False):
    """两个 3D 单位方向的夹角。undirected=True 时把 ±axis 视为同一几何轴。"""
    a = _normalize_vec3(a)
    b = _normalize_vec3(b)
    dot = float(np.dot(a, b))
    if undirected:
        dot = abs(dot)
    dot = float(np.clip(dot, -1.0, 1.0))
    return float(np.rad2deg(np.arccos(dot)))


def pair_heading_deg(Xt):
    """Xt 在定位板 XY 平面的有向角，范围 [-180, 180)。"""
    Xt = _normalize_vec3(Xt)
    xy_norm = float(np.hypot(Xt[0], Xt[1]))
    if xy_norm < 1e-10:
        return np.nan
    return float(np.rad2deg(np.arctan2(Xt[1], Xt[0])))


def tilt_from_vertical_deg(Yt):
    """
    圆柱几何轴偏离竖直方向的角度，范围 [0, 90]。
    使用 abs(Yt_z)，所以 +Z / -Z 都表示“竖直”，不会把极性翻转误报为 180° 倾倒。
    """
    Yt = _normalize_vec3(Yt)
    return float(np.rad2deg(np.arccos(np.clip(abs(Yt[2]), 0.0, 1.0))))


def pose_frame_matrix(Xt, Yt, Zt):
    """以 Xt/Yt/Zt 为列向量构造右手正交姿态矩阵。"""
    return np.column_stack([
        _normalize_vec3(Xt),
        _normalize_vec3(Yt),
        _normalize_vec3(Zt),
    ])


def pose_frame_jump_deg(prev_Xt, prev_Yt, prev_Zt, Xt, Yt, Zt):
    """相邻两帧完整姿态的 SO(3) 测地旋转角，范围 [0,180]。"""
    R_prev = pose_frame_matrix(prev_Xt, prev_Yt, prev_Zt)
    R_curr = pose_frame_matrix(Xt, Yt, Zt)
    R_rel = R_prev.T @ R_curr
    cos_angle = float(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.rad2deg(np.arccos(cos_angle)))


def wrap_angle_deg(angle_deg):
    """把角度映射到 [-180, 180)。"""
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def symmetry_equivalent_pose_axes(Xt, Yt, Zt):
    """
    对称对置、两个磁铁完全相同时的严格同场等价分支：
        (Xt, Yt, Zt) <-> (-Xt, -Yt, Zt)

    这等价于交换 Magnet 1 / Magnet 2 的身份；物理磁场总和不变。
    注意：这不是“随意 Gamma+180°”。
    """
    return (
        -_normalize_vec3(Xt),
        -_normalize_vec3(Yt),
        _normalize_vec3(Zt),
    )


def symmetry_equivalent_angles(alpha_deg, beta_deg, gamma_deg):
    """
    与 symmetry_equivalent_pose_axes 对应的一组角度表示：
        alpha' = alpha + 180°
        beta'  = 180° - beta
        gamma' = 180° - gamma
    最终统一 wrap 到 [-180,180)。
    """
    return (
        wrap_angle_deg(float(alpha_deg) + 180.0),
        wrap_angle_deg(180.0 - float(beta_deg)),
        wrap_angle_deg(180.0 - float(gamma_deg)),
    )


def select_physical_symmetry_branch(
    raw_Xt,
    raw_Yt,
    raw_Zt,
    alpha_deg,
    beta_deg,
    gamma_deg,
    prev_selected_axes=None,
):
    """
    在两个严格物理等价候选中选择与上一帧最连续的一个。

    返回 dict：
      branch: "RAW" 或 "SYM"
      Xt/Yt/Zt: 选中的物理轴
      alpha/beta/gamma: 与选中轴对应的角度表示
      raw_candidate_jump_deg / sym_candidate_jump_deg:
          两个候选相对上一帧 SELECTED 姿态的 SO(3) 跳变
      selected_jump_deg:
          实际选中候选的跳变

    重要：没有滤波，也没有修改模型 RAW 输出。
    """
    raw_axes = (
        _normalize_vec3(raw_Xt),
        _normalize_vec3(raw_Yt),
        _normalize_vec3(raw_Zt),
    )
    sym_axes = symmetry_equivalent_pose_axes(*raw_axes)

    if not BRANCH_SELECTION_ENABLED:
        branch = "RAW"
        raw_jump = np.nan
        sym_jump = np.nan
    elif prev_selected_axes is None:
        # 首帧没有连续性依据。竖直实验时只做一次确定性初始化。
        use_sym = bool(
            UPRIGHT_EXPERIMENT_MODE
            and BRANCH_INIT_POSITIVE_YT_Z_WHEN_UPRIGHT
            and raw_axes[1][2] < 0.0
        )
        branch = "SYM" if use_sym else "RAW"
        raw_jump = np.nan
        sym_jump = np.nan
    else:
        prev_Xt, prev_Yt, prev_Zt = prev_selected_axes
        raw_jump = pose_frame_jump_deg(
            prev_Xt, prev_Yt, prev_Zt,
            raw_axes[0], raw_axes[1], raw_axes[2],
        )
        sym_jump = pose_frame_jump_deg(
            prev_Xt, prev_Yt, prev_Zt,
            sym_axes[0], sym_axes[1], sym_axes[2],
        )
        branch = "SYM" if sym_jump < raw_jump else "RAW"

    if branch == "SYM":
        selected_axes = sym_axes
        sel_alpha, sel_beta, sel_gamma = symmetry_equivalent_angles(
            alpha_deg, beta_deg, gamma_deg
        )
        selected_jump = sym_jump
    else:
        selected_axes = raw_axes
        sel_alpha = float(alpha_deg)
        sel_beta = float(beta_deg)
        sel_gamma = float(gamma_deg)
        selected_jump = raw_jump

    return {
        "branch": branch,
        "correction_applied": int(branch == "SYM"),
        "Xt": selected_axes[0],
        "Yt": selected_axes[1],
        "Zt": selected_axes[2],
        "alpha": float(sel_alpha),
        "beta": float(sel_beta),
        "gamma": float(sel_gamma),
        "raw_candidate_jump_deg": raw_jump,
        "sym_candidate_jump_deg": sym_jump,
        "selected_jump_deg": selected_jump,
    }


def axis_angle_from_positive_z(target_axis):
    """
    求把局部 +Z 轴旋转到 target_axis 的 axis-angle。
    GLMeshItem 的 cylinder 默认沿局部 +Z 方向生成，因此可用该变换
    让圆柱几何轴与物理 Yt 对齐。
    """
    target = _normalize_vec3(target_axis)
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    dot = float(np.clip(np.dot(z_axis, target), -1.0, 1.0))

    if dot > 1.0 - 1e-10:
        return 0.0, np.array([1.0, 0.0, 0.0], dtype=np.float64)

    if dot < -1.0 + 1e-10:
        return 180.0, np.array([1.0, 0.0, 0.0], dtype=np.float64)

    axis = _normalize_vec3(np.cross(z_axis, target))
    angle_deg = float(np.rad2deg(np.arccos(dot)))
    return angle_deg, axis


def reshape_real_frame(data_clean, mode="fixed"):
    """
    串口 75 维约定：
      [Bx0, By0, Bz0, Bx1, By1, Bz1, ..., Bx24, By24, Bz24]

    fixed:
      75 -> [5,5,3] -> transpose -> [3,5,5]
      对应我们后来修正后的训练代码。

    legacy:
      75 -> [3,5,5]
      只对应最早旧训练代码。

    实机假设 MCU 输出单位为 mG，因此 /10000.0。
    """
    data_clean = np.asarray(data_clean, dtype=np.float32)

    if data_clean.shape != (75,):
        raise ValueError(f"期望 75D，实际 shape={data_clean.shape}")

    if mode == "fixed":
        frame = data_clean.reshape(5, 5, 3).transpose(2, 0, 1)

    elif mode == "legacy":
        frame = data_clean.reshape(3, 5, 5)

    else:
        raise ValueError(f"未知 RESHAPE_MODE={mode}")

    return np.ascontiguousarray(frame / 10000.0, dtype=np.float32)


def sensor_column_names(prefix):
    cols = []
    for i in range(25):
        cols += [
            f"{prefix}_Bx{i:02d}_mG",
            f"{prefix}_By{i:02d}_mG",
            f"{prefix}_Bz{i:02d}_mG",
        ]
    return cols


# ============================================================
# 2. 后台实时串口 + LSTM 推理
# ============================================================

class RealtimeInferenceWorker(QThread):

    # X, Y, Z, Alpha, Beta, Gamma
    data_ready = pyqtSignal(float, float, float, float, float, float)

    status_ready = pyqtSignal(str)
    continuity_reset = pyqtSignal()

    def __init__(
        self,
        port_name=LOCAL_PORT,
        model_path=LOCAL_MODEL_PATH,
        seq_len=SEQ_LEN,
        reshape_mode=RESHAPE_MODE,
    ):
        super().__init__()

        self.port_name = port_name
        self.model_path = model_path
        self.seq_len = seq_len
        self.reshape_mode = reshape_mode

        self.running = True

        # ---------------- 串口 / 队列 ----------------
        self.queue = Queue(maxsize=QUEUE_SIZE)
        self.window_buffer = deque(maxlen=self.seq_len)

        self.m_serial = None
        self.read_t = None

        # PC 侧 packet 编号
        self.rx_packet_id = 0
        self.last_consumed_packet_id = None

        self.dropped_packets = 0
        self.serial_errors = 0
        self.struct_errors = 0
        self.sequence_resets = 0

        # ---------------- 背景 ----------------
        self.geo_cnt = 0
        self.geo_data = np.zeros(75, dtype=np.float64)

        self.low_field_streak = 0
        self.low_field_frames = 0

        # ---------------- 模型 ----------------
        self.device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )

        self.model = MagneticLSTMTracker(
            seq_len=self.seq_len
        ).to(self.device)

        self.cali_flag = torch.tensor(
            [False],
            dtype=torch.bool,
            device=self.device,
        )

        self.checkpoint_epoch = None

        # ---------------- Gamma 审计 ----------------
        self.prev_gamma = None
        self.jump120_count = 0
        self.jump150_count = 0

        # ---------------- 完整物理姿态审计 ----------------
        self.prev_pose_xt = None
        self.prev_pose_yt = None
        self.prev_pose_zt = None
        self.prev_pair_heading = None
        self.pose_jump_warn_count = 0
        self.heading_jump_warn_count = 0
        self.yt_vector_jump_warn_count = 0
        self.yt_polarity_flip_count = 0

        # ---------------- V4：SELECTED 分支状态 ----------------
        self.prev_selected_xt = None
        self.prev_selected_yt = None
        self.prev_selected_zt = None
        self.prev_selected_heading = None
        self.prev_selected_gamma = None
        self.selected_gamma_continuous = None
        self.prev_branch_choice = None

        self.branch_corrected_frames = 0
        self.branch_choice_changes = 0
        self.selected_pose_jump_warn_count = 0

        # ---------------- 时间 ----------------
        self.total_frames = 0
        self.log_start_time = None
        self.prev_logged_rx_time = None

        # ---------------- 日志 ----------------
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.log_dir = os.path.join(
            script_dir,
            "results",
            "online_logs"
        )
        os.makedirs(self.log_dir, exist_ok=True)

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        self.log_filename = os.path.join(
            self.log_dir,
            f"live_track_branch_v4_{timestamp}.csv"
        )

        self.meta_filename = os.path.join(
            self.log_dir,
            f"live_track_branch_v4_{timestamp}_meta.json"
        )

    # --------------------------------------------------------
    # 日志
    # --------------------------------------------------------

    def build_csv_header(self):
        columns = [
            "Frame",
            "RxPacketId",
            "Time_s",
            "Dt_ms",
            "FieldStrength",
            "X_mm",
            "Y_mm",
            "Z_mm",
            "Alpha_deg",
            "Beta_deg",
            "Gamma_deg",
            "GammaDeltaCircular_deg",
            "GammaJump120",
            "GammaJump150",
            "PairHeading_deg",
            "PairHeadingDeltaCircular_deg",
            "TiltFromVertical_deg",
            "XtJump_deg",
            "YtVectorJump_deg",
            "YtAxisJump_deg",
            "PoseFrameJump_deg",
            "YtPolarityZ",
            "YtPolarityFlip",
            "PairHeadingJumpWarn",
            "PoseFrameJumpWarn",
            "YtVectorJumpWarn",
            # V4 SELECTED branch diagnostics
            "BranchChosen",
            "BranchCorrectionApplied",
            "BranchChoiceChanged",
            "CandidateRawJumpToPrevSelected_deg",
            "CandidateSymJumpToPrevSelected_deg",
            "SelectedAlpha_deg",
            "SelectedBeta_deg",
            "SelectedGamma_deg",
            "SelectedGammaDeltaCircular_deg",
            "SelectedGammaContinuous_deg",
            "SelectedPairHeading_deg",
            "SelectedPairHeadingDeltaCircular_deg",
            "SelectedXtJump_deg",
            "SelectedYtVectorJump_deg",
            "SelectedYtAxisJump_deg",
            "SelectedPoseFrameJump_deg",
            "SelectedPoseFrameJumpWarn",
            "DroppedPacketsTotal",
            "SerialErrorsTotal",
            "StructErrorsTotal",
            "SequenceResetsTotal",
        ]

        columns += sensor_column_names("Raw")
        columns += sensor_column_names("Clean")

        return columns

    def prepare_log(self):
        with open(
            self.log_filename,
            "w",
            encoding="utf-8",
            newline=""
        ) as f:
            f.write(",".join(self.build_csv_header()) + "\n")

        self.write_metadata(final=False)

    def write_metadata(self, final=False):
        meta = {
            "model_path": self.model_path,
            "checkpoint_epoch": self.checkpoint_epoch,
            "port": self.port_name,
            "device": str(self.device),
            "seq_len": self.seq_len,
            "reshape_mode": self.reshape_mode,
            "reshape_rule": (
                "75 -> 5x5x3 -> 3x5x5"
                if self.reshape_mode == "fixed"
                else "75 -> 3x5x5 legacy"
            ),
            "real_input_unit_assumption": "mG",
            "real_input_scale": "/10000",
            "calibration_frames": CALIBRATION_FRAMES,
            "field_threshold": FIELD_THRESHOLD,
            "gamma_jump_warn_deg": GAMMA_JUMP_WARN,
            "gamma_jump_severe_deg": GAMMA_JUMP_SEVERE,
            "display_world_z_offset_deg": (
                WORLD_YAW_DISPLAY_OFFSET_DEG
                if APPLY_WORLD_YAW_DISPLAY_OFFSET
                else 0.0
            ),
            "pair_heading_jump_warn_deg": PAIR_HEADING_JUMP_WARN_DEG,
            "pose_frame_jump_warn_deg": POSE_FRAME_JUMP_WARN_DEG,
            "yt_vector_jump_warn_deg": YT_VECTOR_JUMP_WARN_DEG,
            "upright_tilt_warn_deg": UPRIGHT_TILT_WARN_DEG,
            "upright_experiment_mode": UPRIGHT_EXPERIMENT_MODE,
            "raw_pose_filter": "NONE",
            "branch_selection_enabled": BRANCH_SELECTION_ENABLED,
            "branch_symmetry": "(Xt,Yt,Zt) <-> (-Xt,-Yt,Zt)",
            "branch_selection_rule": "min SO(3) jump to previous SELECTED pose",
            "branch_initialization": (
                "upright first frame prefers Yt_z>=0"
                if (UPRIGHT_EXPERIMENT_MODE and BRANCH_INIT_POSITIVE_YT_Z_WHEN_UPRIGHT)
                else "first frame keeps RAW branch"
            ),
            "selected_pose_filter": "NONE",
            "background_mG": (
                self.geo_data.tolist()
                if self.geo_cnt >= CALIBRATION_FRAMES
                else None
            ),
            "stats": {
                "rx_packets": self.rx_packet_id,
                "inference_frames": self.total_frames,
                "dropped_packets": self.dropped_packets,
                "serial_errors": self.serial_errors,
                "struct_errors": self.struct_errors,
                "sequence_resets": self.sequence_resets,
                "low_field_frames": self.low_field_frames,
                "gamma_jump120": self.jump120_count,
                "gamma_jump150": self.jump150_count,
                "pair_heading_jump_warn": self.heading_jump_warn_count,
                "pose_frame_jump_warn": self.pose_jump_warn_count,
                "yt_vector_jump_warn": self.yt_vector_jump_warn_count,
                "yt_polarity_flip": self.yt_polarity_flip_count,
                "branch_corrected_frames": self.branch_corrected_frames,
                "branch_choice_changes": self.branch_choice_changes,
                "selected_pose_jump_warn": self.selected_pose_jump_warn_count,
            },
            "final": final,
        }

        try:
            with open(
                self.meta_filename,
                "w",
                encoding="utf-8"
            ) as f:
                json.dump(
                    meta,
                    f,
                    ensure_ascii=False,
                    indent=2
                )
        except Exception:
            pass

    # --------------------------------------------------------
    # 模型
    # --------------------------------------------------------

    def load_model(self):

        if not os.path.exists(self.model_path):
            self.status_ready.emit(
                f"[错误] 找不到模型：{self.model_path}"
            )
            return False

        try:
            # 保留你本地原程序能工作的 transfer_model
            self.model = transfer_model(
                self.model_path,
                self.model,
                self.device
            )

            self.model.eval()

            # 仅尝试读取 epoch，不影响模型加载
            try:
                checkpoint = torch.load(
                    self.model_path,
                    map_location="cpu"
                )

                if (
                    isinstance(checkpoint, dict)
                    and "epoch" in checkpoint
                ):
                    # 训练脚本通常保存 0-based epoch
                    self.checkpoint_epoch = int(
                        checkpoint["epoch"]
                    ) + 1

            except Exception:
                self.checkpoint_epoch = None

            self.status_ready.emit(
                "[*] ✅ 模型加载成功 | "
                f"device={self.device} | "
                f"epoch={self.checkpoint_epoch}"
            )

            self.status_ready.emit(
                "[*] 模型路径: "
                f"{self.model_path}"
            )

            self.status_ready.emit(
                "[*] 输入排列: "
                f"{self.reshape_mode}"
            )

            return True

        except Exception as e:
            self.status_ready.emit(
                f"[错误] 模型加载失败: {type(e).__name__}: {e}"
            )
            return False

    # --------------------------------------------------------
    # 串口
    # --------------------------------------------------------

    def open_serial(self):
        try:
            self.m_serial = serial.Serial(
                self.port_name,
                115200,
                timeout=1
            )

            if self.m_serial.isOpen():
                self.status_ready.emit(
                    f"[*] ✅ 成功连接串口: {self.port_name}"
                )

                self.m_serial.write(
                    "Run Ascii\r\n".encode("utf-8")
                )

                return True

            return False

        except Exception as e:
            self.status_ready.emit(
                f"[错误] 串口打开失败: {e}"
            )
            return False

    def serial_read_task(self):

        buffer = b""
        sync_word = b"\xde\xad\xbe\xef"
        frame_size = 300

        while self.running:

            try:
                if self.m_serial is None:
                    time.sleep(0.01)
                    continue

                if self.m_serial.in_waiting > 0:
                    buffer += self.m_serial.read(
                        self.m_serial.in_waiting
                    )
                else:
                    time.sleep(0.001)
                    continue

                while True:

                    idx = buffer.find(sync_word)

                    if idx == -1:
                        buffer = (
                            buffer[-3:]
                            if len(buffer) >= 3
                            else buffer
                        )
                        break

                    if len(buffer) < idx + 4 + frame_size:
                        break

                    frame_bytes = buffer[
                        idx + 4:
                        idx + 4 + frame_size
                    ]

                    buffer = buffer[
                        idx + 4 + frame_size:
                    ]

                    try:
                        floats = struct.unpack(
                            "<75f",
                            frame_bytes
                        )

                    except struct.error:
                        self.struct_errors += 1
                        continue

                    self.rx_packet_id += 1

                    packet = (
                        self.rx_packet_id,
                        time.perf_counter(),
                        floats
                    )

                    # 队列满：丢最老 packet，并记录
                    if self.queue.full():
                        try:
                            self.queue.get_nowait()
                            self.dropped_packets += 1
                        except Empty:
                            pass

                    self.queue.put(packet)

            except Exception as e:

                self.serial_errors += 1

                if (
                    self.serial_errors <= 3
                    or self.serial_errors % 50 == 0
                ):
                    self.status_ready.emit(
                        "[串口异常] "
                        f"{type(e).__name__}: {e} | "
                        f"累计={self.serial_errors}"
                    )

                time.sleep(0.005)

    # --------------------------------------------------------
    # LSTM 输入
    # --------------------------------------------------------

    def clear_window(self, reason):
        if len(self.window_buffer) > 0:
            self.window_buffer.clear()
            self.sequence_resets += 1

            # 序列连续性已经断开：后续第一帧不能再和断开前的姿态做 jump 比较。
            # 这里只重置审计状态，不改变任何模型输入或预测值。
            self.prev_gamma = None
            self.prev_pose_xt = None
            self.prev_pose_yt = None
            self.prev_pose_zt = None
            self.prev_pair_heading = None

            self.prev_selected_xt = None
            self.prev_selected_yt = None
            self.prev_selected_zt = None
            self.prev_selected_heading = None
            self.prev_selected_gamma = None
            self.selected_gamma_continuous = None
            self.prev_branch_choice = None

            self.continuity_reset.emit()

            self.status_ready.emit(
                "[*] LSTM窗口清空: "
                f"{reason} | "
                f"累计={self.sequence_resets}"
            )

    def get_tensor_data(self):

        try:
            packet_id, rx_time, floats_tuple = self.queue.get(
                timeout=0.05
            )

        except Empty:
            return None

        # ---------- 检测串口队列丢帧 ----------
        if self.last_consumed_packet_id is not None:

            gap = packet_id - self.last_consumed_packet_id

            if gap != 1:
                self.clear_window(
                    f"packet gap={gap}"
                )

        self.last_consumed_packet_id = packet_id

        data_raw = np.asarray(
            floats_tuple,
            dtype=np.float64
        )

        if data_raw.shape != (75,):
            self.struct_errors += 1
            return None

        # ---------- 50帧底噪 ----------
        if self.geo_cnt < CALIBRATION_FRAMES:

            self.geo_data += data_raw
            self.geo_cnt += 1

            if self.geo_cnt == CALIBRATION_FRAMES:

                self.geo_data /= float(
                    CALIBRATION_FRAMES
                )

                self.window_buffer.clear()

                self.status_ready.emit(
                    "[*] ✅ 动态环境底噪校准完成！"
                )

                self.write_metadata(
                    final=False
                )

            return None

        # ---------- 去背景 ----------
        data_clean = data_raw - self.geo_data

        # ---------- 正确 reshape ----------
        frame_shaped = reshape_real_frame(
            data_clean,
            mode=self.reshape_mode
        )

        field_strength = float(
            np.sum(np.abs(frame_shaped))
        )

        # ---------- 低场不进入 LSTM ----------
        if field_strength < FIELD_THRESHOLD:

            self.low_field_frames += 1
            self.low_field_streak += 1

            if self.low_field_streak >= LOW_FIELD_CLEAR_FRAMES:
                self.clear_window(
                    "连续低场"
                )

            return None

        self.low_field_streak = 0

        # ---------- 有效连续帧 ----------
        self.window_buffer.append(
            frame_shaped
        )

        if len(self.window_buffer) < self.seq_len:
            return None

        sequence_np = np.stack(
            self.window_buffer,
            axis=0
        )

        tensor_data = torch.from_numpy(
            sequence_np
        ).unsqueeze(0).float()

        return {
            "tensor": tensor_data,
            "raw": data_raw,
            "clean": data_clean,
            "packet_id": packet_id,
            "rx_time": rx_time,
            "field_strength": field_strength,
        }

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    def write_log_row(
        self,
        log_file,
        packet,
        pos,
        alpha,
        beta,
        gamma,
    ):

        rx_time = packet["rx_time"]

        if self.log_start_time is None:
            self.log_start_time = rx_time

        time_s = rx_time - self.log_start_time

        if self.prev_logged_rx_time is None:
            dt_ms = np.nan
        else:
            dt_ms = (
                rx_time - self.prev_logged_rx_time
            ) * 1000.0

        self.prev_logged_rx_time = rx_time

        # ---------- Gamma circular delta ----------
        if self.prev_gamma is None:

            gamma_delta = np.nan
            jump120 = 0
            jump150 = 0

        else:

            gamma_delta = circular_delta_deg(
                gamma,
                self.prev_gamma
            )

            jump120 = int(
                abs(gamma_delta)
                >= GAMMA_JUMP_WARN
            )

            jump150 = int(
                abs(gamma_delta)
                >= GAMMA_JUMP_SEVERE
            )

            self.jump120_count += jump120
            self.jump150_count += jump150

        self.prev_gamma = gamma

        # ---------- 完整物理姿态审计（全部使用模型原始角度） ----------
        Xt, Yt, Zt = pose_axes_from_tracker(alpha, beta, gamma)
        pair_heading = pair_heading_deg(Xt)
        tilt_vertical = tilt_from_vertical_deg(Yt)
        yt_polarity_z = 1 if Yt[2] >= 0.0 else -1

        if self.prev_pose_xt is None:
            heading_delta = np.nan
            xt_jump = np.nan
            yt_vector_jump = np.nan
            yt_axis_jump = np.nan
            pose_jump = np.nan
            yt_polarity_flip = 0
            heading_jump_warn = 0
            pose_jump_warn = 0
            yt_vector_jump_warn = 0
        else:
            if self.prev_pair_heading is None or np.isnan(pair_heading):
                heading_delta = np.nan
            else:
                heading_delta = circular_delta_deg(
                    pair_heading,
                    self.prev_pair_heading,
                )

            xt_jump = vector_angle_deg(self.prev_pose_xt, Xt)
            yt_vector_jump = vector_angle_deg(self.prev_pose_yt, Yt)
            yt_axis_jump = vector_angle_deg(
                self.prev_pose_yt,
                Yt,
                undirected=True,
            )
            pose_jump = pose_frame_jump_deg(
                self.prev_pose_xt,
                self.prev_pose_yt,
                self.prev_pose_zt,
                Xt,
                Yt,
                Zt,
            )

            # “极性翻转”：Yt 方向翻到反半球，但圆柱几何轴本身仍较接近。
            yt_polarity_flip = int(
                np.dot(self.prev_pose_yt, Yt) < 0.0
                and yt_axis_jump <= UPRIGHT_TILT_WARN_DEG
            )
            heading_jump_warn = int(
                not np.isnan(heading_delta)
                and abs(heading_delta) >= PAIR_HEADING_JUMP_WARN_DEG
            )
            pose_jump_warn = int(
                pose_jump >= POSE_FRAME_JUMP_WARN_DEG
            )
            yt_vector_jump_warn = int(
                yt_vector_jump >= YT_VECTOR_JUMP_WARN_DEG
            )

            self.heading_jump_warn_count += heading_jump_warn
            self.pose_jump_warn_count += pose_jump_warn
            self.yt_vector_jump_warn_count += yt_vector_jump_warn
            self.yt_polarity_flip_count += yt_polarity_flip

        self.prev_pose_xt = Xt.copy()
        self.prev_pose_yt = Yt.copy()
        self.prev_pose_zt = Zt.copy()
        self.prev_pair_heading = (
            None if np.isnan(pair_heading) else float(pair_heading)
        )

        # ---------- V4：严格物理等价分支连续性选择 ----------
        prev_selected_axes = None
        if self.prev_selected_xt is not None:
            prev_selected_axes = (
                self.prev_selected_xt,
                self.prev_selected_yt,
                self.prev_selected_zt,
            )

        selected = select_physical_symmetry_branch(
            Xt, Yt, Zt,
            alpha, beta, gamma,
            prev_selected_axes=prev_selected_axes,
        )

        sel_Xt = selected["Xt"]
        sel_Yt = selected["Yt"]
        sel_Zt = selected["Zt"]
        sel_alpha = selected["alpha"]
        sel_beta = selected["beta"]
        sel_gamma = selected["gamma"]
        candidate_raw_jump = selected["raw_candidate_jump_deg"]
        candidate_sym_jump = selected["sym_candidate_jump_deg"]
        selected_pose_jump = selected["selected_jump_deg"]

        branch_choice_changed = int(
            self.prev_branch_choice is not None
            and selected["branch"] != self.prev_branch_choice
        )
        if selected["correction_applied"]:
            self.branch_corrected_frames += 1
        if branch_choice_changed:
            self.branch_choice_changes += 1

        selected_heading = pair_heading_deg(sel_Xt)

        if self.prev_selected_xt is None:
            selected_heading_delta = np.nan
            selected_xt_jump = np.nan
            selected_yt_vector_jump = np.nan
            selected_yt_axis_jump = np.nan
        else:
            if self.prev_selected_heading is None or np.isnan(selected_heading):
                selected_heading_delta = np.nan
            else:
                selected_heading_delta = circular_delta_deg(
                    selected_heading,
                    self.prev_selected_heading,
                )
            selected_xt_jump = vector_angle_deg(self.prev_selected_xt, sel_Xt)
            selected_yt_vector_jump = vector_angle_deg(self.prev_selected_yt, sel_Yt)
            selected_yt_axis_jump = vector_angle_deg(
                self.prev_selected_yt, sel_Yt, undirected=True
            )

        selected_pose_jump_warn = int(
            not np.isnan(selected_pose_jump)
            and selected_pose_jump >= POSE_FRAME_JUMP_WARN_DEG
        )
        self.selected_pose_jump_warn_count += selected_pose_jump_warn

        if self.prev_selected_gamma is None:
            selected_gamma_delta = np.nan
            self.selected_gamma_continuous = float(sel_gamma)
        else:
            selected_gamma_delta = circular_delta_deg(
                sel_gamma, self.prev_selected_gamma
            )
            self.selected_gamma_continuous += selected_gamma_delta

        self.prev_selected_xt = sel_Xt.copy()
        self.prev_selected_yt = sel_Yt.copy()
        self.prev_selected_zt = sel_Zt.copy()
        self.prev_selected_heading = (
            None if np.isnan(selected_heading) else float(selected_heading)
        )
        self.prev_selected_gamma = float(sel_gamma)
        self.prev_branch_choice = selected["branch"]

        row = [
            self.total_frames,
            packet["packet_id"],
            f"{time_s:.6f}",
            "" if np.isnan(dt_ms) else f"{dt_ms:.3f}",
            f"{packet['field_strength']:.8f}",
            f"{pos[0]:.6f}",
            f"{pos[1]:.6f}",
            f"{pos[2]:.6f}",
            f"{alpha:.6f}",
            f"{beta:.6f}",
            f"{gamma:.6f}",
            "" if np.isnan(gamma_delta) else f"{gamma_delta:.6f}",
            jump120,
            jump150,
            "" if np.isnan(pair_heading) else f"{pair_heading:.6f}",
            "" if np.isnan(heading_delta) else f"{heading_delta:.6f}",
            f"{tilt_vertical:.6f}",
            "" if np.isnan(xt_jump) else f"{xt_jump:.6f}",
            "" if np.isnan(yt_vector_jump) else f"{yt_vector_jump:.6f}",
            "" if np.isnan(yt_axis_jump) else f"{yt_axis_jump:.6f}",
            "" if np.isnan(pose_jump) else f"{pose_jump:.6f}",
            yt_polarity_z,
            yt_polarity_flip,
            heading_jump_warn,
            pose_jump_warn,
            yt_vector_jump_warn,
            selected["branch"],
            selected["correction_applied"],
            branch_choice_changed,
            "" if np.isnan(candidate_raw_jump) else f"{candidate_raw_jump:.6f}",
            "" if np.isnan(candidate_sym_jump) else f"{candidate_sym_jump:.6f}",
            f"{sel_alpha:.6f}",
            f"{sel_beta:.6f}",
            f"{sel_gamma:.6f}",
            "" if np.isnan(selected_gamma_delta) else f"{selected_gamma_delta:.6f}",
            f"{self.selected_gamma_continuous:.6f}",
            "" if np.isnan(selected_heading) else f"{selected_heading:.6f}",
            "" if np.isnan(selected_heading_delta) else f"{selected_heading_delta:.6f}",
            "" if np.isnan(selected_xt_jump) else f"{selected_xt_jump:.6f}",
            "" if np.isnan(selected_yt_vector_jump) else f"{selected_yt_vector_jump:.6f}",
            "" if np.isnan(selected_yt_axis_jump) else f"{selected_yt_axis_jump:.6f}",
            "" if np.isnan(selected_pose_jump) else f"{selected_pose_jump:.6f}",
            selected_pose_jump_warn,
            self.dropped_packets,
            self.serial_errors,
            self.struct_errors,
            self.sequence_resets,
        ]

        row += [
            f"{v:.6f}"
            for v in packet["raw"]
        ]

        row += [
            f"{v:.6f}"
            for v in packet["clean"]
        ]

        log_file.write(
            ",".join(map(str, row)) + "\n"
        )

        # 优先报告“修正后仍存在”的真实残余跳变。
        if selected_pose_jump_warn:
            self.status_ready.emit(
                "⚠️ V4 修正后仍有姿态跳变 "
                f"SelectedPose={selected_pose_jump:.1f}° | "
                f"Branch={selected['branch']} | "
                f"RawCandidate={candidate_raw_jump:.1f}° | "
                f"SymCandidate={candidate_sym_jump:.1f}° | "
                f"Frame={self.total_frames}"
            )
        elif pose_jump_warn:
            # RAW 跳了，但 SELECTED 已压下去：这是本次方案 A 最希望捕获的证据。
            self.status_ready.emit(
                "🧭 V4 对称分支已消除 RAW 跳变 "
                f"RawPose={pose_jump:.1f}° -> "
                f"SelectedPose={selected_pose_jump:.1f}° | "
                f"Branch={selected['branch']} | "
                f"Frame={self.total_frames}"
            )
        elif heading_jump_warn:
            self.status_ready.emit(
                "⚠️ RAW Pair Heading 跳变 "
                f"Δ={heading_delta:+.1f}° | "
                f"Branch={selected['branch']} | "
                f"Frame={self.total_frames}"
            )
        elif jump150:
            self.status_ready.emit(
                "⚠️ RAW Gamma严重跳变 "
                f"Δγ={gamma_delta:+.2f}° | "
                f"Selectedγ={sel_gamma:+.2f}° | "
                f"Frame={self.total_frames}"
            )
        elif jump120:
            self.status_ready.emit(
                "⚠️ RAW Gamma可疑跳变 "
                f"Δγ={gamma_delta:+.2f}° | "
                f"Selectedγ={sel_gamma:+.2f}° | "
                f"Frame={self.total_frames}"
            )

    # --------------------------------------------------------
    # QThread 主循环
    # --------------------------------------------------------

    def run(self):

        if not self.open_serial():
            return

        if not self.load_model():
            return

        self.prepare_log()

        self.read_t = threading.Thread(
            target=self.serial_read_task,
            daemon=True
        )

        self.read_t.start()

        self.status_ready.emit(
            "[*] ⏳ 请把物理磁铁远离传感器板，"
            f"正在采集 {CALIBRATION_FRAMES} 帧底噪..."
        )

        try:
            with open(
                self.log_filename,
                "a",
                encoding="utf-8",
                newline=""
            ) as log_file:

                while self.running:

                    packet = self.get_tensor_data()

                    if packet is None:
                        continue

                    tensor_data = packet[
                        "tensor"
                    ].to(self.device)

                    # =============================
                    # 模型原生推理
                    # =============================
                    with torch.no_grad():

                        pos_pred, ori_pred, _ = self.model(
                            (
                                self.cali_flag,
                                tensor_data
                            )
                        )

                    # 模型内部本来就 normalize；
                    # 此处再 normalize 只是数值保险
                    ori_pred = ori_pred.clone()

                    ori_pred[:, 0:2] = F.normalize(
                        ori_pred[:, 0:2],
                        p=2,
                        dim=1
                    )

                    ori_pred[:, 2:4] = F.normalize(
                        ori_pred[:, 2:4],
                        p=2,
                        dim=1
                    )

                    ori_pred[:, 4:6] = F.normalize(
                        ori_pred[:, 4:6],
                        p=2,
                        dim=1
                    )

                    alpha = float(
                        np.degrees(
                            np.arctan2(
                                ori_pred[0, 0].item(),
                                ori_pred[0, 1].item()
                            )
                        )
                    )

                    beta = float(
                        np.degrees(
                            np.arctan2(
                                ori_pred[0, 2].item(),
                                ori_pred[0, 3].item()
                            )
                        )
                    )

                    gamma = float(
                        np.degrees(
                            np.arctan2(
                                ori_pred[0, 4].item(),
                                ori_pred[0, 5].item()
                            )
                        )
                    )

                    pos = (
                        pos_pred[0]
                        .detach()
                        .cpu()
                        .numpy()
                    )

                    # =============================
                    # 记录
                    # =============================
                    self.total_frames += 1

                    self.write_log_row(
                        log_file,
                        packet,
                        pos,
                        alpha,
                        beta,
                        gamma
                    )

                    if self.total_frames % 20 == 0:
                        log_file.flush()

                    if self.total_frames % 100 == 0:
                        self.status_ready.emit(
                            "[状态] "
                            f"Frames={self.total_frames} | "
                            f"Drop={self.dropped_packets} | "
                            f"Reset={self.sequence_resets} | "
                            f"Jump120={self.jump120_count} | "
                            f"Jump150={self.jump150_count} | "
                            f"BranchFixFrames={self.branch_corrected_frames} | "
                            f"SelectedJump={self.selected_pose_jump_warn_count}"
                        )

                    # =============================
                    # UI
                    # =============================
                    self.data_ready.emit(
                        float(pos[0]),
                        float(pos[1]),
                        float(pos[2]),
                        alpha,
                        beta,
                        gamma
                    )

        finally:
            self.write_metadata(
                final=True
            )

    def stop(self):

        self.running = False

        if (
            self.read_t is not None
            and self.read_t.is_alive()
        ):
            self.read_t.join(
                timeout=2.0
            )

        if (
            self.m_serial is not None
            and self.m_serial.isOpen()
        ):
            try:
                self.m_serial.write(
                    "Stop\r\n".encode("utf-8")
                )
            except Exception:
                pass

            self.m_serial.close()

        self.write_metadata(
            final=True
        )

        print("\n[*] 🛑 已安全关闭串口")
        print(f"[*] CSV : {self.log_filename}")
        print(f"[*] META: {self.meta_filename}")


# ============================================================
# 3. UI
# ============================================================

class PoseTrackerUI(QMainWindow):

    def __init__(self):
        super().__init__()

        self.setWindowTitle(
            "6-DoF 实时在线跟踪系统 - V4 Symmetry Branch Selection"
        )

        self.resize(
            1500,
            750
        )

        central_widget = QWidget()
        self._central_widget = central_widget
        self.setCentralWidget(
            central_widget
        )

        layout = QHBoxLayout(
            central_widget
        )
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # ====================================================
        # 左：位置
        # ====================================================

        self.view_pos = gl.GLViewWidget()
        self.view_pos.opts["distance"] = 350
        self.view_pos.opts["elevation"] = 35

        layout.addWidget(
            self.view_pos
        )

        self.hud_pos = QLabel(
            self.view_pos
        )

        self.hud_pos.setStyleSheet(
            "color: #00FF00; "
            "font-family: Consolas; "
            "font-size: 16px; "
            "font-weight: bold; "
            "background-color: rgba(0,0,0,180); "
            "padding: 10px; "
            "border-radius: 8px;"
        )

        self.hud_pos.move(
            20,
            20
        )

        sensor_positions = np.array([
            [100.5, 99.6, 1.7], [50.7, 100.0, 1.1], [1.4, 99.5, 0.8], [-48.9, 99.7, 0.6], [-99.0, 99.1, 0.8],
            [100.5, 50.4, 1.2], [50.9, 49.8, 1.1], [1.2, 49.7, 0.8], [-48.9, 49.4, 0.7], [-99.0, 49.0, 1.0],
            [100.7, 0.5, 1.1], [50.9, 0.0, 1.0], [1.2, -0.1, 0.9], [-48.8, -0.6, 0.8], [-99.0, -0.9, 1.1],
            [100.9, -49.7, 1.0], [51.0, -50.0, 1.1], [1.2, -50.0, 1.0], [-48.8, -50.5, 0.9], [-98.7, -50.8, 1.4],
            [101.0, -99.9, 1.2], [51.1, -99.9, 1.4], [1.2, -100.1, 1.1], [-48.8, -100.4, 1.3], [-98.5, -100.6, 1.9]
        ], dtype=np.float32)

        self.sensors_plot = gl.GLScatterPlotItem(
            pos=sensor_positions,
            color=(0, 0.8, 1, 0.7),
            size=8,
            pxMode=True
        )

        self.view_pos.addItem(
            self.sensors_plot
        )

        # 工作区 X/Y 到约 ±100 mm；Z 训练/演示工作区到 150 mm。
        axis_x = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [120, 0, 0]], dtype=np.float32),
            color=(1, 0.2, 0.2, 1),
            width=4,
            antialias=True
        )

        axis_y = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [0, 120, 0]], dtype=np.float32),
            color=(0.2, 1, 0.2, 1),
            width=4,
            antialias=True
        )

        axis_z = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [0, 0, 160]], dtype=np.float32),
            color=(0.2, 0.5, 1, 1),
            width=4,
            antialias=True
        )

        self.view_pos.addItem(axis_x)
        self.view_pos.addItem(axis_y)
        self.view_pos.addItem(axis_z)

        self.trajectory_pts = np.empty(
            (0, 3),
            dtype=np.float32
        )

        self.line_plot = gl.GLLinePlotItem(
            pos=self.trajectory_pts,
            color=(0, 1, 0.2, 1),
            width=3,
            antialias=True
        )

        self.view_pos.addItem(
            self.line_plot
        )

        # 当前实时位置：与绿色历史轨迹分开显示，避免用户不知道当前点在哪里。
        self.current_pose_dot = gl.GLScatterPlotItem(
            pos=np.empty((0, 3), dtype=np.float32),
            color=(1.0, 0.85, 0.1, 1.0),
            size=18,
            pxMode=True
        )

        self.view_pos.addItem(
            self.current_pose_dot
        )

        self.shadow_line = gl.GLLinePlotItem(
            pos=np.empty((0, 3), dtype=np.float32),
            color=(1, 1, 1, 0.5),
            width=2,
            antialias=True
        )

        self.shadow_dot = gl.GLScatterPlotItem(
            pos=np.empty((0, 3), dtype=np.float32),
            color=(1, 1, 1, 0.9),
            size=12,
            pxMode=True
        )

        self.view_pos.addItem(
            self.shadow_line
        )

        self.view_pos.addItem(
            self.shadow_dot
        )

        # ====================================================
        # 右：完整物理姿态（Alpha + Beta + Gamma）
        # ====================================================

        self.view_ori = gl.GLViewWidget()
        self.view_ori.opts["distance"] = 55
        self.view_ori.opts["elevation"] = 25
        self.view_ori.opts["azimuth"] = -40

        layout.addWidget(
            self.view_ori
        )

        # 左右视图等宽。
        layout.setStretch(0, 1)
        layout.setStretch(1, 1)

        self.hud_ori = QLabel(
            self.view_ori
        )

        self.hud_ori.setStyleSheet(
            "color: #00BFFF; "
            "font-family: Consolas; "
            "font-size: 14px; "
            "font-weight: bold; "
            "background-color: rgba(0,0,0,170); "
            "padding: 8px; "
            "border-radius: 8px;"
        )

        self.hud_ori.move(
            20,
            20
        )

        grid_ori = gl.GLGridItem()
        grid_ori.setSize(
            80,
            80,
            0
        )
        grid_ori.setSpacing(
            10,
            10,
            0
        )

        self.view_ori.addItem(
            grid_ori
        )

        # 世界坐标轴（固定不动）
        axis_x_ori = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [25, 0, 0]], dtype=np.float32),
            color=(1, 0.2, 0.2, 1),
            width=4,
            antialias=True
        )

        axis_y_ori = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [0, 25, 0]], dtype=np.float32),
            color=(0.2, 1, 0.2, 1),
            width=4,
            antialias=True
        )

        axis_z_ori = gl.GLLinePlotItem(
            pos=np.array([[0, 0, 0], [0, 0, 25]], dtype=np.float32),
            color=(0.2, 0.5, 1, 1),
            width=4,
            antialias=True
        )

        self.view_ori.addItem(axis_x_ori)
        self.view_ori.addItem(axis_y_ori)
        self.view_ori.addItem(axis_z_ori)

        # cylinder 默认沿局部 +Z，从 z=0 延伸到 z=length。
        mesh_data = gl.MeshData.cylinder(
            rows=15,
            cols=30,
            radius=[MAGNET_RADIUS_MM, MAGNET_RADIUS_MM],
            length=MAGNET_HEIGHT_MM
        )

        # Red = Magnet 1 = +D/2 * Xt，磁矩方向 -Yt
        self.mag_red = gl.GLMeshItem(
            meshdata=mesh_data,
            smooth=True,
            color=(1.0, 0.2, 0.2, 0.95),
            shader="shaded"
        )

        # Blue = Magnet 2 = -D/2 * Xt，磁矩方向 +Yt
        self.mag_blue = gl.GLMeshItem(
            meshdata=mesh_data,
            smooth=True,
            color=(0.2, 0.6, 1.0, 0.95),
            shader="shaded"
        )

        self.view_ori.addItem(
            self.mag_red
        )

        self.view_ori.addItem(
            self.mag_blue
        )

        # 动态物理方向辅助线：
        # Xt = 两磁铁中心连线；Yt = Magnet 2 磁矩方向。
        self.xt_line = gl.GLLinePlotItem(
            pos=np.empty((0, 3), dtype=np.float32),
            color=(1.0, 1.0, 0.1, 0.95),
            width=3,
            antialias=True
        )

        self.yt_line = gl.GLLinePlotItem(
            pos=np.empty((0, 3), dtype=np.float32),
            color=(0.1, 1.0, 1.0, 0.95),
            width=3,
            antialias=True
        )

        self.zt_line = gl.GLLinePlotItem(
            pos=np.empty((0, 3), dtype=np.float32),
            color=(1.0, 0.2, 1.0, 0.85),
            width=2,
            antialias=True
        )

        # 两个磁矩方向线，帮助判断红蓝磁铁没有“消失”，只是发生遮挡。
        self.moment_red = gl.GLLinePlotItem(
            pos=np.empty((0, 3), dtype=np.float32),
            color=(1.0, 0.35, 0.35, 1.0),
            width=4,
            antialias=True
        )

        self.moment_blue = gl.GLLinePlotItem(
            pos=np.empty((0, 3), dtype=np.float32),
            color=(0.35, 0.75, 1.0, 1.0),
            width=4,
            antialias=True
        )

        for item in [
            self.xt_line,
            self.yt_line,
            self.zt_line,
            self.moment_red,
            self.moment_blue,
        ]:
            self.view_ori.addItem(item)

        # ---------------- UI 状态 ----------------
        self.history_pos = []
        self.prev_gamma_ui = None
        self.gamma_continuous_ui = None
        self.prev_xt_ui = None
        self.prev_yt_ui = None
        self.prev_zt_ui = None
        self.prev_pair_heading_ui = None
        self.pair_heading_continuous_ui = None

        # V4 SELECTED 分支 UI 状态
        self.prev_selected_xt_ui = None
        self.prev_selected_yt_ui = None
        self.prev_selected_zt_ui = None
        self.prev_selected_heading_ui = None
        self.prev_selected_gamma_ui = None
        self.selected_gamma_continuous_ui = None
        self.prev_branch_choice_ui = None

        self.status_label = QLabel(
            central_widget
        )

        self.status_label.setStyleSheet(
            "color: white; "
            "font-family: Consolas; "
            "font-size: 14px; "
            "background-color: rgba(0,0,0,130); "
            "padding: 5px;"
        )

        # 初始化时就给两个磁铁正确的分离姿态，避免校准阶段完全重叠。
        self._update_orientation_scene(
            alpha=0.0,
            beta=0.0,
            gamma=0.0,
        )

        self._place_status_label()

    # --------------------------------------------------------
    # UI 布局辅助
    # --------------------------------------------------------
    def _place_status_label(self):
        if not hasattr(self, "status_label"):
            return

        central = self.centralWidget()
        if central is None:
            return

        margin = 20
        height = 30
        y = max(0, central.height() - height - 12)
        width = max(300, central.width() - 2 * margin)
        self.status_label.setGeometry(
            margin,
            y,
            width,
            height,
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._place_status_label()

    # --------------------------------------------------------
    # 右侧 6DoF 几何
    # --------------------------------------------------------
    def _set_cylinder_pose(self, item, center_xyz, body_axis):
        """
        把 gl.MeshData.cylinder 的局部 +Z 轴对齐到 body_axis，
        并把圆柱几何中心放到 center_xyz。

        变换顺序采用：
            T(center) * R(+Z -> body_axis) * Tz(-height/2)
        因此 cylinder 从局部 z=[0,h] 变为以 center 为几何中心。
        """
        center_xyz = np.asarray(center_xyz, dtype=np.float64).reshape(3)
        angle_deg, rot_axis = axis_angle_from_positive_z(body_axis)

        item.resetTransform()

        # parent/global 坐标平移到磁铁中心
        item.translate(
            float(center_xyz[0]),
            float(center_xyz[1]),
            float(center_xyz[2]),
            local=False,
        )

        # 在当前局部坐标中把 +Z 轴旋到 Yt
        if abs(angle_deg) > 1e-9:
            item.rotate(
                float(angle_deg),
                float(rot_axis[0]),
                float(rot_axis[1]),
                float(rot_axis[2]),
                local=True,
            )

        # cylinder 原始范围是 z=[0,h]，向局部 -Z 移 h/2 后以中心对齐。
        item.translate(
            0.0,
            0.0,
            -MAGNET_HEIGHT_MM / 2.0,
            local=True,
        )

    def _draw_orientation_axes(self, Xt, Yt, Zt):
        """
        直接按给定物理轴绘制右侧磁铁。
        V4 的 branch 选择发生在调用本函数之前。
        """
        Xt = _normalize_vec3(Xt)
        Yt = _normalize_vec3(Yt)
        Zt = _normalize_vec3(Zt)

        Xt_display, Yt_display, Zt_display = rotate_pose_axes_for_display(
            Xt, Yt, Zt
        )

        half_d = MAGNET_CENTER_DISTANCE_MM / 2.0
        center_red = half_d * Xt_display
        center_blue = -half_d * Xt_display

        self._set_cylinder_pose(self.mag_red, center_red, Yt_display)
        self._set_cylinder_pose(self.mag_blue, center_blue, Yt_display)

        xt_half_len = 18.0
        self.xt_line.setData(
            pos=np.vstack([
                -xt_half_len * Xt_display,
                +xt_half_len * Xt_display,
            ]).astype(np.float32)
        )

        axis_len = 18.0
        self.yt_line.setData(
            pos=np.vstack([
                np.zeros(3),
                axis_len * Yt_display,
            ]).astype(np.float32)
        )

        self.zt_line.setData(
            pos=np.vstack([
                np.zeros(3),
                axis_len * Zt_display,
            ]).astype(np.float32)
        )

        moment_len = 14.0
        self.moment_red.setData(
            pos=np.vstack([
                center_red,
                center_red - moment_len * Yt_display,
            ]).astype(np.float32)
        )
        self.moment_blue.setData(
            pos=np.vstack([
                center_blue,
                center_blue + moment_len * Yt_display,
            ]).astype(np.float32)
        )

        return Xt_display, Yt_display, Zt_display

    def _update_orientation_scene(self, alpha, beta, gamma):
        """仅用于初始化/兼容：由角度生成 RAW 轴并绘制。"""
        Xt, Yt, Zt = pose_axes_from_tracker(alpha, beta, gamma)
        Xt_display, Yt_display, Zt_display = self._draw_orientation_axes(
            Xt, Yt, Zt
        )
        return Xt, Yt, Zt, Xt_display, Yt_display, Zt_display

    # --------------------------------------------------------
    # 状态 / 实时刷新
    # --------------------------------------------------------
    def reset_pose_audit_state(self):
        """LSTM 连续序列断开时，只清 UI 的相邻帧审计状态。"""
        self.prev_gamma_ui = None
        self.gamma_continuous_ui = None
        self.prev_xt_ui = None
        self.prev_yt_ui = None
        self.prev_zt_ui = None
        self.prev_pair_heading_ui = None
        self.pair_heading_continuous_ui = None

        self.prev_selected_xt_ui = None
        self.prev_selected_yt_ui = None
        self.prev_selected_zt_ui = None
        self.prev_selected_heading_ui = None
        self.prev_selected_gamma_ui = None
        self.selected_gamma_continuous_ui = None
        self.prev_branch_choice_ui = None

    def print_status(self, msg):
        print(msg)
        self.status_label.setText(
            msg
        )

    def process_and_update(
        self,
        raw_x,
        raw_y,
        raw_z,
        alpha,
        beta,
        gamma
    ):
        # ---------------- 位置 ----------------
        # 与 V3 一致：只对位置 UI 做 3 帧均值；CSV 仍是 RAW 位置。
        self.history_pos.append([raw_x, raw_y, raw_z])
        if len(self.history_pos) > 3:
            self.history_pos.pop(0)
        smooth_x, smooth_y, smooth_z = np.mean(self.history_pos, axis=0)

        self.hud_pos.setText(
            "📍 实时空间坐标 (mm)\n"
            f"Raw X : {raw_x:8.2f}\n"
            f"Raw Y : {raw_y:8.2f}\n"
            f"Raw Z : {raw_z:8.2f}\n"
            "-----------------------\n"
            "UI 3帧均值:\n"
            f"{smooth_x:7.1f}, {smooth_y:7.1f}, {smooth_z:7.1f}\n"
            "黄色点 = 当前显示位置"
        )
        self.hud_pos.adjustSize()

        # ====================================================
        # A. RAW 模型输出审计：完全不修改
        # ====================================================
        if self.prev_gamma_ui is None:
            gamma_delta_ui = np.nan
            self.gamma_continuous_ui = float(gamma)
        else:
            gamma_delta_ui = circular_delta_deg(gamma, self.prev_gamma_ui)
            self.gamma_continuous_ui += gamma_delta_ui
        self.prev_gamma_ui = float(gamma)

        Xt, Yt, Zt = pose_axes_from_tracker(alpha, beta, gamma)
        raw_heading = pair_heading_deg(Xt)
        tilt_vertical = tilt_from_vertical_deg(Yt)
        raw_yt_polarity_z = "+Z" if Yt[2] >= 0.0 else "-Z"

        if self.prev_xt_ui is None:
            raw_heading_delta = np.nan
            raw_xt_jump = np.nan
            raw_yt_vector_jump = np.nan
            raw_yt_axis_jump = np.nan
            raw_pose_jump = np.nan
            raw_yt_polarity_flip = False
            self.pair_heading_continuous_ui = (
                None if np.isnan(raw_heading) else float(raw_heading)
            )
        else:
            if self.prev_pair_heading_ui is None or np.isnan(raw_heading):
                raw_heading_delta = np.nan
            else:
                raw_heading_delta = circular_delta_deg(
                    raw_heading, self.prev_pair_heading_ui
                )
            if (
                self.pair_heading_continuous_ui is not None
                and not np.isnan(raw_heading_delta)
            ):
                self.pair_heading_continuous_ui += raw_heading_delta

            raw_xt_jump = vector_angle_deg(self.prev_xt_ui, Xt)
            raw_yt_vector_jump = vector_angle_deg(self.prev_yt_ui, Yt)
            raw_yt_axis_jump = vector_angle_deg(
                self.prev_yt_ui, Yt, undirected=True
            )
            raw_pose_jump = pose_frame_jump_deg(
                self.prev_xt_ui, self.prev_yt_ui, self.prev_zt_ui,
                Xt, Yt, Zt,
            )
            raw_yt_polarity_flip = bool(
                np.dot(self.prev_yt_ui, Yt) < 0.0
                and raw_yt_axis_jump <= UPRIGHT_TILT_WARN_DEG
            )

        self.prev_xt_ui = Xt.copy()
        self.prev_yt_ui = Yt.copy()
        self.prev_zt_ui = Zt.copy()
        self.prev_pair_heading_ui = (
            None if np.isnan(raw_heading) else float(raw_heading)
        )

        # ====================================================
        # B. V4 严格等价 branch selection：不做滤波
        # ====================================================
        prev_selected_axes = None
        if self.prev_selected_xt_ui is not None:
            prev_selected_axes = (
                self.prev_selected_xt_ui,
                self.prev_selected_yt_ui,
                self.prev_selected_zt_ui,
            )

        selected = select_physical_symmetry_branch(
            Xt, Yt, Zt,
            alpha, beta, gamma,
            prev_selected_axes=prev_selected_axes,
        )

        sel_Xt = selected["Xt"]
        sel_Yt = selected["Yt"]
        sel_Zt = selected["Zt"]
        sel_alpha = selected["alpha"]
        sel_beta = selected["beta"]
        sel_gamma = selected["gamma"]
        sel_pose_jump = selected["selected_jump_deg"]

        sel_heading = pair_heading_deg(sel_Xt)
        sel_yt_polarity_z = "+Z" if sel_Yt[2] >= 0.0 else "-Z"

        if self.prev_selected_xt_ui is None:
            sel_heading_delta = np.nan
            sel_xt_jump = np.nan
            sel_yt_vector_jump = np.nan
            sel_yt_axis_jump = np.nan
        else:
            if self.prev_selected_heading_ui is None or np.isnan(sel_heading):
                sel_heading_delta = np.nan
            else:
                sel_heading_delta = circular_delta_deg(
                    sel_heading, self.prev_selected_heading_ui
                )
            sel_xt_jump = vector_angle_deg(self.prev_selected_xt_ui, sel_Xt)
            sel_yt_vector_jump = vector_angle_deg(self.prev_selected_yt_ui, sel_Yt)
            sel_yt_axis_jump = vector_angle_deg(
                self.prev_selected_yt_ui, sel_Yt, undirected=True
            )

        if self.prev_selected_gamma_ui is None:
            sel_gamma_delta = np.nan
            self.selected_gamma_continuous_ui = float(sel_gamma)
        else:
            sel_gamma_delta = circular_delta_deg(
                sel_gamma, self.prev_selected_gamma_ui
            )
            self.selected_gamma_continuous_ui += sel_gamma_delta

        branch_choice_changed = bool(
            self.prev_branch_choice_ui is not None
            and selected["branch"] != self.prev_branch_choice_ui
        )

        self.prev_selected_xt_ui = sel_Xt.copy()
        self.prev_selected_yt_ui = sel_Yt.copy()
        self.prev_selected_zt_ui = sel_Zt.copy()
        self.prev_selected_heading_ui = (
            None if np.isnan(sel_heading) else float(sel_heading)
        )
        self.prev_selected_gamma_ui = float(sel_gamma)
        self.prev_branch_choice_ui = selected["branch"]

        # 右侧 3D 只显示 SELECTED；世界 +26° 仍然只在绘图层执行。
        Xt_display, Yt_display, Zt_display = self._draw_orientation_axes(
            sel_Xt, sel_Yt, sel_Zt
        )
        sel_heading_display = pair_heading_deg(Xt_display)

        # ====================================================
        # C. HUD：把 RAW 和 SELECTED 并排审计
        # ====================================================
        def fmt(v, signed=False):
            if v is None or np.isnan(v):
                return "N/A"
            return f"{v:+.2f}°" if signed else f"{v:.2f}°"

        raw_warning = (
            not np.isnan(raw_pose_jump)
            and raw_pose_jump >= POSE_FRAME_JUMP_WARN_DEG
        )
        sel_warning = (
            not np.isnan(sel_pose_jump)
            and sel_pose_jump >= POSE_FRAME_JUMP_WARN_DEG
        )

        if sel_warning:
            status_text = "⚠ SELECTED仍跳：更像模型真实预测错误/中间解"
        elif raw_warning:
            status_text = "✅ RAW跳变被严格等价分支选择消除"
        elif UPRIGHT_EXPERIMENT_MODE and tilt_vertical >= UPRIGHT_TILT_WARN_DEG:
            status_text = f"⚠ TILT {tilt_vertical:.0f}°：branch选择无法修复倾斜中间解"
        else:
            status_text = "OK - SELECTED姿态连续"

        branch_mark = selected["branch"]
        if branch_choice_changed:
            branch_mark += " (choice changed)"

        self.hud_ori.setText(
            "🔄 V4 对称分支连续性审计（无姿态滤波）\n"
            f"RAW  A/B/G : {alpha:7.2f} / {beta:7.2f} / {gamma:7.2f}°\n"
            f"RAW  Gamma continuous : {self.gamma_continuous_ui:8.2f}°\n"
            f"RAW  Pose jump        : {fmt(raw_pose_jump)}\n"
            f"RAW  Yt polarity      : {raw_yt_polarity_z}"
            + ("  FLIP" if raw_yt_polarity_flip else "") + "\n"
            "------------------------------------------------\n"
            f"Branch chosen          : {branch_mark}\n"
            f"Candidate RAW -> prev  : {fmt(selected['raw_candidate_jump_deg'])}\n"
            f"Candidate SYM -> prev  : {fmt(selected['sym_candidate_jump_deg'])}\n"
            f"SEL  A/B/G             : {sel_alpha:7.2f} / {sel_beta:7.2f} / {sel_gamma:7.2f}°\n"
            f"SEL  Gamma continuous  : {self.selected_gamma_continuous_ui:8.2f}°\n"
            f"SEL  Pose jump         : {fmt(sel_pose_jump)}\n"
            f"SEL  Heading RAW/DISP  : {sel_heading:7.2f} / {sel_heading_display:7.2f}°\n"
            f"SEL  Xt/Yt jump        : {fmt(sel_xt_jump)} / {fmt(sel_yt_vector_jump)}\n"
            f"SEL  Yt axis jump      : {fmt(sel_yt_axis_jump)}\n"
            f"Tilt from vertical     : {tilt_vertical:7.2f}° | Yt {sel_yt_polarity_z}\n"
            f"World-Z UI offset      : {WORLD_YAW_DISPLAY_OFFSET_DEG:+.2f}°\n"
            f"STATUS                 : {status_text}"
        )
        self.hud_ori.adjustSize()

        # ---------------- 位置轨迹 ----------------
        new_pt = np.array([[smooth_x, smooth_y, smooth_z]], dtype=np.float32)
        self.trajectory_pts = np.vstack([self.trajectory_pts, new_pt])
        if len(self.trajectory_pts) > TRAJECTORY_MAX_POINTS:
            self.trajectory_pts = self.trajectory_pts[-TRAJECTORY_MAX_POINTS:]
        self.line_plot.setData(pos=self.trajectory_pts)
        self.current_pose_dot.setData(pos=new_pt)

        shadow_line_pts = np.array([
            [smooth_x, smooth_y, smooth_z],
            [smooth_x, smooth_y, 0],
        ], dtype=np.float32)
        self.shadow_line.setData(pos=shadow_line_pts)
        self.shadow_dot.setData(
            pos=np.array([[smooth_x, smooth_y, 0]], dtype=np.float32)
        )

    def closeEvent(self, event):

        if hasattr(
            self,
            "worker"
        ):
            self.worker.stop()
            self.worker.wait()

        event.accept()


# ============================================================
# 4. 本地主入口
# ============================================================

if __name__ == "__main__":

    print("=" * 90)
    print("LOCAL REALTIME TRACKER - SYMMETRY BRANCH SELECTION V4")
    print(f"串口        : {LOCAL_PORT}")
    print(f"模型        : {LOCAL_MODEL_PATH}")
    print(f"RESHAPE     : {RESHAPE_MODE}")
    print(f"SEQ_LEN     : {SEQ_LEN}")

    if RESHAPE_MODE == "fixed":
        print(
            "输入        : 75 -> 5x5x3 -> 3x5x5"
        )
    else:
        print(
            "输入        : legacy 75 -> 3x5x5"
        )

    print(
        "角度处理    : RAW保持原样；仅在严格等价 A/B 分支中做连续性选择"
    )
    print(
        "右侧3D      : SELECTED Xt/Yt/Zt -> 世界Z轴显示零位旋转"
    )
    print(
        f"UI世界Z偏移 : {WORLD_YAW_DISPLAY_OFFSET_DEG:+.2f}° "
        f"(enabled={APPLY_WORLD_YAW_DISPLAY_OFFSET})"
    )
    print(
        "完整审计    : RAW + SELECTED / Candidate A-B / PoseFrame jump"
    )
    print(
        f"竖直实验模式: {UPRIGHT_EXPERIMENT_MODE} "
        f"(TiltWarn={UPRIGHT_TILT_WARN_DEG:.1f}°)"
    )
    print(
        f"分支选择    : enabled={BRANCH_SELECTION_ENABLED} | "
        "A=(Xt,Yt,Zt), B=(-Xt,-Yt,Zt) | min SO(3) jump"
    )
    print("=" * 90)

    app = QApplication(
        sys.argv
    )

    window = PoseTrackerUI()
    window.show()

    window.worker = RealtimeInferenceWorker(
        port_name=LOCAL_PORT,
        model_path=LOCAL_MODEL_PATH,
        seq_len=SEQ_LEN,
        reshape_mode=RESHAPE_MODE
    )

    window.worker.data_ready.connect(
        window.process_and_update
    )

    window.worker.status_ready.connect(
        window.print_status
    )

    window.worker.continuity_reset.connect(
        window.reset_pose_audit_state
    )

    window.worker.start()

    sys.exit(
        app.exec_()
    )
