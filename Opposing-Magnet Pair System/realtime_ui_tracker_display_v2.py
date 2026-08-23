# -*- coding: utf-8 -*-
"""
realtime_ui_tracker_display_v2.py

本地 Windows 实时推理 + 6DoF 物理姿态显示版
------------------------------------------
在已经跑通的 realtime_ui_tracker_local_audit.py 基础上，只升级显示层。

保持不变：
1. 串口协议、75D 读取顺序、背景扣除、单位缩放均不改。
2. fixed reshape 与 seq_len=20 不改。
3. 模型加载、模型原始输出和 CSV 保存链路不改。
4. 不做 Gamma 180°人工修正，不做姿态滤波。

本版显示层改动：
1. 右侧不再是 Gamma-only；严格复用 magnet_model.py 的 Yt / Xt0 / Rodrigues 几何定义。
2. 两磁铁中心沿 Xt 分开，圆柱本体轴沿 Yt；Alpha/Beta/Gamma 均参与 3D 姿态。
3. 初始化阶段就把两磁铁分开，避免校准时红蓝圆柱完全重合。
4. 左侧 Z 轴扩展到 150 mm 以上，并增加当前位姿点。
5. HUD 同时显示 Raw Gamma、Continuous Gamma 和 circular ΔGamma；这些仅用于 UI，不改 CSV。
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
# 保留昨天已经使用的 26° 显示零位偏移。
# 它只进入右侧 3D 几何，不改变模型原始 Gamma，也不改变 CSV。
APPLY_GAMMA_DISPLAY_OFFSET = True
GAMMA_DISPLAY_OFFSET = 26.0

# 与数据生成器 / magnet_model 的真实几何一致：
# r=5 mm, h=10 mm, 两磁铁中心距 D=r1+r2=10 mm。
MAGNET_RADIUS_MM = 5.0
MAGNET_HEIGHT_MM = 10.0
MAGNET_CENTER_DISTANCE_MM = 10.0

# 左侧轨迹最多保留的显示点数，只影响 UI。
TRAJECTORY_MAX_POINTS = 500

# 队列最多积压几个 packet
QUEUE_SIZE = 5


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
            f"live_track_audit_{timestamp}.csv"
        )

        self.meta_filename = os.path.join(
            self.log_dir,
            f"live_track_audit_{timestamp}_meta.json"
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
            "gamma_display_offset_only": GAMMA_DISPLAY_OFFSET,
            "raw_pose_filter": "NONE",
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

        if jump150:
            self.status_ready.emit(
                "⚠️ Gamma严重跳变 "
                f"Δγ={gamma_delta:+.2f}° | "
                f"Frame={self.total_frames}"
            )

        elif jump120:
            self.status_ready.emit(
                "⚠️ Gamma可疑跳变 "
                f"Δγ={gamma_delta:+.2f}° | "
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
                            f"Jump150={self.jump150_count}"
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
            "6-DoF 实时在线跟踪系统 - Physical Display V2"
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
            "font-size: 16px; "
            "font-weight: bold; "
            "background-color: rgba(0,0,0,180); "
            "padding: 10px; "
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

    def _update_orientation_scene(self, alpha, beta, gamma):
        # 保留昨天 26° 的 UI-only 零位偏移，但明确不改 raw Gamma / CSV。
        gamma_for_3d = float(gamma)
        if APPLY_GAMMA_DISPLAY_OFFSET:
            gamma_for_3d += float(GAMMA_DISPLAY_OFFSET)

        Xt, Yt, Zt = pose_axes_from_tracker(
            alpha_deg=alpha,
            beta_deg=beta,
            gamma_deg=gamma_for_3d,
        )

        half_d = MAGNET_CENTER_DISTANCE_MM / 2.0

        # 与 magnet_model.py 保持一致：
        # pos1 = center + D/2 * Xt, ori1 = -Yt
        # pos2 = center - D/2 * Xt, ori2 = +Yt
        center_red = half_d * Xt
        center_blue = -half_d * Xt

        # 圆柱几何轴都沿 Yt；磁矩正负用 moment line 区分。
        self._set_cylinder_pose(
            self.mag_red,
            center_red,
            Yt,
        )
        self._set_cylinder_pose(
            self.mag_blue,
            center_blue,
            Yt,
        )

        # Xt 中心连线：比实际中心距稍微延长，便于观察。
        xt_half_len = 18.0
        self.xt_line.setData(
            pos=np.vstack([
                -xt_half_len * Xt,
                +xt_half_len * Xt,
            ]).astype(np.float32)
        )

        axis_len = 18.0
        self.yt_line.setData(
            pos=np.vstack([
                np.zeros(3),
                axis_len * Yt,
            ]).astype(np.float32)
        )

        self.zt_line.setData(
            pos=np.vstack([
                np.zeros(3),
                axis_len * Zt,
            ]).astype(np.float32)
        )

        # Magnet 1(red) 磁矩 = -Yt；Magnet 2(blue) 磁矩 = +Yt。
        moment_len = 14.0
        self.moment_red.setData(
            pos=np.vstack([
                center_red,
                center_red - moment_len * Yt,
            ]).astype(np.float32)
        )

        self.moment_blue.setData(
            pos=np.vstack([
                center_blue,
                center_blue + moment_len * Yt,
            ]).astype(np.float32)
        )

        return gamma_for_3d, Xt, Yt, Zt

    # --------------------------------------------------------
    # 状态 / 实时刷新
    # --------------------------------------------------------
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
        # 只用于 UI 显示平滑。
        # CSV 里仍然保存模型原始位置。
        self.history_pos.append(
            [raw_x, raw_y, raw_z]
        )

        if len(self.history_pos) > 3:
            self.history_pos.pop(0)

        avg_pos = np.mean(
            self.history_pos,
            axis=0
        )

        smooth_x, smooth_y, smooth_z = avg_pos

        self.hud_pos.setText(
            "📍 实时空间坐标 (mm)\n"
            f"Raw X : {raw_x:8.2f}\n"
            f"Raw Y : {raw_y:8.2f}\n"
            f"Raw Z : {raw_z:8.2f}\n"
            "-----------------------\n"
            "UI 3帧均值:\n"
            f"{smooth_x:7.1f}, "
            f"{smooth_y:7.1f}, "
            f"{smooth_z:7.1f}\n"
            "黄色点 = 当前显示位置"
        )

        self.hud_pos.adjustSize()

        # ---------------- Gamma UI-only unwrap ----------------
        if self.prev_gamma_ui is None:
            gamma_delta_ui = np.nan
            self.gamma_continuous_ui = float(gamma)
        else:
            gamma_delta_ui = circular_delta_deg(
                gamma,
                self.prev_gamma_ui,
            )
            self.gamma_continuous_ui += gamma_delta_ui

        self.prev_gamma_ui = float(gamma)

        # ---------------- 完整物理姿态 ----------------
        gamma_for_3d, Xt, Yt, _ = self._update_orientation_scene(
            alpha=alpha,
            beta=beta,
            gamma=gamma,
        )

        delta_text = (
            "   N/A"
            if np.isnan(gamma_delta_ui)
            else f"{gamma_delta_ui:+8.2f}"
        )

        offset_text = (
            f"{GAMMA_DISPLAY_OFFSET:+.2f}°"
            if APPLY_GAMMA_DISPLAY_OFFSET
            else "OFF"
        )

        self.hud_ori.setText(
            "🔄 模型原始姿态输出 (deg)\n"
            f"Alpha          : {alpha:8.2f}\n"
            f"Beta           : {beta:8.2f}\n"
            f"Gamma Raw      : {gamma:8.2f}\n"
            f"Gamma Continuous: {self.gamma_continuous_ui:8.2f}\n"
            f"ΔGamma circular: {delta_text}°\n"
            "-------------------------------\n"
            "右侧 = Xt/Yt 完整物理姿态\n"
            f"3D Gamma input : {gamma_for_3d:8.2f}°\n"
            f"UI Gamma Offset: {offset_text}\n"
            f"Xt XY          : ({Xt[0]:+.2f}, {Xt[1]:+.2f})\n"
            f"Yt Z           : {Yt[2]:+.2f}"
        )

        self.hud_ori.adjustSize()

        # ---------------- 位置轨迹 ----------------
        new_pt = np.array([
            [smooth_x, smooth_y, smooth_z]
        ], dtype=np.float32)

        self.trajectory_pts = np.vstack([
            self.trajectory_pts,
            new_pt
        ])

        if len(self.trajectory_pts) > TRAJECTORY_MAX_POINTS:
            self.trajectory_pts = (
                self.trajectory_pts[-TRAJECTORY_MAX_POINTS:]
            )

        self.line_plot.setData(
            pos=self.trajectory_pts
        )

        self.current_pose_dot.setData(
            pos=new_pt
        )

        shadow_line_pts = np.array([
            [smooth_x, smooth_y, smooth_z],
            [smooth_x, smooth_y, 0]
        ], dtype=np.float32)

        self.shadow_line.setData(
            pos=shadow_line_pts
        )

        self.shadow_dot.setData(
            pos=np.array([
                [smooth_x, smooth_y, 0]
            ], dtype=np.float32)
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
    print("LOCAL REALTIME TRACKER - PHYSICAL DISPLAY V2")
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
        "角度处理    : 原始输出，"
        "不做180°纠正，不做滤波"
    )
    print(
        "右侧3D      : magnet_model Xt/Yt 完整物理姿态"
    )
    print(
        f"UI Gamma偏移: {GAMMA_DISPLAY_OFFSET:+.2f}° "
        f"(enabled={APPLY_GAMMA_DISPLAY_OFFSET})"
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

    window.worker.start()

    sys.exit(
        app.exec_()
    )
