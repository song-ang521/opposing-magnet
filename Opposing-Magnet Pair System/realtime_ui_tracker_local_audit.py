# -*- coding: utf-8 -*-
"""
realtime_ui_tracker_local_audit.py

本地 Windows 实时推理审计版
--------------------------
基于你原来本地可以正常运行的 PyQt5 + Serial + MagneticLSTMTracker 代码重写。

核心原则：
1. 保留本地运行方式，不要求命令行参数。
2. 模型路径直接写成本地 Windows 绝对路径。
3. 新 fixedreshape / V1 / V2 模型使用正确输入排列：
      75 -> (5,5,3) -> (3,5,5)
4. 不做 Gamma 180°人工修正，不做角度滤波。
5. CSV 同时保存模型原始位姿、Raw75、Clean75、时间戳、丢帧和 Gamma circular jump。
6. 如果串口队列发生丢帧，会清空 LSTM 20 帧窗口，避免不连续序列进入模型。
7. 低场数据不进入 LSTM 窗口。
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

# 仅影响右侧 3D 显示；不会改变模型输出和 CSV
GAMMA_DISPLAY_OFFSET = 26.0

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
            "6-DoF 实时在线跟踪系统 - Local Audit"
        )

        self.resize(
            1500,
            750
        )

        central_widget = QWidget()
        self.setCentralWidget(
            central_widget
        )

        layout = QHBoxLayout(
            central_widget
        )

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
        ])

        self.sensors_plot = gl.GLScatterPlotItem(
            pos=sensor_positions,
            color=(0, 0.8, 1, 0.7),
            size=8,
            pxMode=True
        )

        self.view_pos.addItem(
            self.sensors_plot
        )

        axis_x = gl.GLLinePlotItem(
            pos=np.array([[0,0,0], [80,0,0]]),
            color=(1, 0.2, 0.2, 1),
            width=4,
            antialias=True
        )

        axis_y = gl.GLLinePlotItem(
            pos=np.array([[0,0,0], [0,80,0]]),
            color=(0.2, 1, 0.2, 1),
            width=4,
            antialias=True
        )

        axis_z = gl.GLLinePlotItem(
            pos=np.array([[0,0,0], [0,0,80]]),
            color=(0.2, 0.5, 1, 1),
            width=4,
            antialias=True
        )

        self.view_pos.addItem(axis_x)
        self.view_pos.addItem(axis_y)
        self.view_pos.addItem(axis_z)

        self.trajectory_pts = np.empty(
            (0, 3)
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

        self.shadow_line = gl.GLLinePlotItem(
            pos=np.empty((0, 3)),
            color=(1, 1, 1, 0.5),
            width=2,
            antialias=True
        )

        self.shadow_dot = gl.GLScatterPlotItem(
            pos=np.empty((0, 3)),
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
        # 右：姿态
        # ====================================================

        self.view_ori = gl.GLViewWidget()
        self.view_ori.opts["distance"] = 45

        layout.addWidget(
            self.view_ori
        )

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
            100,
            100,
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

        axis_x_ori = gl.GLLinePlotItem(
            pos=np.array([[0,0,0], [30,0,0]]),
            color=(1, 0.2, 0.2, 1),
            width=4,
            antialias=True
        )

        axis_y_ori = gl.GLLinePlotItem(
            pos=np.array([[0,0,0], [0,30,0]]),
            color=(0.2, 1, 0.2, 1),
            width=4,
            antialias=True
        )

        axis_z_ori = gl.GLLinePlotItem(
            pos=np.array([[0,0,0], [0,0,30]]),
            color=(0.2, 0.5, 1, 1),
            width=4,
            antialias=True
        )

        self.view_ori.addItem(axis_x_ori)
        self.view_ori.addItem(axis_y_ori)
        self.view_ori.addItem(axis_z_ori)

        mesh_data = gl.MeshData.cylinder(
            rows=15,
            cols=30,
            radius=[5.0, 5.0],
            length=10.0
        )

        self.mag_red = gl.GLMeshItem(
            meshdata=mesh_data,
            smooth=True,
            color=(1.0, 0.2, 0.2, 0.9),
            shader="shaded"
        )

        self.mag_blue = gl.GLMeshItem(
            meshdata=mesh_data,
            smooth=True,
            color=(0.2, 0.6, 1.0, 0.9),
            shader="shaded"
        )

        self.view_ori.addItem(
            self.mag_red
        )

        self.view_ori.addItem(
            self.mag_blue
        )

        self.history_pos = []

        self.status_label = QLabel(
            central_widget
        )

        self.status_label.setStyleSheet(
            "color: white; "
            "font-family: Consolas; "
            "font-size: 14px; "
            "background-color: rgba(0,0,0,100); "
            "padding: 5px;"
        )

        self.status_label.move(
            20,
            680
        )

        self.status_label.resize(
            1200,
            30
        )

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
            f"UI 3帧均值:\n"
            f"{smooth_x:7.1f}, "
            f"{smooth_y:7.1f}, "
            f"{smooth_z:7.1f}"
        )

        self.hud_pos.adjustSize()

        # ---------------- 姿态 ----------------
        # 这里显示模型真实 Alpha/Beta/Gamma。
        # 不再把 Alpha/Beta 假装显示为0。
        display_gamma = (
            gamma + GAMMA_DISPLAY_OFFSET
        )

        self.hud_ori.setText(
            "🔄 模型原始姿态输出 (deg)\n"
            f"Alpha : {alpha:8.2f}\n"
            f"Beta  : {beta:8.2f}\n"
            f"Gamma : {gamma:8.2f}\n"
            "-------------------------\n"
            "右侧3D仍为 Gamma-only 调试显示\n"
            f"3D Gamma : {display_gamma:8.2f}\n"
            f"Offset    : {GAMMA_DISPLAY_OFFSET:+.2f}°"
        )

        self.hud_ori.adjustSize()

        # ---------------- 位置轨迹 ----------------
        new_pt = np.array([
            [smooth_x, smooth_y, smooth_z]
        ])

        self.trajectory_pts = np.vstack([
            self.trajectory_pts,
            new_pt
        ])

        if len(self.trajectory_pts) > 500:
            self.trajectory_pts = (
                self.trajectory_pts[-500:]
            )

        self.line_plot.setData(
            pos=self.trajectory_pts
        )

        shadow_line_pts = np.array([
            [smooth_x, smooth_y, smooth_z],
            [smooth_x, smooth_y, 0]
        ])

        self.shadow_line.setData(
            pos=shadow_line_pts
        )

        self.shadow_dot.setData(
            pos=np.array([
                [smooth_x, smooth_y, 0]
            ])
        )

        # ---------------- 右侧3D ----------------
        # 当前研究重点仍然是 Gamma branch jump。
        # 所以3D仅显示Gamma，不人为把Alpha/Beta旋转映射进来。
        for mag, offset_x in [
            (self.mag_red, 5.0),
            (self.mag_blue, -5.0)
        ]:

            tr = pg.Transform3D()

            tr.rotate(
                display_gamma,
                0,
                0,
                1
            )

            tr.translate(
                offset_x,
                0,
                -5.0
            )

            mag.setTransform(
                tr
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
    print("LOCAL REALTIME TRACKER - AUDIT VERSION")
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
