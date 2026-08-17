import os
import sys
import time
import struct
import threading
import datetime
from queue import Queue
from collections import deque
import numpy as np
import pandas as pd

from PyQt5.QtWidgets import QApplication, QMainWindow, QHBoxLayout, QWidget, QLabel
from PyQt5.QtCore import QThread, pyqtSignal
import pyqtgraph as pg
import pyqtgraph.opengl as gl

import torch
import serial
import serial.tools.list_ports

from model import MagneticLSTMTracker
from utils.layer_op import transfer_model

# =========================================================
# 模块 1：后台实时串口采集与 LSTM 模型推理线程
# =========================================================
class RealtimeInferenceWorker(QThread):
    # 定义发射给 UI 线程的信号：X, Y, Z, Alpha, Beta, Gamma
    data_ready = pyqtSignal(float, float, float, float, float, float)
    # 定义状态提示信号，用于在 UI 或控制台显示状态信息
    status_ready = pyqtSignal(str)

    def __init__(self, port_name='COM8', model_path='./results/opposing-magne_10mm/best_test_model.pt', seq_len=20):
        super().__init__()
        self.port_name = port_name
        self.model_path = model_path
        self.seq_len = seq_len
        self.running = True
        
        # 串口数据缓冲与队列
        self.queue = Queue(maxsize=5)
        self.window_buffer = deque(maxlen=self.seq_len)
        self.geo_cnt = 0
        self.geo_data = np.zeros(75, dtype=np.double)
        
        # 建立读取原始二进制的辅助线程
        self.read_t = threading.Thread(target=self._serial_read_task)
        self.m_serial = None
        
        # 初始化模型
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = MagneticLSTMTracker(seq_len=self.seq_len).to(self.device)
        self.cali_flag = torch.tensor([False], dtype=torch.bool).to(self.device)
        
        # 初始化日志 CSV
        os.makedirs("results/online_logs", exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_filename = f"results/online_logs/live_track_{timestamp}.csv"
        with open(self.log_filename, "w") as log_file:
            log_file.write("Frame,X(mm),Y(mm),Z(mm),Alpha(deg),Beta(deg),Gamma(deg)\n")
        self.total_frames = 0

    def open_serial(self):
        try:
            self.m_serial = serial.Serial(self.port_name, 115200, timeout=1)
            if self.m_serial.isOpen():
                self.status_ready.emit(f"[*] ✅ 成功连接单片机串口: {self.port_name}")
                self.m_serial.write('Run Ascii\r\n'.encode('utf-8'))
                return True
            return False
        except Exception as e:
            self.status_ready.emit(f"[错误] 串口打开失败: {e}")
            return False

    def _serial_read_task(self):
        """后台独立小线程：死磕单片机的 DEADBEEF 和 75维 float 数据"""
        buffer = b''
        sync_word = b'\xde\xad\xbe\xef' 
        frame_size = 300

        while self.running:
            try:
                if self.m_serial.in_waiting > 0:
                    buffer += self.m_serial.read(self.m_serial.in_waiting)
                else:
                    time.sleep(0.001)
                    continue

                while True:
                    idx = buffer.find(sync_word)
                    if idx == -1:
                        buffer = buffer[-3:] if len(buffer) >= 3 else buffer
                        break

                    if len(buffer) >= idx + 4 + frame_size:
                        frame_bytes = buffer[idx + 4 : idx + 4 + frame_size]
                        buffer = buffer[idx + 4 + frame_size :]

                        try:
                            floats = struct.unpack('<75f', frame_bytes)
                            if self.queue.full():
                                self.queue.get() 
                            self.queue.put(floats)
                        except struct.error:
                            pass
                    else:
                        break
            except Exception:
                pass

    def load_model(self):
        if not os.path.exists(self.model_path): 
            self.status_ready.emit(f"[错误] 未寻获模型权重: {self.model_path}")
            return False
        self.model = transfer_model(self.model_path, self.model, self.device)
        self.model.eval()
        self.status_ready.emit(f"[*] ✅ 模型加载成功！运算核心: {self.device}")
        return True

    def get_tensor_data(self):
        if self.queue.empty():
            return None, False

        floats_tuple = self.queue.get()
        data = np.array(floats_tuple, dtype=np.double)

        if len(data) != 75:
            return None, False

        if self.geo_cnt < 50:    
            self.geo_data = self.geo_data + data
            self.geo_cnt += 1
            if self.geo_cnt == 50:
                self.geo_data = self.geo_data / 50.0
                self.status_ready.emit("[*] ✅ 动态环境底噪校准完成！")
            return None, False
        else:
            data_clean = data - self.geo_data
            frame_shaped = data_clean.reshape(3, 5, 5) / 10000.0
            
            self.window_buffer.append(frame_shaped)
            
            if len(self.window_buffer) < self.seq_len:
                return None, False
            
            sequence_np = np.array(self.window_buffer)
            tensor_data = torch.from_numpy(sequence_np).unsqueeze(0).float()
            return tensor_data, True

    def run(self):
        """QThread 核心执行逻辑"""
        if not self.open_serial():
            return
        if not self.load_model():
            return
            
        self.read_t.start()
        self.status_ready.emit("[*] ⏳ [极其重要]：请确保物理磁铁此时远离传感器板！正在采集底噪...")

        with open(self.log_filename, "a") as log_file:
            while self.running:
                tensor_data, is_ready = self.get_tensor_data()
                
                if tensor_data is None:
                    continue
                    
                if not is_ready:
                    continue

                field_strength = torch.sum(torch.abs(tensor_data[0, -1])).item()
                if field_strength < 0.1:  
                    continue

                tensor_data = tensor_data.to(self.device)

                # ================= 核心推理 =================
                with torch.no_grad():
                    pos_pred, ori_pred, _ = self.model((self.cali_flag, tensor_data))

                ori_pred[:, 0:2] = torch.nn.functional.normalize(ori_pred[:, 0:2], p=2, dim=1)
                ori_pred[:, 2:4] = torch.nn.functional.normalize(ori_pred[:, 2:4], p=2, dim=1)
                ori_pred[:, 4:6] = torch.nn.functional.normalize(ori_pred[:, 4:6], p=2, dim=1)
                
                # 完全保留模型原生输出，不做任何 180 度翻转过滤干预
                alpha = np.degrees(np.arctan2(ori_pred[0, 0].item(), ori_pred[0, 1].item()))
                beta  = np.degrees(np.arctan2(ori_pred[0, 2].item(), ori_pred[0, 3].item()))
                gamma = np.degrees(np.arctan2(ori_pred[0, 4].item(), ori_pred[0, 5].item()))
                pos = pos_pred[0].cpu().numpy()
                
                # ================= 日志记录 =================
                self.total_frames += 1
                log_file.write(f"{self.total_frames},{pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f},{alpha:.3f},{beta:.3f},{gamma:.3f}\n")
                if self.total_frames % 50 == 0:
                    log_file.flush()

                # 将解算出来的 6 自由度数据发送给前端 UI
                self.data_ready.emit(pos[0], pos[1], pos[2], alpha, beta, gamma)

    def stop(self):
        self.running = False
        if hasattr(self, 'read_t') and self.read_t.is_alive():
            self.read_t.join()
        if self.m_serial and self.m_serial.isOpen():
            self.m_serial.write('Stop\r\n'.encode('utf-8'))
            self.m_serial.close()
            print('\n[*] 🛑 已安全关闭串口.')


# =========================================================
# 模块 2：前端 3D 渲染 UI 面板 (物理贴合 + 锁定模式)
# =========================================================
class PoseTrackerUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("6-DoF 实时在线跟踪系统 - 硬件实机连线 (排查模式)")
        self.resize(1500, 750)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QHBoxLayout(central_widget)

        # ------------------ 左眼：3D 空间坐标系 ------------------
        self.view_pos = gl.GLViewWidget()
        self.view_pos.opts['distance'] = 350 
        self.view_pos.opts['elevation'] = 35 
        layout.addWidget(self.view_pos)

        self.hud_pos = QLabel(self.view_pos)
        self.hud_pos.setStyleSheet("color: #00FF00; font-family: Consolas; font-size: 16px; font-weight: bold; background-color: rgba(0,0,0,180); padding: 10px; border-radius: 8px;")
        self.hud_pos.move(20, 20)

        sensor_positions = np.array([
            [100.5, 99.6, 1.7], [50.7, 100.0, 1.1], [1.4, 99.5, 0.8], [-48.9, 99.7, 0.6], [-99.0, 99.1, 0.8],
            [100.5, 50.4, 1.2], [50.9, 49.8, 1.1], [1.2, 49.7, 0.8], [-48.9, 49.4, 0.7], [-99.0, 49.0, 1.0],
            [100.7, 0.5, 1.1], [50.9, 0.0, 1.0], [1.2, -0.1, 0.9], [-48.8, -0.6, 0.8], [-99.0, -0.9, 1.1],
            [100.9, -49.7, 1.0], [51.0, -50.0, 1.1], [1.2, -50.0, 1.0], [-48.8, -50.5, 0.9], [-98.7, -50.8, 1.4],
            [101.0, -99.9, 1.2], [51.1, -99.9, 1.4], [1.2, -100.1, 1.1], [-48.8, -100.4, 1.3], [-98.5, -100.6, 1.9]
        ])
        self.sensors_plot = gl.GLScatterPlotItem(pos=sensor_positions, color=(0, 0.8, 1, 0.7), size=8, pxMode=True)
        self.view_pos.addItem(self.sensors_plot)

        axis_x = gl.GLLinePlotItem(pos=np.array([[0,0,0], [80,0,0]]), color=(1, 0.2, 0.2, 1), width=4, antialias=True)
        axis_y = gl.GLLinePlotItem(pos=np.array([[0,0,0], [0,80,0]]), color=(0.2, 1, 0.2, 1), width=4, antialias=True)
        axis_z = gl.GLLinePlotItem(pos=np.array([[0,0,0], [0,0,80]]), color=(0.2, 0.5, 1, 1), width=4, antialias=True)
        self.view_pos.addItem(axis_x)
        self.view_pos.addItem(axis_y)
        self.view_pos.addItem(axis_z)

        self.trajectory_pts = np.empty((0, 3))
        self.line_plot = gl.GLLinePlotItem(pos=self.trajectory_pts, color=(0, 1, 0.2, 1), width=3, antialias=True)
        self.view_pos.addItem(self.line_plot)
        self.shadow_line = gl.GLLinePlotItem(pos=np.empty((0, 3)), color=(1, 1, 1, 0.5), width=2, antialias=True)
        self.view_pos.addItem(self.shadow_line)
        self.shadow_dot = gl.GLScatterPlotItem(pos=np.empty((0, 3)), color=(1, 1, 1, 0.9), size=12, pxMode=True)
        self.view_pos.addItem(self.shadow_dot)

        # ------------------ 右眼：红蓝双磁铁相对姿态 ------------------
        self.view_ori = gl.GLViewWidget()
        self.view_ori.opts['distance'] = 45 
        layout.addWidget(self.view_ori)

        self.hud_ori = QLabel(self.view_ori)
        self.hud_ori.setStyleSheet("color: #00BFFF; font-family: Consolas; font-size: 16px; font-weight: bold; background-color: rgba(0,0,0,180); padding: 10px; border-radius: 8px;")
        self.hud_ori.move(20, 20)

        grid_ori = gl.GLGridItem()
        grid_ori.setSize(100, 100, 0)
        grid_ori.setSpacing(10, 10, 0)
        self.view_ori.addItem(grid_ori)

        axis_x_ori = gl.GLLinePlotItem(pos=np.array([[0,0,0], [30,0,0]]), color=(1, 0.2, 0.2, 1), width=4, antialias=True)
        axis_y_ori = gl.GLLinePlotItem(pos=np.array([[0,0,0], [0,30,0]]), color=(0.2, 1, 0.2, 1), width=4, antialias=True)
        axis_z_ori = gl.GLLinePlotItem(pos=np.array([[0,0,0], [0,0,30]]), color=(0.2, 0.5, 1, 1), width=4, antialias=True)
        self.view_ori.addItem(axis_x_ori)
        self.view_ori.addItem(axis_y_ori)
        self.view_ori.addItem(axis_z_ori)

        # 精确贴合物理解剖尺寸：半径 5.0mm，高 10.0mm
        mesh_data = gl.MeshData.cylinder(rows=15, cols=30, radius=[5.0, 5.0], length=10.0)
        self.mag_red = gl.GLMeshItem(meshdata=mesh_data, smooth=True, color=(1.0, 0.2, 0.2, 0.9), shader='shaded')
        self.mag_blue = gl.GLMeshItem(meshdata=mesh_data, smooth=True, color=(0.2, 0.6, 1.0, 0.9), shader='shaded')
        self.view_ori.addItem(self.mag_red)
        self.view_ori.addItem(self.mag_blue)

        self.history_pos = []
        self.GAMMA_OFFSET = 26.0 
        
        # 控制台状态栏提示标签
        self.status_label = QLabel(central_widget)
        self.status_label.setStyleSheet("color: white; font-family: Consolas; font-size: 14px; background-color: rgba(0,0,0,100); padding: 5px;")
        self.status_label.move(20, 680)
        self.status_label.resize(800, 30)

    def print_status(self, msg):
        """将后台线程的状态打印到 UI 上方和控制台"""
        print(msg)
        self.status_label.setText(msg)

    def process_and_update(self, raw_x, raw_y, raw_z, alpha, beta, gamma):
        """接收模型输出，更新 UI 画布 (完全原汁原味的二义性展示)"""
        # 平滑位置轨迹
        self.history_pos.append([raw_x, raw_y, raw_z])
        if len(self.history_pos) > 3:
            self.history_pos.pop(0)
        avg_pos = np.mean(self.history_pos, axis=0)
        smooth_x, smooth_y, smooth_z = avg_pos[0], avg_pos[1], avg_pos[2]
        
        self.hud_pos.setText(f"📍 实时空间坐标 (mm)\n"
                             f"X 轴: {smooth_x:7.1f} (红)\n"
                             f"Y 轴: {smooth_y:7.1f} (绿)\n"
                             f"Z 轴: {smooth_z:7.1f} (蓝)")
        self.hud_pos.adjustSize()

        # HUD 锁定模式文本 (依然接收模型的真实 Alpha/Beta 数据记录到了 CSV 中，只是 UI 不动)
        self.hud_ori.setText(f"🔄 物理锁定排查模式 (deg)\n"
                             f"Alpha(Roll) :     0.0 (已锁定)\n"
                             f"Beta (Pitch):     0.0 (已锁定)\n"
                             f"Gamma(Yaw)  : {gamma:7.1f}")
        self.hud_ori.adjustSize()

        # 更新轨迹线
        new_pt = np.array([[smooth_x, smooth_y, smooth_z]])
        self.trajectory_pts = np.vstack([self.trajectory_pts, new_pt])
        if len(self.trajectory_pts) > 500:
            self.trajectory_pts = self.trajectory_pts[-500:]
        self.line_plot.setData(pos=self.trajectory_pts)

        shadow_line_pts = np.array([[smooth_x, smooth_y, smooth_z], [smooth_x, smooth_y, 0]])
        self.shadow_line.setData(pos=shadow_line_pts)
        self.shadow_dot.setData(pos=np.array([[smooth_x, smooth_y, 0]]))

        # ====== 原汁原味的排查模式公转矩阵计算 ======
        calibrated_gamma = gamma + self.GAMMA_OFFSET
        
        # 强制锁死局部自转，专注于排查公转 Gamma 的跳变
        display_alpha = 0.0
        display_beta = 0.0

        for mag, offset_x in [(self.mag_red, 5.0), (self.mag_blue, -5.0)]:
            tr = pg.Transform3D()
            # 3. 产生公转
            tr.rotate(calibrated_gamma, 0, 0, 1)
            # 2. X 轴向外推开刚好 5.0，完美贴合。Z轴下移 5.0 贴地
            tr.translate(offset_x, 0, -5.0)
            # 1. 局部自转（已锁死 0.0）
            tr.rotate(display_beta, 0, 1, 0)
            tr.rotate(display_alpha, 1, 0, 0)
            mag.setTransform(tr)

    def closeEvent(self, event):
        """安全退出，释放串口和后台线程"""
        if hasattr(self, 'worker'):
            self.worker.stop()
            self.worker.wait()
        event.accept()

# =========================================================
# 程序主入口
# =========================================================
if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = PoseTrackerUI()
    window.show()
    
    # 建立并启动实时推理线程（硬编码串口 COM8，模型路径固定）
    HARDCODED_PORT = 'COM8'
    HARDCODED_MODEL = './results/opposing-magne_10mm/best_test_model.pt'
    
    window.worker = RealtimeInferenceWorker(port_name=HARDCODED_PORT, model_path=HARDCODED_MODEL)
    window.worker.data_ready.connect(window.process_and_update)
    window.worker.status_ready.connect(window.print_status)
    window.worker.start()
    
    sys.exit(app.exec_())