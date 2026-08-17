import os
import torch
import numpy as np
import serial
import serial.tools.list_ports
import time
import threading
import signal
from queue import Queue
import argparse
import struct
from collections import deque
import datetime 

from model import MagneticLSTMTracker
from utils.layer_op import transfer_model

# =========================================================
# 模块 1：时序滑动窗口流式数据加载器
# =========================================================
class DataLoaderOnlineLSTM():
    def __init__(self, seq_len=20):
        super(DataLoaderOnlineLSTM, self).__init__()
        self.seq_len = seq_len
        self.window_buffer = deque(maxlen=self.seq_len)
        
        ports_list = list(serial.tools.list_ports.comports())
        if len(ports_list) <= 0:
            print("[!] ⚠️ 当前电脑未检测到可用串口")
        else:
            print("[*] 自动检测到以下串口: ")
            for comport in ports_list:
                print(f"    - {list(comport)[0]} : {list(comport)[1]}")
        
        signal.signal(signal.SIGINT, self.close)
        time.sleep(1)
        self.queue = Queue(maxsize=5)
        self.t1 = threading.Thread(target=self.read_thread)
        self.flag_running = False

    def open(self, port_name='COM8'):
        try:
            self.m_serial = serial.Serial(port_name, 115200, timeout=1)
            if self.m_serial.isOpen():
                print(f"[*] ✅ 成功连接单片机串口: {port_name}")
                self.m_serial.write('Run Ascii\r\n'.encode('utf-8'))
                return True
            return False
        except Exception as e:
            print(f"[错误] 串口打开失败: {e}")
            return False

    def close(self, signal=None, frame=None):
        self.flag_running = False
        if hasattr(self, 't1') and self.t1.is_alive():
            self.t1.join()

        if hasattr(self, 'm_serial') and self.m_serial.isOpen():
            self.m_serial.write('Stop\r\n'.encode('utf-8'))
            self.m_serial.close()
        print('\n[*] 🛑 已安全关闭串口并退出程序.')
        exit()

    def start_read(self):
        self.flag_running = True
        self.geo_cnt = 0
        self.geo_data = np.zeros(75, dtype=np.double)
        self.t1.start()
        print("[*] 🧵 后台二进制解析线程已启动，锁定 DEADBEEF 帧头中...")

    def read_thread(self):
        buffer = b''
        sync_word = b'\xde\xad\xbe\xef' 
        frame_size = 300

        while self.flag_running:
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

    def get_tensor_data(self):
        if self.queue.empty():
            return None, False

        floats_tuple = self.queue.get()
        data = np.array(floats_tuple, dtype=np.double)

        if len(data) != 75:
            return None, False

        if self.geo_cnt < 50:    
            self.geo_data = self.geo_data + data
            self.geo_cnt = self.geo_cnt + 1
            if self.geo_cnt == 50:
                self.geo_data = self.geo_data / 50.0
                print("\n[*] ✅ 动态环境底噪校准完成！时序队列开始填充...")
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

# =========================================================
# 辅助函数：绘制动态 ASCII 进度条
# =========================================================
def draw_bar(val, min_val, max_val, length=12):
    """将数值映射为固定长度的视觉滑动条"""
    norm = (val - min_val) / (max_val - min_val)
    cursor = int(norm * length)
    cursor = max(0, min(length, cursor))
    return f"[{'-' * cursor}O{'-' * (length - cursor)}]"

# =========================================================
# 模块 2：流式推理控制中心
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=str, default='COM8', help='硬件传感器实际接入串口')
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--model_path', type=str, default='./results/opposing-magne_10mm/best_test_model.pt')
    parser.add_argument('--seq_len', type=int, default=20, help='时序网络记忆步长，须与训练绝对对齐')
    cfg = parser.parse_args()

    device = torch.device(f"cuda:{cfg.gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"[*] 启动工业级 6-DoF LSTM 实时在线解算系统，计算核心: {device}")

    model = MagneticLSTMTracker(seq_len=cfg.seq_len).to(device)
    if not os.path.exists(cfg.model_path): 
        print(f"[错误] 未在目标路径下寻获模型权重: {cfg.model_path}")
        return
        
    model = transfer_model(cfg.model_path, model, device)
    model.eval()
    print(f"[*] ✅ 对置磁铁专用 MagneticLSTMTracker 大模型加载圆满成功！")

    cali_flag = torch.tensor([False], dtype=torch.bool).to(device)

    data_loader = DataLoaderOnlineLSTM(seq_len=cfg.seq_len)
    if not data_loader.open(cfg.port):
        return
    data_loader.start_read()

    print("[*] ⏳ [极其重要]：请确保物理磁铁此时远离传感器板！正在采集背景环境地磁底噪...")

    # 初始化 CSV 日志文件
    os.makedirs("results/online_logs", exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"results/online_logs/live_track_{timestamp}.csv"
    
    with open(log_filename, "w") as log_file:
        log_file.write("Frame,X(mm),Y(mm),Z(mm),Alpha(deg),Beta(deg),Gamma(deg)\n")
    print(f"[*] 📝 实时日志已就绪，文件将保存在: {log_filename}")

    print_cnt = 0
    total_frames = 0

    try:
        with open(log_filename, "a") as log_file:
            while True:
                tensor_data, is_ready = data_loader.get_tensor_data()
                
                if tensor_data is None:
                    continue
                    
                if not is_ready:
                    if data_loader.geo_cnt < 50:
                        print(f"\r[地磁底噪剥离中] 进度: {data_loader.geo_cnt}/50", end="")
                    else:
                        print(f"\r[时序队列冷启动] 窗口缓冲填充进度: {len(data_loader.window_buffer)}/{cfg.seq_len}", end="")
                    continue

                field_strength = torch.sum(torch.abs(tensor_data[0, -1])).item()
                if field_strength < 0.1:  
                    print(f"\r[系统待机中] 正在等待对置磁铁进入有效追踪范围...               ", end="")
                    continue

                tensor_data = tensor_data.to(device)

                with torch.no_grad():
                    pos_pred, ori_pred, _ = model((cali_flag, tensor_data))

                ori_pred[:, 0:2] = torch.nn.functional.normalize(ori_pred[:, 0:2], p=2, dim=1)
                ori_pred[:, 2:4] = torch.nn.functional.normalize(ori_pred[:, 2:4], p=2, dim=1)
                ori_pred[:, 4:6] = torch.nn.functional.normalize(ori_pred[:, 4:6], p=2, dim=1)
                
                alpha = np.degrees(np.arctan2(ori_pred[0, 0].item(), ori_pred[0, 1].item()))
                beta  = np.degrees(np.arctan2(ori_pred[0, 2].item(), ori_pred[0, 3].item()))
                gamma = np.degrees(np.arctan2(ori_pred[0, 4].item(), ori_pred[0, 5].item()))
                
                pos = pos_pred[0].cpu().numpy()
                total_frames += 1

                # 将数据写入日志
                log_file.write(f"{total_frames},{pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f},{alpha:.3f},{beta:.3f},{gamma:.3f}\n")
                if total_frames % 50 == 0:
                    log_file.flush()

                # --- 视觉优化与降帧打印 ---
                print_cnt += 1
                if print_cnt % 5 == 0:
                    # 仅保留 Gamma 轴的动态条展示二义性的破除 (长度设为 30，更显眼)
                    gamma_bar = draw_bar(gamma, -180.0, 180.0, 30) 
                    
                    # 打印全景 6-DoF 数据
                    print(f"X:{pos[0]:6.1f} Y:{pos[1]:6.1f} Z:{pos[2]:6.1f} | α:{alpha:6.1f}° β:{beta:6.1f}° | γ:{gamma:6.1f}° {gamma_bar}")

    except KeyboardInterrupt:
        data_loader.close()

if __name__ == "__main__":
    main()