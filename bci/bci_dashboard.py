#!/usr/bin/env python3
"""
BCI 实时仪表盘 - OpenBCI Cyton+Daisy (16ch) → 8ch 有效电极
注意力检测 + 情绪识别 (EEG + YOLO 多模态融合) + 8ch 波形展示
"""
import sys, os, time, json, socket, threading, uuid
from collections import deque
import numpy as np

# 添加 communication 模块路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from scipy.signal import resample
from PyQt5 import QtCore, QtWidgets, QtGui
import pyqtgraph as pg

from ros2_bridge import ROS2Bridge
from focus_processing import FocusProcessor
from context_state import update_context
from dashboard_tuya import DashboardTuyaReporter

VOICE_CONTROL_PATH = '/run/user/1000/elf-light-control.json'
VIRTUAL_WAKE_PATH = '/run/user/1000/elf-voice-wake.json'
TEXT_CHAT_REQUEST_PATH = '/run/user/1000/elf-text-chat-request.json'
TEXT_CHAT_RESPONSE_PATH = '/run/user/1000/elf-text-chat-response.json'

# ============================================================
# 通道映射 (对应约束文档 CONSTRAINTS.md)
# 硬件 16ch 数组索引: CH1=FP1, CH2=F7, CH3=F8, CH4=FP2, CH5-8=空, CH9=T5, CH10=O1, CH11=O2, CH12=T6, CH13-16=空
# 提取: [0,1,2,3,8,9,10,11] → 硬件序 [FP1,F7,F8,FP2,T5,O1,O2,T6]
# 模型训练序: [F7,FP1,FP2,F8,T5,O1,O2,T6] → 重排 [1,0,3,2,4,5,6,7]
# ============================================================
HW_EXTRACT = [0, 1, 2, 3, 8, 9, 10, 11]
MODEL_REORDER = [1, 0, 3, 2, 4, 5, 6, 7]
CH_LABELS = ['FP1', 'F7', 'F8', 'FP2', 'T5', 'O1', 'O2', 'T6']
CH_COLORS = ['#00ff88', '#00ccff', '#ff8800', '#ff4444',
             '#88ff00', '#ff00ff', '#ffff00', '#00ffff']

FOCUS_PORT = 12345
EEG_PORT = 12346
SAMPLE_RATE = 125
MODEL_INPUT_SAMPLES = 200
WINDOW_SAMPLES = 5 * SAMPLE_RATE
# 10 FPS is visually continuous for a five-second EEG trace and avoids
# redrawing eight plots at 20 FPS. Acquisition remains exactly 125 Hz.
WAVEFORM_MS = 100
EMOTION_MS = 1000
# One shared probability smoother feeds the GUI, BCI context, Tuya and the
# binary sender.  At the 1.5 s inference interval, alpha=0.25 prevents a
# single bad model window from causing a full emotion jump.
EMOTION_EMA_ALPHA = 0.25


# ----- UDP 接收 (线程安全) -----
class UDPReceiver(QtCore.QThread):
    data_ready = QtCore.pyqtSignal(object)

    def __init__(self, port):
        super().__init__()
        self.port = port
        self._run = True
        self.packets = 0

    def run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
        try:
            sock.bind(('0.0.0.0', self.port))
        except OSError:
            print(f'[WARN] UDP:{self.port} 被占用')
            return
        sock.settimeout(0.3)
        buf = b''
        while self._run:
            try:
                data, _ = sock.recvfrom(16384)
                buf += data
                self.packets += 1
                while True:
                    idx = buf.find(b'\r\n')
                    if idx < 0:
                        break
                    line, buf = buf[:idx], buf[idx + 2:]
                    try:
                        msg = json.loads(line.decode('utf-8'))
                        self.data_ready.emit(msg)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        pass
            except socket.timeout:
                continue
            except Exception as e:
                print(f'[UDP:{self.port}] {e}')
                break
        sock.close()

    def stop(self):
        self._run = False


# ----- 环形缓冲 (线程安全) -----
class RingBuffer:
    def __init__(self, nch, maxlen=2000):
        self.nch = nch
        self.maxlen = maxlen
        self.lock = threading.Lock()
        self._data = np.zeros((maxlen, nch), dtype=np.float32)
        self._size = 0
        self._write = 0

    def push(self, frame):
        self.push_many(np.asarray(frame, dtype=np.float32).reshape(1, self.nch))

    def push_many(self, frames):
        values = np.ascontiguousarray(frames, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != self.nch:
            raise ValueError(f'expected (N, {self.nch}) frames, got {values.shape}')
        if not len(values):
            return
        values = values[-self.maxlen:]
        with self.lock:
            first = min(len(values), self.maxlen - self._write)
            self._data[self._write:self._write + first] = values[:first]
            remaining = len(values) - first
            if remaining:
                self._data[:remaining] = values[first:]
            self._write = (self._write + len(values)) % self.maxlen
            self._size = min(self.maxlen, self._size + len(values))

    def __len__(self):
        with self.lock:
            return self._size

    def tail(self, n=None):
        with self.lock:
            if not self._size:
                return np.zeros((0, self.nch), dtype=np.float32)
            count = self._size if n is None else min(n, self._size)
            start = (self._write - count) % self.maxlen
            if start + count <= self.maxlen:
                return self._data[start:start + count].copy()
            return np.vstack((self._data[start:], self._data[:(start + count) % self.maxlen]))


# ----- 波形面板 (8 通道, 匹配 OpenBCI GUI) -----
class WaveformPanel(pg.GraphicsLayoutWidget):
    def __init__(self):
        super().__init__()
        self.setBackground('k')
        self.curves = []
        self._x = np.arange(WINDOW_SAMPLES, dtype=np.float32)
        self.val_texts = []  # 当前电压值显示

        for i, (label, color) in enumerate(zip(CH_LABELS, CH_COLORS)):
            p = self.addPlot(row=i, col=0)
            p.setLabel('left', label, color=color, size='10pt')
            p.showAxis('bottom', i == 7)
            if i < 7:
                p.getAxis('bottom').setStyle(showValues=False)
            p.hideButtons()
            p.setMouseEnabled(x=False, y=False)
            p.setClipToView(True)
            p.setYRange(-200, 200, padding=0)
            p.setXRange(0, WINDOW_SAMPLES)
            p.disableAutoRange()

            c = p.plot(pen=pg.mkPen(color=color, width=1.5))
            self.curves.append(c)

    def update_data(self, data_8ch):
        """data_8ch: (N, 8), 列对应 CH_LABELS 顺序"""
        if len(data_8ch) < 2:
            return
        x = self._x[:len(data_8ch)]
        for i in range(8):
            self.curves[i].setData(x, data_8ch[:, i])


# ----- 注意力面板 -----
class FocusPanel(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        l = QtWidgets.QVBoxLayout(self)
        l.setContentsMargins(10, 5, 10, 5)
        t = QtWidgets.QLabel('注意力 Focus')
        t.setStyleSheet('color:#aaa;font-size:14pt;font-weight:bold')
        t.setAlignment(QtCore.Qt.AlignCenter)
        l.addWidget(t)
        self.val = QtWidgets.QLabel('--')
        self.val.setStyleSheet('color:#00ff88;font-size:36pt;font-weight:bold')
        self.val.setAlignment(QtCore.Qt.AlignCenter)
        l.addWidget(self.val)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(24)
        self.bar.setStyleSheet(
            "QProgressBar{border:1px solid #333;border-radius:4px;background:#111}"
            "QProgressBar::chunk{background:qlineargradient(x1:0,y1:0,x2:1,y2:0,"
            "stop:0 #00ff88,stop:0.5 #88ff00,stop:1 #ff4444);border-radius:3px}")
        l.addWidget(self.bar)
        self.status = QtWidgets.QLabel('等待数据...')
        self.status.setStyleSheet('color:#888;font-size:12pt')
        self.status.setAlignment(QtCore.Qt.AlignCenter)
        l.addWidget(self.status)
        l.addStretch()

    def set_value(self, v):
        v = float(v)
        self.val.setText(f'{v:.2f}')
        self.bar.setValue(int(v * 100))
        if v < 0.3:
            self.status.setText('分心')
            self.status.setStyleSheet('color:#00ccff;font-size:12pt')
        elif v < 0.7:
            self.status.setText('普通')
            self.status.setStyleSheet('color:#88ff00;font-size:12pt')
        else:
            self.status.setText('高度专注!')
            self.status.setStyleSheet('color:#ff4444;font-size:12pt;font-weight:bold')


# ----- 情绪面板 (支持多模态显示) -----
class EmotionPanel(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        l = QtWidgets.QVBoxLayout(self)
        l.setContentsMargins(10, 5, 10, 5)
        t = QtWidgets.QLabel('情绪 Emotion (EEG)')
        t.setStyleSheet('color:#aaa;font-size:14pt;font-weight:bold')
        t.setAlignment(QtCore.Qt.AlignCenter)
        l.addWidget(t)
        self.bars = []
        for name, color in [('消极', '#4444ff'), ('中性', '#888888'), ('积极', '#ff4444')]:
            bar = QtWidgets.QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setFormat(f'{name}  %v%')
            bar.setStyleSheet(
                f"QProgressBar{{border:1px solid #333;border-radius:3px;"
                f"background:#111;color:#fff;font-size:11pt;text-align:left}}"
                f"QProgressBar::chunk{{background:{color};border-radius:2px}}")
            l.addWidget(bar)
            self.bars.append(bar)
        l.addStretch()

    def set_probs(self, probs):
        for i, p in enumerate(probs):
            self.bars[i].setValue(int(p * 100))


class TextChatWindow(QtWidgets.QMainWindow):
    """Independent text fallback UI served by the resident voice agent."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle('脑电专注助手 · 文字问答')
        self.resize(620, 520)
        self.setStyleSheet('background-color:#1a1a1a;color:#ddd')
        self._pending_id = None
        self._pending_since = 0.0

        central = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QtWidgets.QLabel('文字输入模式（不占用语音唤醒）')
        title.setStyleSheet('color:#8fc7ff;font-size:15pt;font-weight:bold')
        layout.addWidget(title)

        self.history = QtWidgets.QTextBrowser()
        self.history.setOpenExternalLinks(False)
        self.history.setStyleSheet(
            'QTextBrowser{background:#101010;border:1px solid #333;'
            'border-radius:5px;color:#eee;font-size:12pt;padding:8px}')
        self.history.setPlaceholderText('在这里输入问题，AI 会返回文字答案。')
        layout.addWidget(self.history, stretch=1)

        row = QtWidgets.QHBoxLayout()
        self.input = QtWidgets.QLineEdit()
        self.input.setPlaceholderText('输入你的问题…')
        self.input.setStyleSheet(
            'QLineEdit{background:#222;border:1px solid #555;border-radius:4px;'
            'color:#fff;font-size:12pt;padding:8px}')
        self.input.returnPressed.connect(self._send)
        row.addWidget(self.input, stretch=1)
        self.send_button = QtWidgets.QPushButton('发送')
        self.send_button.setMinimumWidth(90)
        self.send_button.setStyleSheet(
            'QPushButton{color:#fff;background:#315f9e;border:1px solid #5c8fd8;'
            'border-radius:5px;font-size:12pt;padding:7px 16px}'
            'QPushButton:hover{background:#3f75bd}'
            'QPushButton:disabled{color:#aaa;background:#333;border-color:#555}')
        self.send_button.clicked.connect(self._send)
        row.addWidget(self.send_button)
        layout.addLayout(row)

        self.status = QtWidgets.QLabel('就绪')
        self.status.setStyleSheet('color:#888;font-size:10pt')
        layout.addWidget(self.status)
        self.setCentralWidget(central)

        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.timeout.connect(self._poll_response)
        self._poll_timer.start(200)

    def _send(self):
        question = self.input.text().strip()
        if not question or self._pending_id:
            return
        request_id = uuid.uuid4().hex
        payload = {'request_id': request_id, 'question': question, 'time': time.time_ns()}
        temporary = TEXT_CHAT_REQUEST_PATH + '.tmp'
        try:
            os.makedirs(os.path.dirname(TEXT_CHAT_REQUEST_PATH), exist_ok=True)
            with open(temporary, 'w', encoding='utf-8') as handle:
                json.dump(payload, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, TEXT_CHAT_REQUEST_PATH)
        except OSError as exc:
            self.history.append(f'系统：发送失败：{exc}')
            return

        self.history.append(f'我：{question}')
        self.history.append('AI：正在思考…')
        self.input.clear()
        self._pending_id = request_id
        self._pending_since = time.monotonic()
        self.send_button.setEnabled(False)
        self.status.setText('正在请求千问或本地模型…')

    def _poll_response(self):
        if not self._pending_id:
            return
        if time.monotonic() - self._pending_since > 45:
            self.history.append('系统：请求超时，语音和按键功能未受影响。')
            self._pending_id = None
            self.send_button.setEnabled(True)
            self.status.setText('请求超时，可重试')
            return
        try:
            with open(TEXT_CHAT_RESPONSE_PATH, 'r', encoding='utf-8') as handle:
                response = json.load(handle)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return
        if response.get('request_id') != self._pending_id:
            return
        answer = response.get('answer') if response.get('ok') else response.get('error', '模型未返回答案')
        cursor = self.history.textCursor()
        cursor.movePosition(QtGui.QTextCursor.End)
        cursor.select(QtGui.QTextCursor.BlockUnderCursor)
        if cursor.selectedText() == 'AI：正在思考…':
            cursor.insertText(f'AI：{answer}')
        else:
            self.history.append(f'AI：{answer}')
        self._pending_id = None
        self.send_button.setEnabled(True)
        self.status.setText('就绪')

    def closeEvent(self, event):
        self._poll_timer.stop()
        event.accept()


# ----- 主窗口 -----
class BCIDashboard(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('BCI 实时仪表盘 (EEG 情绪)')
        self.setStyleSheet('background-color:#1a1a1a')
        self.resize(1100, 800)

        # 数据缓冲: 16ch 全通道 + 8ch 有效通道
        self.buf_16 = RingBuffer(16)
        self.buf_8 = RingBuffer(8)
        self._samples = 0
        self._rate_t0 = time.time()
        self._wave_dirty = False
        # The estimator already uses a six-second spectral window. A short
        # transport EMA removes percentage flicker without adding seconds of
        # avoidable cloud latency.
        self._focus_processor = FocusProcessor(half_life_seconds=0.6)
        self._emotion_probs = None
        self._last_voice_control_time = 0

        # Normal desktop startup uses the one background bridge for TuyaLink,
        # music downlink and OpenAPI lamp forwarding.  Keeping the GUI out of
        # MQTT avoids duplicate connections for the same TuyaLink device.
        self.tuya = None
        if os.environ.get("BCI_TUYA_MODE", "embedded").lower() != "service":
            try:
                self.tuya = DashboardTuyaReporter()
                self.tuya.start()
                print('[Tuya] 仪表盘直连云端已启动')
            except Exception as e:
                print(f'[WARN] Tuya 云端上传未启用: {e}')

        # NPU
        self._rknn = None
        self._init_npu()

        # 二进制协议发送器
        try:
            from communication.elf_sender import ElfSender
            self.sender = ElfSender('localhost', 5566)
        except Exception as e:
            print(f'[WARN] ElfSender 未启用: {e}')
            self.sender = None

        # ROS2 桥接 (发布注意力, 订阅速度)
        try:
            self.ros2 = ROS2Bridge()
            self.ros2.velocity_updated.connect(self._on_robot_velocity)
            print('[ROS2] 桥接已就绪')
        except Exception as e:
            print(f'[WARN] ROS2 桥接未启用: {e}')
            self.ros2 = None

        self._build_ui()
        self.chat_window = TextChatWindow(self)
        self.chat_window.show()

        # UDP
        self.udp_focus = UDPReceiver(FOCUS_PORT)
        self.udp_eeg = UDPReceiver(EEG_PORT)
        self.udp_focus.data_ready.connect(self._on_focus)
        self.udp_eeg.data_ready.connect(self._on_eeg)
        self.udp_focus.start()
        self.udp_eeg.start()

        # 定时器
        self._timer_wave = QtCore.QTimer()
        self._timer_wave.timeout.connect(self._update_wave)
        self._timer_wave.start(WAVEFORM_MS)

        self._timer_emo = QtCore.QTimer()
        self._timer_emo.timeout.connect(self._run_emotion)
        self._timer_emo.start(EMOTION_MS)

        self._timer_rate = QtCore.QTimer()
        self._timer_rate.timeout.connect(self._show_rate)
        self._timer_rate.start(2000)

        # The existing voice assistant writes explicit on/off intents here.
        # The dashboard remains the only Tuya MQTT client and cloud reporter.
        self._timer_voice_control = QtCore.QTimer()
        self._timer_voice_control.timeout.connect(self._consume_voice_control)
        self._timer_voice_control.start(400)

    def _init_npu(self):
        try:
            from rknnlite.api import RKNNLite
            self._rknn = RKNNLite()
            ret = self._rknn.load_rknn(
                '/home/elf/Projects/emotions/EEG-Conformer/eeg_conformer.rknn')
            if ret != 0:
                print(f'[ERROR] RKNN load: {ret}')
                return
            ret = self._rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
            if ret != 0:
                print(f'[ERROR] RKNN init: {ret}')
                return
            print('[NPU] OK')
        except ImportError:
            print('[WARN] rknn-toolkit-lite2 未安装')
        except Exception as e:
            print(f'[ERROR] NPU: {e}')

    def _build_ui(self):
        cw = QtWidgets.QWidget()
        self.setCentralWidget(cw)
        ml = QtWidgets.QVBoxLayout(cw)
        ml.setContentsMargins(5, 5, 5, 5)
        ml.setSpacing(4)

        # A parallel, mouse-triggered wake path.  It writes a tiny atomic
        # event file consumed by voice_assistant; the normal microphone/KWS
        # path remains unchanged.
        wake_row = QtWidgets.QHBoxLayout()
        wake_row.addStretch()
        self.virtual_wake = QtWidgets.QPushButton('🎙  涂鸦唤醒（点击）')
        self.virtual_wake.setToolTip('点击后等同于语音唤醒，会先回应“我在”')
        self.virtual_wake.setMinimumHeight(38)
        self.virtual_wake.setMinimumWidth(220)
        self.virtual_wake.setStyleSheet(
            'QPushButton{color:#fff;background:#315f9e;border:1px solid #5c8fd8;'
            'border-radius:6px;font-size:13pt;font-weight:bold;padding:5px 18px}'
            'QPushButton:hover{background:#3f75bd}'
            'QPushButton:pressed{background:#244878}'
            'QPushButton:disabled{color:#aaa;background:#333;border-color:#555}')
        self.virtual_wake.clicked.connect(self._trigger_virtual_wake)
        wake_row.addWidget(self.virtual_wake)
        wake_row.addStretch()
        ml.addLayout(wake_row)

        # 波形
        self.wave = WaveformPanel()
        ml.addWidget(self.wave, stretch=6)

        # 底部
        bot = QtWidgets.QHBoxLayout()
        self.focus = FocusPanel()
        bot.addWidget(self.focus, stretch=3)
        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.VLine)
        sep.setStyleSheet('color:#333')
        bot.addWidget(sep)
        self.emotion = EmotionPanel()
        bot.addWidget(self.emotion, stretch=3)
        ml.addLayout(bot, stretch=4)

        self._status = QtWidgets.QLabel('等待 UDP 数据...')
        self._status.setStyleSheet('color:#666;font-size:10pt')
        ml.addWidget(self._status)

    def _trigger_virtual_wake(self):
        """Send one atomic wake event to the always-running voice assistant."""
        try:
            directory = os.path.dirname(VIRTUAL_WAKE_PATH)
            os.makedirs(directory, exist_ok=True)
            payload = {
                'time': time.time_ns(),
                'source': 'dashboard_button',
            }
            temporary = VIRTUAL_WAKE_PATH + '.tmp'
            with open(temporary, 'w', encoding='utf-8') as handle:
                json.dump(payload, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, VIRTUAL_WAKE_PATH)
            self.virtual_wake.setText('✓  已触发，等待回应…')
            self.virtual_wake.setEnabled(False)
            QtCore.QTimer.singleShot(1200, self._restore_virtual_wake_button)
            print('[Voice] 仪表盘虚拟按键已触发')
        except OSError as exc:
            self._status.setText(f'虚拟唤醒失败: {exc}')
            print(f'[Voice] 虚拟按键触发失败: {exc}')

    def _restore_virtual_wake_button(self):
        if hasattr(self, 'virtual_wake'):
            self.virtual_wake.setText('🎙  涂鸦唤醒（点击）')
            self.virtual_wake.setEnabled(True)

    # ---- UDP 回调 ----
    def _on_focus(self, msg):
        if msg.get('type') == 'focus':
            value = self._focus_processor.update(msg.get('data'))
            if value is None:
                return
            self.focus.set_value(value)
            # native_focus.py is the single authority for attention and signal
            # validity. The GUI only displays its smoothed copy; writing that
            # copy back here previously raced the acquisition service and
            # delayed/altered the value seen by Tuya.
            if self.tuya:
                self.tuya.report_focus(value)
                self.tuya.update_path_from_focus(value)
            if self.sender:
                self.sender.send_attention(value)
            if self.ros2:
                self.ros2.publish_attention(value)

    def _on_eeg(self, msg):
        if msg.get('type') not in ('timeSeriesFilt', 'timeSeriesRaw'):
            return
        raw = msg['data']
        try:
            arr = np.array(raw, dtype=np.float32)
        except Exception:
            return
        if arr.ndim != 2 or arr.shape[0] != 16:
            return

        nsamp = arr.shape[1]
        self._samples += nsamp

        # Batch writes avoid a lock and a heap allocation for every sample.
        self.buf_16.push_many(arr.T)
        ch8 = arr[HW_EXTRACT, :].T  # (N, 8), hardware order
        self.buf_8.push_many(ch8)
        self._wave_dirty = True
        for sample in ch8:
            if self.sender:
                self.sender.push_eeg(sample)

    def _show_rate(self):
        dt = time.time() - self._rate_t0
        if dt > 0:
            rate = self._samples / dt
            self._status.setText(
                f'UDP 接收: {rate:.0f} 采样/秒 (目标 125Hz) | '
                f'波形缓冲: {len(self.buf_16)} / {self.buf_16.maxlen} | '
                f'UDP包: {self.udp_eeg.packets}')
        self._samples = 0
        self._rate_t0 = time.time()

    def _on_robot_velocity(self, linear, angular):
        if self.sender:
            self.sender.send_robot_velocity(linear, angular)

    def _consume_voice_control(self):
        try:
            with open(VOICE_CONTROL_PATH, 'r', encoding='utf-8') as handle:
                command = json.load(handle)
            command_time = int(command.get('time', 0))
            control = command.get('control')
            if command_time <= self._last_voice_control_time or control not in ('on', 'off'):
                return
            if self.tuya and self.tuya.report_control(control):
                self._last_voice_control_time = command_time
                print(f'[Tuya] 语音灯控已上报: {control}')
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass

    # ---- 定时更新 ----
    def _update_wave(self):
        if not self._wave_dirty:
            return
        self._wave_dirty = False
        # 从 16ch 全缓冲取数据 → 提取 8ch 硬件序 → 显示
        raw16 = self.buf_16.tail(WINDOW_SAMPLES)  # (N, 16)
        if len(raw16) > 0:
            ch8_hw = raw16[:, HW_EXTRACT]  # (N, 8) 按硬件序
            self.wave.update_data(ch8_hw)

    def _run_emotion(self):
        raw = self.buf_8.tail(MODEL_INPUT_SAMPLES)  # (200, 8) 硬件序
        if len(raw) < MODEL_INPUT_SAMPLES or self._rknn is None:
            eeg_probs = None
        else:
            # 重排: 硬件序 [FP1,F7,F8,FP2,T5,O1,O2,T6] → 模型序 [F7,FP1,FP2,F8,T5,O1,O2,T6]
            reorder = raw[:, MODEL_REORDER]  # (200, 8)

            # 转置为 (8, 200)
            d = reorder.T.astype(np.float64)

            # 重采样 125Hz → 200Hz
            d = resample(d, MODEL_INPUT_SAMPLES, axis=1)

            # 逐通道 Z-score (每 200 步更新一次统计量)
            if not hasattr(self, '_ch_mean'):
                self._ch_mean = d.mean(axis=1)
                self._ch_std = d.std(axis=1) + 1e-8
            # 滚动更新归一化统计量 (EMA)
            alpha = 0.01
            self._ch_mean = (1 - alpha) * self._ch_mean + alpha * d.mean(axis=1)
            self._ch_std = (1 - alpha) * self._ch_std + alpha * d.std(axis=1)

            d = (d - self._ch_mean[:, np.newaxis]) / self._ch_std[:, np.newaxis]
            inp = d[np.newaxis, np.newaxis, :, :].astype(np.float32)

            try:
                out = self._rknn.inference(inputs=[inp])
                logits = out[1][0]
                eeg_probs = np.exp(logits) / np.sum(np.exp(logits))
            except Exception:
                eeg_probs = None

        if eeg_probs is not None:
            sample = np.asarray(eeg_probs, dtype=np.float64)
            sample = np.clip(sample, 0.0, None)
            total = float(sample.sum())
            if total > 0.0:
                sample /= total
                if self._emotion_probs is None:
                    self._emotion_probs = sample
                else:
                    self._emotion_probs = (
                        (1.0 - EMOTION_EMA_ALPHA) * self._emotion_probs
                        + EMOTION_EMA_ALPHA * sample
                    )
                    smoothed_total = float(self._emotion_probs.sum())
                    if smoothed_total > 0.0:
                        self._emotion_probs /= smoothed_total

        # When an inference window temporarily fails, hold the last valid
        # smooth value instead of injecting a false neutral result into the
        # display/cloud pipeline.
        probs = (
            self._emotion_probs.copy()
            if self._emotion_probs is not None
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        self.emotion.set_probs(probs.tolist())
        update_context(emotion=(probs[0], probs[1], probs[2]))

        # Only a real NPU inference is eligible for cloud emotion reporting.
        # The neutral value above is a display fallback, never a fake cloud result.
        if self.tuya and eeg_probs is not None:
            self.tuya.update_emotion(*probs.tolist())

        if self.sender and eeg_probs is not None:
            self.sender.send_emotion(*probs.tolist())

    def closeEvent(self, ev):
        self._timer_wave.stop()
        self._timer_emo.stop()
        self._timer_rate.stop()
        self._timer_voice_control.stop()
        self.udp_focus.stop()
        self.udp_eeg.stop()
        if self.ros2:
            self.ros2.shutdown()
        if self.sender:
            self.sender.stop()
        if self.tuya:
            self.tuya.stop()
        if self._rknn:
            self._rknn.release()
        if hasattr(self, 'chat_window'):
            self.chat_window.close()
        ev.accept()


def main():
    pg.setConfigOptions(antialias=False)
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle('Fusion')
    pal = QtGui.QPalette()
    pal.setColor(QtGui.QPalette.Window, QtGui.QColor(26, 26, 26))
    pal.setColor(QtGui.QPalette.WindowText, QtGui.QColor(200, 200, 200))
    app.setPalette(pal)
    dash = BCIDashboard()
    dash.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
