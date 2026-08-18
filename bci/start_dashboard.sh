#!/bin/bash
# ============================================================
#  BCI 一键启动: OpenBCI GUI + 仪表盘
# ============================================================
source /opt/ros/humble/setup.bash
source /home/elf/Projects/xiaoche_ws/install/setup.bash
BASE_DIR="/home/elf/Projects/bci"
GUI_LAUNCHER="$BASE_DIR/OpenBCI_GUI_source/build_output/OpenBCI_GUI"
GUI_DATA_DIR="$BASE_DIR/OpenBCI_GUI"
GUI_LOG="/tmp/openbci_gui.log"
BRAINFLOW_JAR="$BASE_DIR/OpenBCI_GUI_source/build_output/lib/brainflow.jar"
BRAINFLOW_JAR_BAK="$BASE_DIR/OpenBCI_GUI_source/build_output/lib/brainflow.jar.bak"
PY_BRAINFLOW_LIB="/home/elf/miniforge3/envs/eeg/lib/python3.10/site-packages/brainflow/lib"
SETTINGS_SRC="$GUI_DATA_DIR/Settings/DaisyUserSettings.json"
SERIAL_DEVICES=("/dev/ttyUSB0" "/dev/ttyUSB1" "/dev/ttyACM0" "/dev/ttyACM1")
PYTHON="/home/elf/miniforge3/envs/eeg/bin/python3"

# The optional lamp Cloud API module reads credentials exclusively from this
# owner-readable environment file.  It is intentionally not required when a
# team has not configured a physical lamp yet.
LAMP_DASHBOARD_ENV="/home/elf/tuya_eeg/lamp_cloud_dashboard.env"
if [ -f "$LAMP_DASHBOARD_ENV" ]; then
    set -a
    . "$LAMP_DASHBOARD_ENV"
    set +a
fi

if [ -n "${TUYA_CLOUD_ACCESS_ID:-}" ] && \
   [ -n "${TUYA_CLOUD_ACCESS_SECRET:-}" ] && \
   [ -n "${TUYA_LAMP_DEVICE_ID:-}" ]; then
    echo "[Tuya] 仪表盘模式：脑电上报、云端自动化和小灯 OpenAPI 转发均已启用"
else
    echo "[Tuya] 仪表盘模式：脑电 TuyaLink 上报和云端自动化可用；小灯 OpenAPI 转发未配置"
    echo "[Tuya] 请配置 /home/elf/tuya_eeg/lamp_cloud.env 后重新打开仪表盘"
fi

if [ "${USE_LEGACY_GUI:-0}" != "1" ]; then
    echo "[BCI] Starting dashboard-bound EEG and Tuya services..."
    for proc in $(pgrep -f 'bci_dashboard.py' 2>/dev/null); do
        kill "$proc" 2>/dev/null
    done
    sleep 1
    for proc in $(pgrep -f 'bci_dashboard.py' 2>/dev/null); do
        kill -KILL "$proc" 2>/dev/null
    done
    DASHBOARD_UNITS=(
        native-focus.service
        tuya-eeg.service
        bci-to-tuya.service
        tuya-music-command-player.service
    )
    cleanup_dashboard_services() {
        echo "[BCI] Dashboard closed; stopping EEG and Tuya services..."
        systemctl --user stop "${DASHBOARD_UNITS[@]}" 2>/dev/null || true
    }
    trap cleanup_dashboard_services EXIT INT TERM
    systemctl --user start "${DASHBOARD_UNITS[@]}"
    export QT_QPA_PLATFORM_PLUGIN_PATH="/home/elf/miniforge3/envs/eeg/plugins/platforms"
    cd "$BASE_DIR"
    "$PYTHON" -u bci_dashboard.py
    exit $?
fi

GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; CYAN='\033[0;36m'; NC='\033[0m'
echo -e "${CYAN}============================================================${NC}"
echo -e "${CYAN}   BCI 实时系统 - 一键启动${NC}"
echo -e "${CYAN}============================================================${NC}"

# 清理残留
for proc in $(ps aux | grep -iE "[O]penBCI_GUI|[b]ci_dashboard" | awk '{print $2}'); do
    kill "$proc" 2>/dev/null
done
sleep 1
echo -e "${YELLOW}[*] 已清理${NC}"

# 修补 brainflow JAR
mkdir -p /tmp/bci_check_$$
cd /tmp/bci_check_$$
jar xf "$BRAINFLOW_JAR" brainflow/libBoardController.so 2>/dev/null
arch=$(file brainflow/libBoardController.so 2>/dev/null | grep -o 'ARM aarch64')
rm -rf /tmp/bci_check_$$

if [ -z "$arch" ]; then
    echo -e "${YELLOW}[*] 修补 brainflow JAR...${NC}"
    [ ! -f "$BRAINFLOW_JAR_BAK" ] && cp "$BRAINFLOW_JAR" "$BRAINFLOW_JAR_BAK"
    tmp=/tmp/bci_jar_$$; rm -rf "$tmp"; mkdir -p "$tmp"; cd "$tmp"
    jar xf "$BRAINFLOW_JAR"
    for lib in libBoardController.so libBrainBitLib.so libDataHandler.so libGanglionLib.so libMLModule.so libMuseLib.so; do
        [ -f "$PY_BRAINFLOW_LIB/$lib" ] && [ -f "brainflow/$lib" ] && cp "$PY_BRAINFLOW_LIB/$lib" "brainflow/$lib"
    done
    jar cf /tmp/brainflow_patched.jar . && cp /tmp/brainflow_patched.jar "$BRAINFLOW_JAR"
    rm -rf "$tmp" /tmp/brainflow_patched.jar
    rm -f "$HOME/.cache/JNA/temp/"*.so 2>/dev/null
    echo -e "${GREEN}[√] JAR 已修补${NC}"
else
    echo -e "${GREEN}[√] JAR 已是 ARM64${NC}"
fi

# 修补串口检测
gui_jar="$BASE_DIR/OpenBCI_GUI_source/build_output/lib/OpenBCI_GUI.jar"
cls_name="OpenBCI_GUI\$ComPortBox.class"
mkdir -p /tmp/bci_cp_$$ && cd /tmp/bci_cp_$$
jar xf "$gui_jar" "$cls_name" 2>/dev/null
if ! strings "$cls_name" 2>/dev/null | grep -q $'^USB$'; then
    $PYTHON -c "
data=open('$cls_name','rb').read()
old=bytes([1,0,3,86,67,80])
new=bytes([1,0,3,85,83,66])
open('$cls_name','wb').write(data.replace(old,new) if data.count(old)==1 else data)" 2>/dev/null
    jar uf "$gui_jar" "$cls_name"
    echo -e "${GREEN}[√] 串口检测已适配${NC}"
fi
rm -rf /tmp/bci_cp_$$

# 串口
FOUND=""
for dev in "${SERIAL_DEVICES[@]}"; do
    [ -e "$dev" ] && FOUND="$dev" && break
done
if [ -z "$FOUND" ]; then
    echo -e "${YELLOW}[!] 未检测到串口，继续启动...${NC}"
else
    echo -e "${GREEN}[√] 串口: $FOUND${NC}"
fi

# 同步配置
mkdir -p "$GUI_DATA_DIR/Settings"
cp "$SETTINGS_SRC" "$GUI_DATA_DIR/Settings/DaisyUserSettings.json" 2>/dev/null
echo -e "${GREEN}[√] UDP 配置: Focus→12345, EEG→12346${NC}"

# SSH 隧道 (开发板 5566 → 云服务器)
SSH_PID=""
echo -e "${CYAN}[*] 建立 SSH 隧道...${NC}"
ssh -p 43189 -L 5566:localhost:5566 root@connect.cqa1.seetacloud.com \
    -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
    2>/tmp/ssh_tunnel.log &
SSH_PID=$!
sleep 3
if kill -0 $SSH_PID 2>/dev/null; then
    echo -e "${GREEN}[√] SSH 隧道已建立 (PID $SSH_PID)${NC}"
else
    echo -e "${YELLOW}[!] SSH 隧道失败，继续启动仪表盘${NC}"
    cat /tmp/ssh_tunnel.log 2>/dev/null
fi

# 启动 GUI
echo -e "${CYAN}[*] 启动 OpenBCI GUI...${NC}"
cd "$BASE_DIR"
"$GUI_LAUNCHER" &>"$GUI_LOG" &
echo -e "${GREEN}[√] GUI 已后台启动 (日志: $GUI_LOG)${NC}"

# 等 GUI 初始化
echo -e "${CYAN}[*] 等待 GUI 初始化 (6 秒)...${NC}"
sleep 6

# 启动仪表盘
echo -e "${CYAN}[*] 启动 BCI 仪表盘...${NC}"
cd "$BASE_DIR"
export QT_QPA_PLATFORM_PLUGIN_PATH="/home/elf/miniforge3/envs/eeg/plugins/platforms"
$PYTHON -u bci_dashboard.py

# 清理
kill $(ps aux | grep "[O]penBCI_GUI" | awk '{print $2}') 2>/dev/null
[ -n "$SSH_PID" ] && kill $SSH_PID 2>/dev/null
echo -e "${GREEN}全部已关闭${NC}"
