#!/bin/bash
# Headless ROS 2 bringup for plug-and-play boot.
# Starts Nav2, SLAM, LiDAR, ESP32 (micro-ROS), USB cam, YOLO pose.
# Does not start RViz — visualize from a remote PC.
# Do not use `set -u`: /opt/ros/jazzy/setup.bash references unset AMENT_* vars.

export HOME=/home/rctrobot
export USER=rctrobot
cd "$HOME/radxa_amr_v1"

# Match interactive shell ROS networking (Single-board local loopback + SHM)
source /opt/ros/jazzy/setup.bash
source "$HOME/radxa_amr_v1/install/setup.bash"
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
export ROS_DOMAIN_ID=0
unset ROS_LOCALHOST_ONLY
unset ROS_STATIC_PEERS

# Prevent OpenMP/OpenBLAS/OpenCV thread contention on 6-core ARM A311D
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OPENCV_FFMPEG_THREADS=1

# ------------------------------------------------------------------------------
# 1. Dynamic Device Path Discovery
# Auto-detects ESP32, LiDAR, and Camera even when swapping hardware (different serial IDs)
# ------------------------------------------------------------------------------
get_udev_vid() {
    local dev="$1"
    udevadm info -q property -n "$dev" 2>/dev/null | grep -E '^ID_VENDOR_ID=' | cut -d'=' -f2 | tr '[:upper:]' '[:lower:]'
}

# True if candidate exists and is NOT the same physical node as $exclude
# (compares resolved paths, so /dev/serial/by-id/... and /dev/ttyUSB0 are treated as identical)
dev_usable() {
    local cand="$1"
    local exclude="${2:-}"
    [ -e "$cand" ] || return 1
    [ -z "$exclude" ] && return 0
    [ "$(readlink -f "$cand")" != "$(readlink -f "$exclude")" ]
}

# Vendor IDs: ESP32 bridges = 1a86 (QinHeng CH34x) / 303a (Espressif native USB); LiDAR = 10c4 (Silicon Labs CP210x)
ESP32_VIDS="1a86 303a"
LIDAR_VIDS="10c4"

vid_in() {
    local vid="$1"; shift
    for v in "$@"; do [ "$vid" = "$v" ] && return 0; done
    return 1
}

find_esp32_dev() {
    local exclude="${1:-}"
    # 1. Persistent udev symlink
    if dev_usable "/dev/robot_esp32" "$exclude"; then echo "/dev/robot_esp32"; return 0; fi
    # 2. Match by-id prefix (anchored to usb-1a86_ so hex serials containing '1a86' on other devices never match)
    for dev in /dev/serial/by-id/usb-1a86_* /dev/serial/by-id/usb-wch* /dev/serial/by-id/usb-Espressif_* /dev/serial/by-id/*Single_Serial*; do
        if dev_usable "$dev" "$exclude" && ! vid_in "$(get_udev_vid "$dev")" $LIDAR_VIDS; then
            echo "$dev"; return 0
        fi
    done
    # 3. Any ttyACM*/ttyUSB* whose vendor ID is a known ESP32 bridge
    for dev in /dev/ttyACM* /dev/ttyUSB*; do
        if dev_usable "$dev" "$exclude" && vid_in "$(get_udev_vid "$dev")" $ESP32_VIDS; then
            echo "$dev"; return 0
        fi
    done
    # 4. Fallback: any ttyACM*/ttyUSB* that is NOT a LiDAR bridge (never steal the LiDAR port)
    for dev in /dev/ttyACM* /dev/ttyUSB*; do
        if dev_usable "$dev" "$exclude" && ! vid_in "$(get_udev_vid "$dev")" $LIDAR_VIDS; then
            echo "$dev"; return 0
        fi
    done
    return 1
}

find_lidar_dev() {
    local exclude="${1:-}"
    # 1. Onboard hardware UART (e.g. CON2 header UART_B on BPI-CM4IO is /dev/ttyAML7)
    for tty_hw in "/dev/ttyAML7" "/dev/ttyAML1" "/dev/ttyAML6" "/dev/ttyS1" "/dev/ttyS2"; do
        if dev_usable "$tty_hw" "$exclude"; then echo "$tty_hw"; return 0; fi
    done

    # 2. Persistent udev symlinks
    for symlink in "/dev/robot_lidar" "/dev/rplidar"; do
        if dev_usable "$symlink" "$exclude"; then echo "$symlink"; return 0; fi
    done
    # 3. Match by-id wildcards for Silicon Labs CP210x (used by RPLidar & HCLiDAR USB dongles)
    for dev in /dev/serial/by-id/usb-Silicon_Labs_* /dev/serial/by-id/*CP210* /dev/serial/by-id/*RPLIDAR* /dev/serial/by-id/*rplidar*; do
        if dev_usable "$dev" "$exclude" && ! vid_in "$(get_udev_vid "$dev")" $ESP32_VIDS; then
            echo "$dev"; return 0
        fi
    done
    # 4. Any ttyUSB* whose vendor ID is Silicon Labs
    for dev in /dev/ttyUSB*; do
        if dev_usable "$dev" "$exclude" && vid_in "$(get_udev_vid "$dev")" $LIDAR_VIDS; then
            echo "$dev"; return 0
        fi
    done
    # 5. Fallback: any ttyUSB* that is NOT an ESP32 bridge (never steal the ESP32 port)
    for dev in /dev/ttyUSB*; do
        if dev_usable "$dev" "$exclude" && ! vid_in "$(get_udev_vid "$dev")" $ESP32_VIDS; then
            echo "$dev"; return 0
        fi
    done
    return 1
}

wait_for_esp32() {
    local timeout_s="${1:-30}"
    local elapsed=0
    echo "[bringup] Searching dynamically for ESP32 (CH340/1a86, Espressif, ttyACM/ttyUSB)..."
    while [ "$elapsed" -lt "$timeout_s" ]; do
        local dev
        dev=$(find_esp32_dev)
        if [ -n "$dev" ] && [ -e "$dev" ]; then
            echo "[bringup] ESP32 detected: $dev"
            ESP32_DEV="$dev"
            return 0
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    ESP32_DEV="${ESP32_DEV:-/dev/ttyACM0}"
    echo "[bringup] WARNING: ESP32 not detected after ${timeout_s}s — defaulting to: $ESP32_DEV"
    return 1
}

wait_for_lidar() {
    local timeout_s="${1:-30}"
    local elapsed=0
    echo "[bringup] Searching dynamically for LiDAR (CP210x/10c4, RPLidar, Silicon Labs)..."
    while [ "$elapsed" -lt "$timeout_s" ]; do
        local dev
        dev=$(find_lidar_dev "$ESP32_DEV")
        if [ -n "$dev" ] && [ -e "$dev" ]; then
            echo "[bringup] LiDAR detected: $dev"
            LIDAR_DEV="$dev"
            return 0
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    LIDAR_DEV="${LIDAR_DEV:-/dev/ttyUSB0}"
    echo "[bringup] WARNING: LiDAR not detected after ${timeout_s}s — defaulting to: $LIDAR_DEV"
    return 1
}

is_usb_capture_cam() {
    local dev="$1"
    [ -e "$dev" ] || return 1
    local props
    props=$(udevadm info -q property -n "$dev" 2>/dev/null || true)
    echo "$props" | grep -q '^ID_BUS=usb$' && echo "$props" | grep -q '^ID_V4L_CAPABILITIES=.*:capture:'
}

find_camera_dev() {
    local real_dev
    if is_usb_capture_cam "/dev/my_camera"; then
        real_dev=$(readlink -f "/dev/my_camera")
        echo "$real_dev"; return 0
    fi
    for dev in /dev/v4l/by-id/*-index0; do
        if [ -e "$dev" ]; then
            real_dev=$(readlink -f "$dev")
            if is_usb_capture_cam "$real_dev"; then
                echo "$real_dev"; return 0
            fi
        fi
    done
    for dev in /dev/video*; do
        if is_usb_capture_cam "$dev"; then echo "$dev"; return 0; fi
    done
    return 1
}

wait_for_camera() {
    local timeout_s="${1:-3}"
    local elapsed=0
    echo "[bringup] Checking for USB Camera (/dev/v4l/by-id/*, USB capture /dev/video*)..."
    while [ "$elapsed" -lt "$timeout_s" ]; do
        local dev
        dev=$(find_camera_dev || true)
        if [ -n "$dev" ]; then
            CAM_DEV="$dev"
            ENABLE_CAMERA="true"
            echo "[bringup] USB Camera detected: $CAM_DEV (enable_camera:=true)"
            return 0
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    CAM_DEV="/dev/video0"
    ENABLE_CAMERA="false"
    echo "[bringup] No USB camera connected — skipping usb_cam & YOLO (enable_camera:=false)"
    return 0
}

# ------------------------------------------------------------------------------
# 2. Wait for NTP Time Synchronization (Short timeout for offline kiosk resilience)
# ------------------------------------------------------------------------------
wait_for_time_sync() {
    local timeout_s="${1:-5}"
    local elapsed=0
    echo "[bringup] Checking system clock synchronization via NTP (timeout: ${timeout_s}s)..."
    while [ "$elapsed" -lt "$timeout_s" ]; do
        if [ "$(timedatectl show -p NTPSynchronized --value 2>/dev/null)" = "yes" ]; then
            echo "[bringup] System clock synchronized via NTP (current time: $(date))"
            return 0
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    echo "[bringup] NTP sync skipped or offline — proceeding with current clock: $(date)"
    return 0
}

# Run synchronization and device discovery
wait_for_time_sync 5
wait_for_esp32 30
wait_for_lidar 30
wait_for_camera 3

# Reset ESP32 via DTR/RTS toggle to guarantee clean micro-ROS handshake with accurate host time
if [ -e "$ESP32_DEV" ]; then
    echo "[bringup] Pulsing DTR/RTS to restart ESP32 for fresh time sync..."
    python3 -c "import serial, time; s=serial.Serial('$ESP32_DEV', 921600); s.dtr=False; s.rts=True; time.sleep(0.1); s.dtr=True; s.rts=False; time.sleep(0.3); s.close()" 2>/dev/null || true
fi

# ------------------------------------------------------------------------------
# 3. Launch Main Robot Bringup Stack
# ------------------------------------------------------------------------------
ros2 launch receptionist_robot_bringup bringup.launch.py \
    serial_port:="$ESP32_DEV" \
    lidar_port:="$LIDAR_DEV" \
    camera_device:="$CAM_DEV" \
    enable_camera:="$ENABLE_CAMERA" \
    use_sim_time:=false &
LAUNCH_PID=$!

echo "[bringup] waiting for ESP32 /odom before confirming Nav2..."
GOT_ODOM=0
elapsed=0
while [ "$elapsed" -lt 120 ]; do
    if timeout 2 ros2 topic echo /odom --once >/dev/null 2>&1; then
        echo "[bringup] /odom is publishing"
        GOT_ODOM=1
        break
    fi
    sleep 1
    elapsed=$((elapsed + 1))
done

if [ "$GOT_ODOM" -eq 1 ]; then
    echo "[bringup] ensuring Nav2 lifecycle is active"
    elapsed=0
    while [ "$elapsed" -lt 90 ]; do
        if timeout 8 ros2 service call /lifecycle_manager_navigation/is_active std_srvs/srv/Trigger 2>/dev/null | grep -q 'success=True'; then
            echo "[bringup] Nav2 is active"
            break
        fi
        echo "[bringup] Nav2 not active yet — retry STARTUP"
        timeout 25 ros2 service call /lifecycle_manager_navigation/manage_nodes \
            nav2_msgs/srv/ManageLifecycleNodes '{command: 0}' >/dev/null 2>&1 || true
        sleep 5
        elapsed=$((elapsed + 5))
    done
else
    echo "[bringup] WARNING: /odom not detected after 120s (ESP32 disconnected?) — skipping Nav2 STARTUP retry loop to save CPU"
fi

wait "$LAUNCH_PID"
