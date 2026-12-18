#!/usr/bin/env bash
# Install & Enable systemd services for Single-Board Radxa Dragon Q6A AMR:
# 1. robot_agent.service   (Port 5001 REST Daemon)
# 2. robot_bringup.service (Core ROS 2 Navigation/LiDAR/Firmware Bringup)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_USER="${SUDO_USER:-$(id -un)}"
TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6)"
TARGET_HOME="${TARGET_HOME:-/home/${TARGET_USER}}"

echo "=== Installing Robot Systemd Services for Radxa Q6A (user: ${TARGET_USER}, ws: ${WS_DIR}) ==="

# 0. Disable legacy dual-board agent on port 5001 if present
if systemctl list-unit-files radxa2-agent.service >/dev/null 2>&1; then
    echo "Disabling legacy radxa2-agent.service (frees port 5001)..."
    sudo systemctl disable --now radxa2-agent.service 2>/dev/null || true
fi

# 0b. Ensure persistent robot_data directory is seeded with workspace maps
ROBOT_DATA_DIR="${TARGET_HOME}/robot_data"
MAPS_DIR="${ROBOT_DATA_DIR}/maps"
mkdir -p "${MAPS_DIR}"
if [ -d "${WS_DIR}/map" ] && [ -z "$(ls -A "${MAPS_DIR}" 2>/dev/null)" ]; then
    cp -a "${WS_DIR}/map/." "${MAPS_DIR}/"
fi
if [ -f "${WS_DIR}/last_saved_map.txt" ] && [ ! -f "${ROBOT_DATA_DIR}/last_saved_map.txt" ]; then
    cp "${WS_DIR}/last_saved_map.txt" "${ROBOT_DATA_DIR}/last_saved_map.txt"
fi

# 1. Copy service units to /etc/systemd/system/
sudo cp "${WS_DIR}/robot_agent.service" /etc/systemd/system/robot_agent.service
sudo cp "${WS_DIR}/robot_bringup.service" /etc/systemd/system/robot_bringup.service

# 2. Allow target user (robot_agent.service) to manage robot_bringup.service without password prompt
SUDOERS_FILE="/etc/sudoers.d/${TARGET_USER}-robot-services"
echo "${TARGET_USER} ALL=(ALL) NOPASSWD: /bin/systemctl start robot_bringup.service, /bin/systemctl stop robot_bringup.service, /bin/systemctl restart robot_bringup.service, /bin/systemctl enable robot_bringup.service, /bin/systemctl disable robot_bringup.service, /usr/bin/systemctl start robot_bringup.service, /usr/bin/systemctl stop robot_bringup.service, /usr/bin/systemctl restart robot_bringup.service, /usr/bin/systemctl enable robot_bringup.service, /usr/bin/systemctl disable robot_bringup.service" | sudo tee "$SUDOERS_FILE" >/dev/null
sudo chmod 0440 "$SUDOERS_FILE"

# 3. Reload systemd daemon
sudo systemctl daemon-reload

# 4. Enable and start/restart both services
sudo systemctl enable robot_agent.service robot_bringup.service
sudo systemctl restart robot_agent.service
sudo systemctl restart robot_bringup.service
echo "[OK] robot_agent.service and robot_bringup.service enabled and started"

# 5. Check status
sudo systemctl status robot_agent.service robot_bringup.service --no-pager || true

echo "=========================================================="
echo "To control robot_bringup.service:"
echo "  sudo systemctl start robot_bringup.service"
echo "  sudo systemctl stop robot_bringup.service"
echo "  sudo systemctl restart robot_bringup.service"
echo "  journalctl -u robot_bringup.service -f"
echo "=========================================================="
