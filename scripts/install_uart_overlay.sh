#!/usr/bin/env bash
# ==============================================================================
# Enable 40-pin GPIO Header UART on Radxa Dragon Q6A for HCLiDAR (Camsense X2M/X2E)
#
# Available official overlays in /boot/dtbo/:
#   uart14 (default) -> Pin 37 (TX), Pin 36 (RX) -> /dev/ttyHS0
#   uart6            -> Pin 16 (TX), Pin 18 (RX) -> /dev/ttyHS0
#   uart7            -> Pin 32 (TX), Pin 29 (RX) -> /dev/ttyHS0
#
# Note: Pins 8/10 (/dev/ttyMSM0) are reserved for the Linux serial console.
# After enabling the overlay, reboot once (`sudo reboot`) so /dev/ttyHS0 appears.
# ==============================================================================
set -euo pipefail

UART_NAME="${1:-uart14}"
case "$UART_NAME" in
    uart6|uart7|uart14) ;;
    *)
        echo "Unsupported UART '$UART_NAME'. Choose one of: uart14 (Pin 37/36), uart6 (Pin 16/18), uart7 (Pin 32/29)"
        exit 1
        ;;
esac

DTBO_DIR="/boot/dtbo"
BASE_NAME="qcs6490-radxa-dragon-q6a-${UART_NAME}"
ACTIVE_FILE="${DTBO_DIR}/${BASE_NAME}.dtbo"
DISABLED_FILE="${DTBO_DIR}/${BASE_NAME}.dtbo.disabled"

echo "=== Enabling Radxa Dragon Q6A Header UART Overlay (${UART_NAME}) ==="

if [ -f "$ACTIVE_FILE" ]; then
    echo "[OK] Overlay already enabled: $ACTIVE_FILE"
elif [ -f "$DISABLED_FILE" ]; then
    sudo mv "$DISABLED_FILE" "$ACTIVE_FILE"
    echo "[OK] Enabled overlay: $ACTIVE_FILE"
else
    echo "[ERROR] Neither $ACTIVE_FILE nor $DISABLED_FILE exists!"
    exit 1
fi

echo "Updating U-Boot extlinux configuration..."
sudo u-boot-update

echo "=== Pinout Reference (${UART_NAME}) ==="
case "$UART_NAME" in
    uart14) echo "  Radxa Q6A Pin 37 (UART14 TX) -> HCLiDAR RX | Pin 36 (UART14 RX) -> HCLiDAR TX" ;;
    uart6)  echo "  Radxa Q6A Pin 16 (UART6 TX)  -> HCLiDAR RX | Pin 18 (UART6 RX)  -> HCLiDAR TX" ;;
    uart7)  echo "  Radxa Q6A Pin 32 (UART7 TX)  -> HCLiDAR RX | Pin 29 (UART7 RX)  -> HCLiDAR TX" ;;
esac
echo "  (Also connect 5V and GND; after reboot, check: ls -l /dev/ttyHS*)"
echo "[ACTION REQUIRED] Run 'sudo reboot' to activate /dev/ttyHS0."
