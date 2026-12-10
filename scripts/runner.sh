#!/usr/bin/env bash
# Fixed Runner Script for Single-Approval Execution
# Edit this file whenever running commands or tests. Do not delete and recreate.
set -eo pipefail

cd /home/rctrobot/radxa_amr_v1
source /opt/ros/jazzy/setup.bash
source /home/rctrobot/radxa_amr_v1/install/setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
export ROS_DOMAIN_ID=0
unset ROS_LOCALHOST_ONLY ROS_STATIC_PEERS

echo "=== Bringup logs since 17:13:45 (camera + pose_detector) ==="
journalctl -u robot_bringup.service --since "17:13:45" --no-pager | grep -iE "usb_cam|pose_detector|USB Camera|NCNN|ONNX|Error|WARN" | tail -n 40 || true

echo "=== /image_raw ==="
timeout 8 ros2 topic echo /image_raw --field header --once || echo "NO /image_raw"
echo "=== /yolov11_pose/debug_image ==="
timeout 12 ros2 topic echo /yolov11_pose/debug_image --field header --once || echo "NO /yolov11_pose/debug_image"
ros2 topic info -v /yolov11_pose/debug_image || true
