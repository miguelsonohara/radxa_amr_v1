#!/usr/bin/env bash
# Fixed Runner Script for Single-Approval Execution
# Edit this file whenever running commands or tests. Do not delete and recreate.
set -eo pipefail

rm -f /tmp/raw_mjpg.bin /tmp/cam_test_mjpg.jpg /tmp/cam_test_yuyv.jpg
curl -sS -m 20 -X POST http://127.0.0.1:5001/api/robot/bringup \
    -H "Content-Type: application/json" -d '{"action": "start"}' || sudo -n systemctl start robot_bringup.service
echo ""
curl -sS -m 10 http://127.0.0.1:5001/api/robot/status || true
echo ""
