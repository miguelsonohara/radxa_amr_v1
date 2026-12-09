#!/usr/bin/env python3
# Fixed Runner Script for Single-Approval Execution
import subprocess

def sh(cmd):
    r = subprocess.run(["bash", "-c", cmd], text=True, capture_output=True)
    if r.stdout:
        print(r.stdout.strip())
    if r.stderr:
        print(r.stderr.strip())
    return r.returncode

print("=== 1. Rebuild receptionist_robot_bringup ===")
sh("cd /home/rctrobot/radxa_amr_v1 && source /opt/ros/jazzy/setup.bash && colcon build --symlink-install --packages-select receptionist_robot_bringup")

print("=== 2. Git commit ===")
sh("cd /home/rctrobot/radxa_amr_v1 && git add src/receptionist_robot_bringup/launch/bringup.launch.py scripts/install_robot_services.sh && git commit -m 'fix: gate legacy wifi_receiver_node behind enable_wifi_receiver and enable robot_bringup in installer'")

print("=== 3. Service Status & IP Address ===")
sh("hostname -I")
sh("systemctl is-active robot_agent.service robot_bringup.service")
sh("curl -s http://127.0.0.1:5001/api/robot/status")

