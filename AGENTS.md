# AGENTS.md — `radxa_amr_v1`

Entry point for AI agents and engineers working on the Receptionist Robot motion core workspace (ROS 2 Jazzy on Banana Pi BPI-CM4-IO, Amlogic A311D 6-core ARM: Cortex-A73 big + Cortex-A53 little).

## Build, Test & Run

- **Build all:** `source /opt/ros/jazzy/setup.bash && colcon build --symlink-install`
- **Build one package:** `source /opt/ros/jazzy/setup.bash && colcon build --symlink-install --packages-select yolov11_pose_detector`
- **Unit tests:** `pytest src/yolov11_pose_detector/test/`
- **Safe isolated node test (no robot motion):**
  ```bash
  ROS_DOMAIN_ID=42 ros2 run yolov11_pose_detector pose_detector_node \
    --ros-args -p nav_action_server:=/dummy_navigate_to_pose
  ```
- **Headless production stack:** `start_robot_bringup.sh` (managed by `robot_bringup.service`), paired with `scripts/robot_agent.py` (`robot_agent.service`).

## Workspace Package Map (`src/` & `scripts/`)

| Path | Purpose |
| :--- | :--- |
| `src/yolov11_pose_detector/` | `pose_detector_node` (person/wave detection, LiDAR-camera fusion, Nav2 goal dispatch) and `opencv_cam_node`. Default `detector_backend` is `wavenet` (`wavenet_engine.py`, `wavenet_gestures.py`, LiteRT XNNPACK `models/movenet.tflite`, `160px`, `2` big-core threads; explicit `.onnx` override and `yolox_cnn` remain selectable). |
| `src/receptionist_robot_bringup/` | Launch files (`bringup.launch.py`, `hardware.launch.py`, `_device_helpers.py`) and configs (`nav2_params.yaml`, `slam_toolbox_params.yaml`, `ekf.yaml`). |
| `src/receptionist_robot_description/` | Robot URDF/Xacro (`urdf/receptionist_robot.urdf.xacro`) and RViz profile. |
| `src/arc_dock_detector/` | C++ node (`arc_dock_detector_node`) detecting a 32 cm curved dock from `/scan`. |
| `src/hclidar_driver_ros2/` | UART LiDAR driver (Camsense/HCLiDAR) publishing `/scan`. |
| `src/sllidar_ros2/` | USB LiDAR driver (RPLiDAR) publishing `/scan`. |
| `src/micro-ROS-Agent/` & `src/micro_ros_msgs/` | Serial bridge to ESP32-S3 MCU (`/odom`, `/imu`, `/cmd_vel`). |
| `src/wifi_receiver/` | Standalone HTTP Wi-Fi receiver node (disabled by default in bringup; `scripts/robot_agent.py` handles port 5001). |
| `scripts/` | `robot_agent.py` REST daemon (`:5001`), `relocalize_manager.py`, `ota_engine.py`, `install_robot_services.sh`, `install_uart_overlay.sh`, `create_robot_udev_rules.sh`, `runner.sh`, `runner.py`. |

Skip `build/`, `install/`, `log/`, and model binaries when reading or documenting the codebase.

## Mandatory Rules

1. **Confirm before editing:** List planned code/config/package changes (with reason and impact) and wait for user approval (`GEMINI.md`).
2. **Root-cause fixes:** Fix underlying issues rather than adding upper-layer workarounds.
3. **Safety:** The robot can move. Use a separate `ROS_DOMAIN_ID` and a dummy `nav_action_server` for tests; ask the user before running any test on the real robot.
4. **Edge device discipline:** Avoid installing extra packages. Check what is already available in the ROS Python environment first; prefer `numpy`, `cv2`, `ai-edge-litert`, `onnxruntime`, and `ncnn` (no `torch` or `ultralytics`).
5. **Documentation sync:** Every new feature or fix must add or update the related documentation in the same task. A task is not done until the docs match the code.
6. **Single-approval runner:** Reuse `scripts/runner.sh` or `scripts/runner.py` when running chained shell/test commands (`.agents/skills/radxa-amr-core/SKILL.md`).
7. **Conventions:** Reference function/class names instead of line numbers; mark anything uncertain as `UNVERIFIED`.

## Documentation Routing

| Task / Question | Read First |
| :--- | :--- |
| Nodes, topics, actions, parameters, threads, state machine | `docs/ARCHITECTURE.md` |
| Source file purposes and key classes/functions | `docs/CODE_MAP.md` |
| Adding a new `detector_backend` to `yolov11_pose_detector` | `docs/ADD_BACKEND.md` |
| Self-relocalization REST API (`robot_agent.py`) | `docs/RELOCALIZE_API_SPEC.md` |
| Operational runbook, systemd services, hardware bringup, runner protocol | `.agents/skills/radxa-amr-core/SKILL.md` |
| System overview and ESP32-S3 firmware summary | `GEMINI.md` |
