# Code Map (`radxa_amr_v1`)

Concise index of workspace source files, their purpose, and key classes/functions. Skips `build/`, `install/`, `log/`, and model binaries. Items marked `UNVERIFIED` were not read in full during indexing.

> Note: `test_lmao/` contains scratch/reference scripts (including `test_lmao/wave/`) that are not part of the ROS 2 build.

---

## `src/yolov11_pose_detector/`

| File | Purpose | Key Classes / Functions |
| :--- | :--- | :--- |
| `yolov11_pose_detector/pose_detector_node.py` | Main ROS 2 perception, LiDAR-camera fusion, state machine, Nav2 goal dispatch, flat-frame (`frame_corrupted`) diagnostics, and debug overlay node (default backend: `wavenet` LiteRT `movenet.tflite`, `160px`, `2` threads, `12.0` FPS). | `_get_memory_mb`, `_detect_big_cpu_cores`, `YoloV11PoseDetectorNode` (`_init_yolo_model_pinned`, `_init_yolo_model`, `_publish_general_status`, `scan_callback`, `camera_info_callback`, `general_status_callback`, `image_callback`, `_drain_ros_command_queue`, `send_navigation_goal`, `_send_home_navigation_goal`, `nav_goal_response_callback`, `nav_feedback_callback`, `nav_result_callback`, `_decode_image_msg`, `_get_decoded_frame`, `_extract_frame_timestamp`, `_ai_inference_worker`, `_render_worker`, `_letterbox`, `_run_ncnn_inference`, `_run_onnx_inference`, `_postprocess_yolo_pose`, `_run_pytorch_inference`, `_draw_detection_box`, `_draw_skeleton`, `_is_arm_raised`, `_select_target_person`, `_check_front_lidar_presence`, `_update_standing_trigger`, `_get_intrinsics`, `_get_latest_scan`, `_process_person_tracking`, `_process_person_tracking_from_box`, `_project_and_smooth_target`, `_fuse_lidar_distance`, `_transform_camera_to_map`, `_generate_safety_goal_pose`, `_draw_hud`, `destroy_node`), `main` |
| `yolov11_pose_detector/wavenet_engine.py` | WaveNet (MoveNet MultiPose Lightning LiteRT XNNPACK `.tflite` default + optional ONNX Runtime `.onnx`) detector with lazy runtime import, pre-allocated zero-copy `UINT8` NHWC buffers, IoU multi-person tracker (`classify_stride=2`, ring-buffered history), `0.3` s confirm / `1.0` s hold state machine, and node dict facade. | `_box_iou`, `WaveNetDetector` (`_ensure_allocated`, `_get_buffers`, `predict`), `WaveNetTrack` (`hist_len`, `clear_history`, `append_history`, `history_views`), `WaveNetPersonTracker` (`update`), `WaveNetWaveEngine` (`process_frame`) |
| `yolov11_pose_detector/wavenet_gestures.py` | Pure-NumPy COCO-17 heuristic gesture classifier (`WAVE`, `BECKON`, `SIDE_WAVE`, `RAISE`; `CONF=0.2`, `MAX_MEDIAN_DT=0.13` s) with allocation-free 3-frame median filter `smooth()`. | `swings`, `smooth`, `select`, `scale`, `facing`, `wave`, `raised`, `classify` |
| `yolov11_pose_detector/yolox_wave_engine.py` | YOLOX-Nano NCNN person/hand detector, pure-NumPy 1D-CNN wave classifier, crowd-safe hand-ownership tracker, and shared model asset resolver. | `NCNNYOLODetector` (`_generate_grids`, `_letterbox`, `_box_ok`, `predict`), `Wave1DCNNNumpy` (`predict_proba`), `box_iou`, `smooth_1d`, `kinematic_metrics`, `new_hand_slot`, `CrowdPersonWaveTracker` (`_predict_person_box`, `_smooth_person_box`, `_in_reach_and_scale`, `_match_persons`, `_assign_hands_to_slots`, `_update_slot`, `update`), `resolve_model_file` |
| `yolov11_pose_detector/opencv_cam_node.py` | Standalone OpenCV V4L2 camera publisher emitting `bgr8` frames on `/image_raw`; auto-discovers USB capture cams (skipping `meson-vdec`), configures `MJPG` + `CAP_PROP_BUFFERSIZE=1`, and auto-reopens on flat/corrupted frame streaks. | `_is_usb_capture_cam`, `resolve_camera_device`, `is_flat_frame`, `OpenCVCamNode` (`_open_camera`, `_reopen_camera`, `timer_callback`, `destroy_node`), `main` |
| `setup.py` | `ament_python` packaging; installs `models/*` to `share/yolov11_pose_detector/models` and registers `pose_detector_node` and `opencv_cam_node`. | `setup` |
| `package.xml` | ROS 2 package manifest and dependencies (`rclpy`, `sensor_msgs`, `std_msgs`, `cv_bridge`, `geometry_msgs`, `nav2_msgs`, `action_msgs`, `tf2_ros`, `tf2_geometry_msgs`). | — |
| `test/test_pose_detector_logic.py` | Unit tests for arm-raise geometry, multi-person selection, letterbox/postprocess, drawing clamps, JPEG/RGB decoding, box tracking, `CrowdPersonWaveTracker`, and `opencv_cam_node` device discovery & flat-frame detection. | `MockPoseDetectorNode`, `test_is_arm_raised_*`, `test_select_target_person_multi_person`, `test_process_person_tracking_low_pixel_width`, `test_letterbox_and_inverse_postprocess`, `test_draw_detection_box_clamps_top_edge`, `test_decode_image_msg_jpeg_mislabeled_yuv422_and_rgb8`, `test_yolox_cnn_selection_and_box_tracking`, `test_wave_1dcnn_and_crowd_tracker`, `test_opencv_cam_resolve_device_skips_non_usb_video0`, `test_opencv_cam_is_flat_frame_detects_solid_green` |
| `test/test_wavenet_backend.py` | Unit tests for WaveNet LiteRT & ONNX preprocess/pixel mapping, IoU tracking & pruning, all 4 gestures, confirm/hold timing (with `classify_stride=2` arm-drop check), `CONF=0.2` & slow-FPS rejection, explicit missing-model/runtime errors (`.tflite` & `.onnx`), timestamp extraction, debug box/skeleton/HUD & `frame_corrupted` overlay, and real `movenet.tflite` + `wavenet.onnx` smoke tests. | `_FakeInterpreter`, `_FakeSession`, `test_wavenet_*` |

---

## `src/receptionist_robot_bringup/`

| File | Purpose | Key Classes / Functions |
| :--- | :--- | :--- |
| `launch/bringup.launch.py` | Main launch entrypoint: micro-ROS agent, LiDAR, `robot_state_publisher`, EKF, `arc_dock_detector`, `usb_cam`, `slam_toolbox`, optional keepout/`wifi_receiver`, and delayed (`4.0` s) `yolov11_pose_detector` + composed Nav2. | `_is_usb_capture_cam`, `find_camera_device`, `select_camera_pixel_format`, `generate_launch_description` |
| `launch/hardware.launch.py` | Hardware-only launch (micro-ROS agent, LiDAR, `robot_state_publisher`). | `generate_launch_description` |
| `launch/_device_helpers.py` | Dynamic ESP32/LiDAR USB & UART device discovery and conditional LiDAR node builder. | `_usb_vid`, `_usable`, `find_esp32_device`, `find_lidar_config`, `find_lidar_device`, `make_lidar_nodes` |
| `config/ekf.yaml` | `robot_localization` EKF config (`ekf_filter_node` at 20 Hz fusing `/odom` velocity and relative `/imu` yaw/Z-gyro). | — |
| `config/nav2_params.yaml` | Nav2 costmap, planner, controller, and collision monitor parameters (`UNVERIFIED` internals in this map). | — |
| `config/slam_toolbox_params.yaml` | SLAM Toolbox mapping/localization configuration (`UNVERIFIED` internals in this map). | — |

---

## `src/receptionist_robot_description/`

| File | Purpose | Key Symbols |
| :--- | :--- | :--- |
| `urdf/receptionist_robot.urdf.xacro` | Robot physical geometry, wheels, and sensor frames (`UNVERIFIED` exact offsets in this map). | — |
| `rviz/receptionist_robot.rviz` | Preconfigured RViz profile. | — |

---

## `src/arc_dock_detector/`

| File | Purpose | Key Classes / Functions |
| :--- | :--- | :--- |
| `src/arc_dock_detector_node.cpp` | C++ ROS 2 node detecting a rear curved dock (`target_arc_chord_m` default `0.32` m) from `/scan` and publishing `/detected_dock_pose`. | `ArcDockDetectorNode` (`scanCallback`; remaining helper methods `UNVERIFIED`) |

---

## `src/wifi_receiver/`

| File | Purpose | Key Classes / Functions |
| :--- | :--- | :--- |
| `wifi_receiver/wifi_receiver_node.py` | Optional standalone HTTP server (`:5001`, disabled by default in bringup) accepting `/api/connect-wifi` and calling `nmcli`. | `run_cmd`, `make_receiver_handler`, `ThreadedTCPServer` (remaining node class `UNVERIFIED`) |

---

## Third-Party Driver & Bridge Packages (`src/`)

Internals are vendored/upstream and marked `UNVERIFIED`:
- `src/hclidar_driver_ros2/` — UART HCLiDAR/Camsense ROS 2 driver (`hclidar_driver_ros2_node`), publishes `/scan`.
- `src/sllidar_ros2/` — USB RPLiDAR ROS 2 driver (`sllidar_node`), publishes `/scan`.
- `src/micro-ROS-Agent/` — Serial micro-ROS agent bridging ESP32-S3 MCU to ROS 2 DDS.
- `src/micro_ros_msgs/` — Message definitions (`Entity`, `Graph`, `Node`) for micro-ROS agent.

---

## `scripts/` & Root Startup

| File | Purpose | Key Classes / Functions |
| :--- | :--- | :--- |
| `start_robot_bringup.sh` | Headless boot script: discovers ESP32/LiDAR/camera, optional NTP wait, pulses ESP32 DTR/RTS, launches `bringup.launch.py`, waits for `/odom` and Nav2 lifecycle activation. | `get_udev_vid`, `dev_usable`, `find_esp32_dev`, `find_lidar_dev`, `is_usb_capture_cam`, `find_camera_dev`, `wait_for_esp32`, `wait_for_lidar`, `wait_for_camera`, `wait_for_time_sync` |
| `scripts/robot_agent.py` | Local REST management daemon (`:5001`) managing modes, maps, home/dock poses, anchors, relocalization, and OTA. | `get_stored_anchors`, `save_stored_anchors`, `run_cmd` (HTTP handler and ROS bridge internals `UNVERIFIED`) |
| `scripts/relocalize_manager.py` | Autonomous 360° spin (`0.35` rad/s) and `/set_pose` helper used by `robot_agent.py`. | `RelocalizeManager` (`_setup_ros_publishers`, `get_status`, `start_relocalization`, `stop_relocalization`, `set_initial_pose`; spin worker internals `UNVERIFIED`) |
| `scripts/ota_engine.py` | OTA release download/verify/extract/symlink-switch/healthcheck/rollback engine. | `get_free_disk_mb`, `OTAEngine` (`_load_persisted_state`, `_save_persisted_state`; remaining lifecycle methods `UNVERIFIED`) |
| `scripts/start_robot_agent.sh`, `scripts/install_robot_services.sh`, `scripts/install_uart_overlay.sh`, `scripts/create_robot_udev_rules.sh`, `scripts/publish_test_data.py` | Service launch, systemd install, UART device-tree overlay, udev rules, and test data helper (`UNVERIFIED` internals). | — |
| `scripts/runner.sh`, `scripts/runner.py` | Fixed single-approval runner files per `.agents/skills/radxa-amr-core/SKILL.md` (`UNVERIFIED` contents). | — |
