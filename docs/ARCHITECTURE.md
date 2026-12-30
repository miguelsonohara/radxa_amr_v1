# Architecture (`radxa_amr_v1`)

System architecture for the Receptionist Robot ROS 2 Jazzy motion and perception stack running on the Banana Pi BPI-CM4-IO (Amlogic A311D, 6-core ARM: Cortex-A73 big + Cortex-A53 little).

> All statements below are derived from repository source code. Items depending on external repositories (ESP32-S3 firmware, `radxa_llm_web_v1` Web Gateway) are marked `UNVERIFIED`.

---

## 1. System Overview

```
USB Camera ──► usb_cam ──► /image_raw ──► yolov11_pose_detector ──► /yolov11_pose/debug_image
LiDAR      ──► hclidar/sllidar ──► /scan ──┬──► yolov11_pose_detector
                                            ├──► arc_dock_detector ──► /detected_dock_pose
                                            └──► slam_toolbox / nav2_container
ESP32-S3 ◄──► micro_ros_agent ◄──► /odom, /imu, /cmd_vel
                                     │
                              ekf_filter_node ──► /odom/filtered, TF(odom->base_link)
Web Gateway (:5000, UNVERIFIED) ◄──► scripts/robot_agent.py (:5001)
```

- **Perception & Fusion:** `yolov11_pose_detector` (`pose_detector_node`) detects people and waving/raised-arm gestures, fuses camera sight rays with `/scan`, transforms target coordinates to `map`, and dispatches `/navigate_to_pose` goals to Nav2.
- **Bringup:** `receptionist_robot_bringup/launch/bringup.launch.py` launches hardware drivers, localization/SLAM, Nav2 (composed in `nav2_container`), and delays `yolo_pose_node` and Nav2 startup by `4.0` s via `TimerAction` so TF trees stabilize first.
- **Current default detector backend:** `wavenet` (`WaveNetWaveEngine` = `WaveNetDetector` LiteRT XNNPACK `models/movenet.tflite` `160px` / `2` big-core threads + `WaveNetPersonTracker` with `classify_stride=2` and pre-allocated ring buffers + pure-NumPy `wavenet_gestures.classify` with allocation-free `smooth()`). Explicit `.onnx` overrides (`wavenet.onnx`), `yolox_cnn` (`NCNNYOLODetector` + `Wave1DCNNNumpy` + `CrowdPersonWaveTracker`), and legacy YOLO11-Pose backends remain selectable via `-p detector_backend:=...`.

---

## 2. Nodes

| Node Name | Package / Executable | Started By | Purpose |
| :--- | :--- | :--- | :--- |
| `micro_ros_agent` | `micro_ros_agent` / `micro_ros_agent` | `bringup.launch.py` | Serial bridge (`--dev <serial_port> -b <serial_baudrate>`) to ESP32-S3 MCU. |
| `hclidar_driver_ros2_node` | `hclidar_driver_ros2` / `hclidar_driver_ros2_node` | `make_lidar_nodes` (`lidar_driver == 'hclidar'`) | UART LiDAR driver publishing `/scan` in frame `laser`. |
| `sllidar_node` | `sllidar_ros2` / `sllidar_node` | `make_lidar_nodes` (`lidar_driver == 'sllidar'`) | USB RPLiDAR driver publishing `/scan` in frame `laser`. |
| `robot_state_publisher` | `robot_state_publisher` / `robot_state_publisher` | `bringup.launch.py` | Publishes static TFs from `urdf/receptionist_robot.urdf.xacro`. |
| `ekf_filter_node` | `robot_localization` / `ekf_node` | `bringup.launch.py` | 20 Hz EKF fusing `/odom` and `/imu` into `/odom/filtered` and `odom -> base_link` TF. |
| `arc_dock_detector` | `arc_dock_detector` / `arc_dock_detector_node` | `bringup.launch.py` | C++ rear curved-dock detector (default chord `0.32` m) consuming `/scan`. |
| `usb_cam` | `usb_cam` / `usb_cam_node_exe` | `bringup.launch.py` (`enable_camera`) | Captures 640×480 @ 15 FPS (`mjpeg2rgb` or `yuyv2rgb`, `mmap`) publishing `rgb8` to `/image_raw` (avoids `raw_mjpeg` YUV422 mislabeling). Respawns after `2.0` s. |
| `yolov11_pose_detector` | `yolov11_pose_detector` / `pose_detector_node` | `bringup.launch.py` (`enable_camera`, delayed `4.0` s) | 3-stage person/gesture detection, LiDAR fusion, state machine, Nav2 goal dispatch, debug overlay. |
| `nav2_container` | `rclcpp_components` / `component_container_isolated` | `bringup.launch.py` (delayed `4.0` s) | Isolated component container hosting composed Nav2 navigation nodes (`navigation_launch.py`). |
| `slam_toolbox` | `slam_toolbox` (`online_async_launch.py`) | `bringup.launch.py` | Online async SLAM publishing `/map` and `map -> odom` TF (`slam_toolbox_params.yaml`). |
| `filter_mask_server`, `costmap_filter_info_server`, `lifecycle_manager_costmap_filters` | `nav2_map_server` / `nav2_lifecycle_manager` | `bringup.launch.py` (`enable_keepout`, default `false`) | Optional Nav2 keepout mask servers (`map/keepout_mask.yaml`). |
| `wifi_receiver_node` | `wifi_receiver` / `wifi_receiver_node` | `bringup.launch.py` (`enable_wifi_receiver`, default `false`) | Optional standalone HTTP receiver; disabled because `scripts/robot_agent.py` serves port `5001`. |
| `usb_cam` (standalone alt) | `yolov11_pose_detector` / `opencv_cam_node` | Manual | OpenCV V4L2 publisher emitting `bgr8` on `/image_raw`; auto-discovers USB capture device via `resolve_camera_device` (skipping `meson-vdec`), enforces `MJPG` + `CAP_PROP_BUFFERSIZE=1`, and runs a flat-frame watchdog (`is_flat_frame` + `_reopen_camera`). |
| `robot_agent.py` | `scripts/robot_agent.py` | `robot_agent.service` | HTTP REST daemon on port `5001` (mode switching, maps, home/dock pose, anchors, relocalization, OTA). `UNVERIFIED` full endpoint list in this doc (see `docs/RELOCALIZE_API_SPEC.md` for relocalization API). |

---

## 3. Topics & Actions

### 3.1 `YoloV11PoseDetectorNode` Interfaces

| Interface | Type | Direction | QoS / Notes |
| :--- | :--- | :--- | :--- |
| `/image_raw` (`input_topic`) | `sensor_msgs/msg/Image` | Sub | `KEEP_LAST(1)`, `BEST_EFFORT` |
| `/yolov11_pose/debug_image` (`output_topic`) | `sensor_msgs/msg/Image` | Pub | `KEEP_LAST(1)`, `RELIABLE` (`bgr8`); rendered only when subscriber count > 0 |
| `/scan` (`scan_topic`) | `sensor_msgs/msg/LaserScan` | Sub | `qos_profile_sensor_data` |
| `/camera_info` (`camera_info_topic`) | `sensor_msgs/msg/CameraInfo` | Sub | `qos_profile_sensor_data` (updates `f_x`, `f_y`, `c_x`, `c_y` and undistort maps) |
| `/general_status` (`status_topic`) | `std_msgs/msg/String` | Pub & Sub | `KEEP_LAST(10)`, `TRANSIENT_LOCAL`, `RELIABLE` |
| `/navigate_to_pose` (`nav_action_server`) | `nav2_msgs/action/NavigateToPose` | Action Client | `self.nav_client` dispatches person and home goals |

### 3.2 Other Core Workspace Topics

| Topic | Type | Producer | Consumer | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `/odom` | `nav_msgs/msg/Odometry` | ESP32-S3 via `micro_ros_agent` (`UNVERIFIED` firmware) | `ekf_filter_node` | Fuses `vx` and `vyaw` (`ekf.yaml`). |
| `/imu` | `sensor_msgs/msg/Imu` | ESP32-S3 via `micro_ros_agent` (`UNVERIFIED` firmware) | `ekf_filter_node` | Fuses relative yaw and Z angular velocity (`ekf.yaml`). |
| `/odom/filtered` | `nav_msgs/msg/Odometry` | `ekf_filter_node` | Nav2 / SLAM (`UNVERIFIED` exact remaps) | Remapped from `/odometry/filtered`. |
| `/detected_dock_pose` (`output_topic`) | `geometry_msgs/msg/PoseStamped` | `arc_dock_detector` | Docking stack (`UNVERIFIED` consumer) | Output frame defaults to `odom`. |
| `/cmd_vel` | `geometry_msgs/msg/TwistStamped` (`UNVERIFIED` message type across Nav2/teleop) | Nav2 / Collision Monitor / teleop | ESP32-S3 via `micro_ros_agent` | See `GEMINI.md` for overview. |
| `/tf`, `/tf_static` | `tf2_msgs/msg/TFMessage` | `robot_state_publisher`, `ekf_filter_node`, `slam_toolbox` | Nav2, `pose_detector_node`, `arc_dock_detector` | `nav2_container` remaps `/tf -> tf` and `/tf_static -> tf_static`. |

---

## 4. Parameters

### 4.1 `YoloV11PoseDetectorNode` (`pose_detector_node`)

#### Topics & Frames
| Parameter | Default | Role |
| :--- | :--- | :--- |
| `input_topic` | `'/image_raw'` | Camera image subscription topic. |
| `output_topic` | `'/yolov11_pose/debug_image'` | Annotated debug image publication topic. |
| `scan_topic` | `'/scan'` | LiDAR scan subscription topic. |
| `camera_info_topic` | `'/camera_info'` | Camera calibration subscription topic. |
| `nav_action_server` | `'/navigate_to_pose'` | Nav2 `NavigateToPose` action server name. |
| `status_topic` | `'/general_status'` | Inter-robot state machine pub/sub topic. |
| `camera_frame_id` | `'camera_color_optical_frame'` | Optical frame for sight-ray and 3D target projection. |
| `laser_frame_id` | `'laser'` | Target TF frame for LiDAR azimuth lookup. |
| `base_frame_id` | `'base_link'` | Robot base frame for fallback transforms and home distance checks. |
| `map_frame_id` | `'map'` | Map frame for Nav2 target and home goals. |

#### Backend, Models & Threading
| Parameter | Default | Role |
| :--- | :--- | :--- |
| `workspace_dir` | `'/home/rctrobot/radxa_amr_v1'` | Workspace root passed to `resolve_model_file` and legacy model paths. |
| `detector_backend` | `'wavenet'` | Backend selector (`'wavenet'` uses WaveNet/MoveNet MultiPose LiteRT `.tflite` by default, or `.onnx` via `wavenet_model_path`; `'yolox_cnn'` uses NCNN YOLOX+Wave1DCNN; other values fall through to legacy NCNN/ONNX/PyTorch). Missing `wavenet` runtime or model raises `RuntimeError` with no silent fallback. |
| `wavenet_model_path` | `''` | Optional explicit path override for WaveNet model; resolves `movenet.tflite` (default LiteRT) via `resolve_model_file` when empty, or runs ONNX Runtime when pointed to a `.onnx` file (e.g. `wavenet.onnx`). |
| `wavenet_input_size` | `160` | Long-side resize target (px) for `WaveNetDetector` (both sides padded to multiple of 32; `640×480` -> `128×160`). |
| `wavenet_threads` | `2` | LiteRT `num_threads` (or ONNX Runtime `intra_op_num_threads`) for `WaveNetDetector` (inherits big-core pinning). |
| `yolox_param_path` | `''` | Optional explicit path override for `model.ncnn.param`. |
| `yolox_bin_path` | `''` | Optional explicit path override for `model.ncnn.bin`. |
| `wave_npz_path` | `''` | Optional explicit path override for `wave_1dcnn.npz`. |
| `yolox_input_w` | `320` | YOLOX-Nano input width. |
| `yolox_input_h` | `192` | YOLOX-Nano input height. |
| `person_conf` | `0.45` | YOLOX person confidence threshold. |
| `hand_conf` | `0.22` | YOLOX hand confidence threshold. |
| `wave_high` | `0.50` | `CrowdPersonWaveTracker` Stage-1 high probability threshold. |
| `wave_low` | `0.18` | `CrowdPersonWaveTracker` Stage-2 low probability threshold. |
| `wave_hold` | `0.12` | `CrowdPersonWaveTracker` hysteresis hold threshold. |
| `wave_confirm_frames` | `2` | `CrowdPersonWaveTracker` consecutive hit frames to confirm wave. |
| `max_person_missed` | `8` | Missed frames before pruning a person track in `CrowdPersonWaveTracker`. |
| `model_name` | `'yolo11n-pose.onnx'` | Legacy YOLO11-Pose model filename stem. |
| `conf_threshold` | `0.4` | Legacy YOLO11-Pose detection confidence threshold. |
| `nms_threshold` | `0.45` | NMS IoU threshold (shared by YOLOX and legacy YOLO11-Pose). |
| `kp_conf_threshold` | `0.4` | Keypoint confidence threshold for skeleton drawing, arm-raise check, and shoulder tracking. |
| `onnx_input_size` | `320` | Legacy NCNN/ONNX square letterbox size. |
| `onnx_threads` | `2` | Inference thread count passed to NCNN/ONNX backends. |
| `target_fps` | `12.0` | Rate limit (Hz) for `_ai_inference_worker`. |
| `pin_ai_to_big_cores` | `True` | Pins model initialization and `_ai_inference_worker` to highest-freq CPU cores (`_detect_big_cpu_cores`). |
| `target_ui_fps` | `12.0` | Rate limit (Hz) for `_render_worker`. |

#### Camera Intrinsics & Extrinsics
| Parameter | Default | Role |
| :--- | :--- | :--- |
| `focal_length_x` | `550.0` | Default horizontal focal length (px), overridden by `/camera_info`. |
| `focal_length_y` | `550.0` | Default vertical focal length (px), overridden by `/camera_info`. |
| `center_x` | `320.0` | Default principal point X (px), overridden by `/camera_info`. |
| `center_y` | `240.0` | Default principal point Y (px), overridden by `/camera_info`. |
| `camera_mount_x` | `-0.06` | Fallback camera-to-base X offset (m). |
| `camera_mount_y` | `0.0` | Fallback camera-to-base Y offset (m). |
| `camera_mount_z` | `1.16` | Fallback camera-to-base Z height (m). |
| `camera_laser_yaw_offset` | `0.0` | Fallback yaw offset (rad) when TF `camera -> laser` is unavailable. |

#### LiDAR Fusion, Tracking & Safety
| Parameter | Default | Role |
| :--- | :--- | :--- |
| `person_avg_width` | `0.48` | Assumed person bbox width (m) for monocular estimate in `_process_person_tracking_from_box`. |
| `person_avg_shoulder_width` | `0.38` | Assumed shoulder width (m) for monocular estimate in `_process_person_tracking`. |
| `safety_distance` | `0.7` | Stand-off distance (m) before target in `_generate_safety_goal_pose`. |
| `lidar_gate_range_margin` | `0.5` | Declared range margin parameter (note: `_fuse_lidar_distance` currently uses literal `+ 0.5` in `z_max_window`). |
| `lidar_gate_angle_deg` | `5.0` | Half-angle window (deg) around camera sight azimuth for LiDAR hits. |
| `goal_cooldown_sec` | `6.0` | Minimum interval (s) between dispatched person goals. |
| `smooth_buffer_size` | `5` | `maxlen` of `target_pose_history` moving average buffer. |

#### Gesture, Standing Trigger & Home Pose
| Parameter | Default | Role |
| :--- | :--- | :--- |
| `arm_raise_head_margin` | `0.15` | Wrist-above-head margin (shoulder-width fraction) in `_is_arm_raised`. |
| `arm_raise_elbow_margin` | `0.20` | Wrist-above-elbow margin (shoulder-width fraction) in `_is_arm_raised`. |
| `gesture_buffer_size` | `6` | `maxlen` of `gesture_buffer` (used by non-`yolox_cnn` backends). |
| `gesture_trigger_threshold` | `4` | Minimum true votes in `gesture_buffer` to activate gesture (legacy backends). |
| `enable_standing_trigger` | `True` | Enables close-range standing detection in `_update_standing_trigger`. |
| `standing_duration_sec` | `2.0` | Continuous dwell time (s) required to emit `SERVE`. |
| `standing_front_fov_deg` | `45.0` | Full front LiDAR cone width (deg) checked by `_check_front_lidar_presence`. |
| `standing_max_lidar_dist_m` | `0.55` | Maximum LiDAR distance (m) counted as close-range presence. |
| `standing_min_lidar_points` | `4` | Minimum valid LiDAR returns inside the front cone. |
| `standing_center_margin_px` | `220.0` | Max horizontal offset (px) from `c_x` for a centered person bbox. |
| `standing_grace_sec` | `0.6` | Grace period (s) before resetting dwell timer after brief loss. |
| `standing_cooldown_sec` | `10.0` | Cooldown (s) after standing trigger or returning to `IDLE`. |
| `home_x` | `0.0` | Home target X coordinate (m) in `map_frame_id`. |
| `home_y` | `0.0` | Home target Y coordinate (m) in `map_frame_id`. |
| `home_yaw` | `0.0` | Home target yaw (rad) in `map_frame_id`. |

### 4.2 `OpenCVCamNode` (`opencv_cam_node`)
Parameters: `video_device` (`'/dev/video0'`, auto-resolved to real USB capture camera via `resolve_camera_device` when non-USB), `image_width` (`640`), `image_height` (`480`), `framerate` (`15.0`), `camera_frame_id` (`'camera_color_optical_frame'`), `pixel_format` (`'MJPG'`), `warmup_frames` (`8`), `flat_std_threshold` (`1.0`), `flat_frame_max_streak` (`15`).

### 4.3 `bringup.launch.py` Arguments
`use_sim_time` (`false`), `serial_port` (auto via `find_esp32_device`), `serial_baudrate` (`921600`), `lidar_port`, `lidar_baudrate`, `lidar_driver` (auto via `find_lidar_config`), `scan_mode` (`Standard`), `lidar_model` (`X2E`), `lidar_range_min` (`0.20`), `camera_device`, `camera_pixel_format` (`mjpeg2rgb`/`yuyv2rgb`), `enable_camera` (auto based on USB capture camera presence), `enable_keepout` (`false`), `enable_wifi_receiver` (`false`).

---

## 5. Threading & Execution Pipeline (`YoloV11PoseDetectorNode`)

The node uses a 3-stage decoupled pipeline so inference and debug rendering never block ROS callbacks:

1. **ROS Executor Thread:**
   - `image_callback`: stores `_latest_msg`, increments `_latest_msg_seq`, notifies `_frame_cond`.
   - `scan_callback`: updates `latest_scan` under `_state_lock`.
   - `camera_info_callback`: updates intrinsics and initializes OpenCV undistort maps (`_undistort_map1`, `_undistort_map2`) under `_undistort_lock`.
   - `general_status_callback`: handles incoming `COMEBACK` / `IDLE` commands.
   - `_drain_ros_command_queue`: `0.02` s ROS timer draining `_ros_cmd_queue` (`SEND_PERSON_GOAL`, `SET_SERVE`) safely on the executor thread.
2. **AI Worker Thread (`_ai_inference_worker`):**
   - Pins itself to `_big_cpu_cores` (detected by `_detect_big_cpu_cores`; model initialization also runs pinned via `_init_yolo_model_pinned` so worker pools inherit affinity).
   - Waits on `_frame_cond` for a new `_latest_msg_seq` and throttles to `target_fps`.
   - Calls `_get_decoded_frame` (decodes raw/MJPEG and applies cached undistortion; shares decoded frame via `_decoded_cache_seq`).
   - Runs selected backend (`wavenet` using `_extract_frame_timestamp(header)` from camera `header.stamp`, `yolox_cnn`, NCNN, ONNX, or PyTorch).
   - Runs `_select_target_person`, temporal gesture filtering (`wavenet` and `yolox_cnn` skip `gesture_buffer` because both perform internal temporal confirmation/hold; legacy backends require `gesture_trigger_threshold` of `gesture_buffer_size`), tracking/fusion, and `_update_standing_trigger`.
   - Enqueues `SEND_PERSON_GOAL` or `SET_SERVE` onto `_ros_cmd_queue` and writes snapshot dict `_latest_ai_state` under `_state_lock`.
3. **Render Worker Thread (`_render_worker`):**
   - Sleeps unless `self.publisher.get_subscription_count() > 0`.
   - Throttled by `target_ui_fps`; fetches decoded frame via `_get_decoded_frame` and copies `_latest_ai_state` under `_state_lock`.
   - Draws hands (if provided), bounding boxes (`_draw_detection_box`), skeleton (`_draw_skeleton` when `kpts` & `kpts_conf` are present; uses threshold `0.2` for `wavenet`, `kp_conf_threshold` otherwise), and telemetry panel (`_draw_hud`: `WAVENET SENSOR FUSION` / `WaveNet <runtime> (<size>px-<threads>T)`, e.g. `WaveNet LiteRT (160px-2T)`, plus crimson `CAM ERROR: FLAT/GREEN FEED` warning when `ai_state['frame_corrupted']` is `True`), then publishes `/yolov11_pose/debug_image`.

**WaveNet Performance & Camera Rate Note:**
- **LiteRT XNNPACK Architecture (Default):** `WaveNetDetector` runs FP16 MultiPose Lightning (`models/movenet.tflite`, `9.58` MB, native `UINT8` `NHWC` input) via `ai-edge-litert` XNNPACK at `128×160` (`wavenet_input_size=160`) with `2` Cortex-A73 big-core threads (`wavenet_threads=2`), zero-copy `UINT8` input buffers (`_ensure_allocated`), `WaveNetPersonTracker` (`classify_stride=2` + pre-allocated NumPy sliding buffers in `WaveNetTrack`), and allocation-free 3-frame median filtering in `wavenet_gestures.smooth()`.
- **Measured BPI-CM4-IO Benchmarks (Amlogic A311D, Cortex-A73 big cores `[2, 3, 4, 5]`):**
  - **Idle end-to-end `WaveNetWaveEngine` (`movenet.tflite`, `loadavg ~1.9`):** `160px-2T` (`128×160`): **`p50 = 53.8 ms`, `p95 = 68.4 ms` (`17.8 FPS`, `184.7 MB` RAM)**; `192px-2T` (`160×192`): `p50 = 76.7 ms`, `p95 = 100.8 ms` (`12.4 FPS`, `186.9 MB`); `128px-2T` (`96×128`): `p50 = 31.5 ms`, `p95 = 39.3 ms` (`30.6 FPS`, `184.8 MB`).
  - **Under heavy concurrent stack load (`loadavg ~5.3`):** LiteRT `128×160` `2T` raw invoke: `p50 = 81.8 ms`, `p95 = 101.8 ms` (`12.4 FPS`, `186.6 MB`); end-to-end `160px-2T`: `p50 = 88.3 ms`, `p95 = 108.9 ms` (`11.5 FPS`, `235.4 MB`). By contrast, the previous `wavenet.onnx` (`19.05 MB` FP32) default (`192px-4T`) hit `p50 = 296.6 ms`, `p95 = 424.6 ms` (`3.4 FPS`) due to 4-thread spinlock contention on the big cores, locking out gestures (`dt > MAX_MEDIAN_DT = 0.13 s`); even `wavenet.onnx` tuned to `160px-2T` (`allow_spinning=0`) used `p50 = 96.0 ms`, `p95 = 152.0 ms`, `302.0 MB` RAM (`+66.6 MB` higher RSS).
- **Camera Pipeline & Flat-Frame Diagnostics:** `wavenet_gestures.MAX_MEDIAN_DT = 0.13` s (~`7.7+` FPS) is preserved unchanged. `bringup.launch.py` (`select_camera_pixel_format`) selects `mjpeg2rgb` (or `yuyv2rgb` fallback) @ `15.0` FPS to keep compressed MJPG over USB 2.0 while publishing valid `rgb8` over local ROS 2 Shared Memory, avoiding `ros-jazzy-usb-cam`'s `raw_mjpeg` YUV422 mislabeling (`BGR=[0, 135, 0]` solid-green frames). `_ai_inference_worker` and `opencv_cam_node.is_flat_frame` compute per-channel sparse spatial standard deviation (`sample.std(axis=(0, 1)).max() < 1.0`) to flag `frame_corrupted` on the HUD and throttle error logs if a flat/green/black feed occurs (global `std()` across RGB channels would miss solid green `[0, 135, 0]`). Dark/low-light webcam auto-exposure can still drop USB camera delivery below `8` FPS, and passive cooling above `85 °C` triggers kernel thermal throttling (cutting big cores from `2.4 GHz` to `1.2 GHz`).

**Synchronization primitives:** `_stop_event` (shutdown), `_state_lock` (scans, status, `_latest_ai_state`, decode cache), `_undistort_lock` (intrinsics and undistort maps), `_frame_cond` (new frame wake-up), `_ros_cmd_queue` (thread-safe AI→executor commands). `destroy_node` sets `_stop_event`, notifies `_frame_cond`, and joins both worker threads (`timeout=2.0`).

---

## 6. State Machine (`/general_status` & `navigation_status`)

- **`general_status` values:** `IDLE`, `SERVE`, `RETURNING_HOME`. Node initializes to `IDLE` and publishes on `/general_status` (`TRANSIENT_LOCAL`).
- **`navigation_status` values:** `IDLE`, `PLANNING`, `EXECUTING`, `ARRIVED`, `FAILED`.
- **`target_type` values:** `NONE`, `PERSON`, `HOME`.

| Trigger / Event | Condition | Transition |
| :--- | :--- | :--- |
| Startup | Node init | `_publish_general_status("IDLE")`, `navigation_status = "IDLE"`. |
| Wave trigger (`SEND_PERSON_GOAL`) | `general_status` in `["IDLE", "SERVE"]`, `navigation_status` in `["IDLE", "ARRIVED"]`, cooldown elapsed | `target_type = "PERSON"`, `send_navigation_goal` -> `navigation_status = "PLANNING"`. |
| Wave trigger (`SET_SERVE`) | Same as above and target pose is `"ALREADY_THERE"` | `navigation_status = "ARRIVED"`, `target_type = "NONE"`, `_publish_general_status("SERVE")`. |
| Close-range standing trigger | `_update_standing_trigger` returns `True` (only in `IDLE`/`IDLE`, not waving, cooldown elapsed) | Enqueues `SET_SERVE` -> `_publish_general_status("SERVE")`. |
| Incoming `COMEBACK` | `general_status != "RETURNING_HOME"` | `_send_home_navigation_goal()`: if already within `0.15` m & `0.25` rad of home -> `IDLE`; else `target_type = "HOME"`, `_publish_general_status("RETURNING_HOME")`, sends home goal. |
| Incoming `IDLE` | `general_status != "IDLE"` | `_publish_general_status("IDLE")`. |
| `nav_goal_response_callback` | Rejected (`not goal_handle.accepted`) | `navigation_status = "FAILED"`; if `target_type == "PERSON"` calls `_send_home_navigation_goal()`; if `"HOME"` transitions to `IDLE`. |
| `nav_goal_response_callback` | Accepted | `navigation_status = "EXECUTING"`. |
| `nav_result_callback` | `status == 4` (`STATUS_SUCCEEDED`) | `navigation_status = "ARRIVED"`; `PERSON` -> `SERVE` (`target_type = "NONE"`); `HOME` -> `IDLE`. |
| `nav_result_callback` | Any non-4 status | `navigation_status = "FAILED"`; `PERSON`/`HOME` -> `IDLE`. |
| Auto-reset in `_ai_inference_worker` | `navigation_status == "FAILED"` for > `5.0` s | Resets `navigation_status = "IDLE"`. |
| Server not ready in `send_navigation_goal` | `not nav_client.server_is_ready()` | `navigation_status = "FAILED"`; if `target_type == "HOME"` -> `IDLE`. |

---

## 7. LiDAR-Camera Sensor Fusion & Safety Goal Generation

1. **Target Selection (`_select_target_person`):** Scans detections; checks `det['waving']` if present, otherwise calls `_is_arm_raised(kpts, kpts_conf)`. Among waving candidates picks the bbox center closest to `c_x`; otherwise returns index `0` with `raw_waving=False`.
2. **Distance Estimation:**
   - Keypoint path (`_process_person_tracking`): requires shoulders `(5, 6)` above `kp_conf_threshold` and pixel distance > `5.0`; `Z_est = clip((person_avg_shoulder_width * f_x) / d_pixel, 0.8, 8.0)`. Uses shoulder-hip midpoint if hips `(11, 12)` are confident, else shoulder midpoint. For `wavenet`, falls back to `_process_person_tracking_from_box` when `_process_person_tracking` returns `None`.
   - BBox path (`_process_person_tracking_from_box`): requires width > `5.0` px and height > `10.0` px; `Z_est = clip((person_avg_width * f_x) / box_w, 0.8, 8.0)`. Body center is `(u_mid, y1 + 0.35 * box_h)`.
3. **LiDAR Range Fusion (`_fuse_lidar_distance`):** Projects sight ray `(u, v)` from `camera_frame_id` to `laser_frame_id` via TF2 (fallback: `-atan2(u - c_x, f_x) + camera_laser_yaw_offset`). Takes median of `/scan` ranges within `±lidar_gate_angle_deg` and depth window `[max(0.4, 0.6 * Z_est), min(12.0, 1.5 * Z_est + 0.5)]` (`tracker_mode = "LiDAR Fused"`), or falls back to `Z_est` (`"Mono Est"`).
4. **Map Projection & Smoothing (`_project_and_smooth_target`, `_transform_camera_to_map`):** Back-projects `(body_center_u, body_center_v, d_lidar)` to optical 3D point, transforms to `map_frame_id` (direct `camera -> map` TF, fallback `camera -> base_link` mount offset + `base_link -> map` TF), appends to `target_pose_history`, and averages.
5. **Safety Goal (`_generate_safety_goal_pose`):** Looks up `map -> base_link`; returns `"ALREADY_THERE"` if `dist_to_target <= safety_distance + 0.10` or resulting travel distance `< 0.20` m. Otherwise places goal `safety_distance` short of the person oriented toward `(target_x_map, target_y_map)`.
