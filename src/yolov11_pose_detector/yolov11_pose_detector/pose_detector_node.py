#!/usr/bin/env python3
"""
YOLOv11 Pose Detector & Sensor Fusion Node
-----------------------------------------
Refactored for ROS 2 Jazzy:
- Clean modular structure with dedicated helper methods
- All magic numbers and paths exposed as configurable ROS 2 parameters
- Inter-robot state machine via /general_status (IDLE, SERVE, COMEBACK -> RETURNING_HOME -> IDLE)
"""

import os

# Prevent OpenBLAS/OpenCV thread contention on ARM SBC; allow 3 OpenMP threads for isolated NCNN
os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import time
from collections import deque
import cv2
cv2.setNumThreads(1)
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.action import ActionClient

from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan, CameraInfo
from geometry_msgs.msg import PointStamped, PoseStamped
from std_msgs.msg import String
from nav2_msgs.action import NavigateToPose

import tf2_ros
import tf2_geometry_msgs
from cv_bridge import CvBridge

# ultralytics (PyTorch) is only needed for the .pt fallback / ONNX export path.
# Keep it optional so the ONNX Runtime CPU path works without installing torch on ARM.
try:
    from ultralytics import YOLO
    HAS_ULTRALYTICS = True
except ImportError:
    YOLO = None
    HAS_ULTRALYTICS = False

try:
    import ncnn
    HAS_NCNN = True
except ImportError:
    ncnn = None
    HAS_NCNN = False

try:
    import onnxruntime as ort
    HAS_ONNXRUNTIME = True
except ImportError:
    HAS_ONNXRUNTIME = False


# ==============================================================================
# Global Visual Constants
# ==============================================================================
COLOR_NEON_BLUE = (255, 191, 0)
COLOR_NEON_PINK = (203, 192, 255)
COLOR_EMERALD   = (87, 207, 80)
COLOR_AMBER     = (0, 165, 255)
COLOR_DARK_GRAY = (40, 40, 40)
COLOR_WHITE     = (255, 255, 255)
COLOR_CRIMSON   = (45, 0, 220)

SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),      # Facial landmarks
    (5, 6),                              # Shoulders
    (5, 7), (7, 9),                      # Left arm
    (6, 8), (8, 10),                     # Right arm
    (5, 11), (6, 12), (11, 12),          # Torso / Hips
    (11, 13), (13, 15),                  # Left leg
    (12, 14), (14, 16)                   # Right leg
]


class YoloV11PoseDetectorNode(Node):
    def __init__(self):
        super().__init__('yolov11_pose_detector')
        
        # ----------------------------------------------------------------------
        # 1. Parameter Declarations
        # ----------------------------------------------------------------------
        self.declare_parameter('input_topic', '/image_raw')
        self.declare_parameter('output_topic', '/yolov11_pose/debug_image')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('camera_info_topic', '/camera_info')
        self.declare_parameter('nav_action_server', '/navigate_to_pose')
        self.declare_parameter('status_topic', '/general_status')
        
        self.declare_parameter('workspace_dir', '/home/rctrobot/radxa_amr_v1')
        self.declare_parameter('model_name', 'yolo11n-pose.onnx')
        self.declare_parameter('conf_threshold', 0.4)
        self.declare_parameter('nms_threshold', 0.45)
        self.declare_parameter('kp_conf_threshold', 0.4)
        self.declare_parameter('onnx_input_size', 320)
        self.declare_parameter('onnx_threads', 3)
        self.declare_parameter('target_fps', 5.0)
        self.declare_parameter('cpu_affinity_cores', [3, 4, 5])
        self.declare_parameter('nice_increment', 10)
        
        self.declare_parameter('focal_length_x', 550.0)
        self.declare_parameter('focal_length_y', 550.0)
        self.declare_parameter('center_x', 320.0)
        self.declare_parameter('center_y', 240.0)
        
        self.declare_parameter('camera_frame_id', 'camera_color_optical_frame')
        self.declare_parameter('laser_frame_id', 'laser')
        self.declare_parameter('base_frame_id', 'base_link')
        self.declare_parameter('map_frame_id', 'map')
        
        self.declare_parameter('safety_distance', 0.7)
        self.declare_parameter('camera_mount_x', -0.06)
        self.declare_parameter('camera_mount_y', 0.0)
        self.declare_parameter('camera_mount_z', 1.16)
        self.declare_parameter('camera_laser_yaw_offset', 0.0)
        
        self.declare_parameter('person_avg_shoulder_width', 0.38)

        self.declare_parameter('lidar_gate_range_margin', 0.5)
        self.declare_parameter('lidar_gate_angle_deg', 5.0)
        self.declare_parameter('goal_cooldown_sec', 6.0)
        
        self.declare_parameter('arm_raise_head_margin', 0.15)
        self.declare_parameter('arm_raise_elbow_margin', 0.20)

        self.declare_parameter('home_x', 0.0)
        self.declare_parameter('home_y', 0.0)
        self.declare_parameter('home_yaw', 0.0)

        # ----------------------------------------------------------------------
        # 2. Retrieve Parameter Values
        # ----------------------------------------------------------------------
        input_topic = self.get_parameter('input_topic').value
        output_topic = self.get_parameter('output_topic').value
        scan_topic = self.get_parameter('scan_topic').value
        camera_info_topic = self.get_parameter('camera_info_topic').value
        nav_action_server = self.get_parameter('nav_action_server').value
        status_topic = self.get_parameter('status_topic').value
        
        self.workspace_dir = self.get_parameter('workspace_dir').value
        self.model_name = self.get_parameter('model_name').value
        self.conf_threshold = self.get_parameter('conf_threshold').value
        self.nms_threshold = self.get_parameter('nms_threshold').value
        self.kp_conf_threshold = self.get_parameter('kp_conf_threshold').value
        self.onnx_input_size = self.get_parameter('onnx_input_size').value
        self.onnx_threads = self.get_parameter('onnx_threads').value
        self.target_fps = self.get_parameter('target_fps').value
        self.cpu_affinity_cores = [int(c) for c in self.get_parameter('cpu_affinity_cores').value]
        self.nice_increment = int(self.get_parameter('nice_increment').value)
        self.last_inference_time = 0.0
        
        self.f_x = self.get_parameter('focal_length_x').value
        self.f_y = self.get_parameter('focal_length_y').value
        self.c_x = self.get_parameter('center_x').value
        self.c_y = self.get_parameter('center_y').value
        
        self.camera_frame_id = self.get_parameter('camera_frame_id').value
        self.laser_frame_id = self.get_parameter('laser_frame_id').value
        self.base_frame_id = self.get_parameter('base_frame_id').value
        self.map_frame_id = self.get_parameter('map_frame_id').value
        
        self.safety_distance = self.get_parameter('safety_distance').value
        self.camera_mount_x = self.get_parameter('camera_mount_x').value
        self.camera_mount_y = self.get_parameter('camera_mount_y').value
        self.camera_mount_z = self.get_parameter('camera_mount_z').value
        self.camera_laser_yaw_offset = self.get_parameter('camera_laser_yaw_offset').value
        
        self.person_shoulder_width = self.get_parameter('person_avg_shoulder_width').value
        self.lidar_gate_margin = self.get_parameter('lidar_gate_range_margin').value
        self.lidar_gate_angle_rad = np.radians(self.get_parameter('lidar_gate_angle_deg').value)
        self.goal_cooldown_sec = self.get_parameter('goal_cooldown_sec').value

        self.arm_raise_head_margin = self.get_parameter('arm_raise_head_margin').value
        self.arm_raise_elbow_margin = self.get_parameter('arm_raise_elbow_margin').value

        self.home_x = self.get_parameter('home_x').value
        self.home_y = self.get_parameter('home_y').value
        self.home_yaw = self.get_parameter('home_yaw').value

        self.get_logger().info("Initializing YOLOv11 Pose & Sensor Fusion Node...")

        # Isolate YOLO to dedicated big cores and lower scheduling priority before thread pools start
        self._configure_process_isolation()

        # ----------------------------------------------------------------------
        # 3. Model Initialization
        # ----------------------------------------------------------------------
        self.use_ncnn = False
        self.ncnn_net = None
        self.use_onnx = False
        self.session = None
        self.model = None
        self._init_yolo_model()

        # ----------------------------------------------------------------------
        # 4. ROS Subscriptions, Publishers & Action Client
        # ----------------------------------------------------------------------
        self.bridge = CvBridge()
        cam_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.BEST_EFFORT
        )
        self.publisher = self.create_publisher(Image, output_topic, cam_qos)
        self.subscription = self.create_subscription(Image, input_topic, self.image_callback, cam_qos)
        
        status_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            reliability=QoSReliabilityPolicy.RELIABLE
        )
        self.status_pub = self.create_publisher(String, status_topic, status_qos)
        self.status_sub = self.create_subscription(String, status_topic, self.general_status_callback, status_qos)
        
        self.latest_scan = None
        self.scan_subscription = self.create_subscription(LaserScan, scan_topic, self.scan_callback, qos_profile_sensor_data)
        self.info_subscription = self.create_subscription(CameraInfo, camera_info_topic, self.camera_info_callback, qos_profile_sensor_data)
        
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        
        self.nav_client = ActionClient(self, NavigateToPose, nav_action_server)
        self.nav_goal_handle = None
        self.navigation_status = "IDLE"
        self.last_goal_sent_time = 0.0
        self.last_goal_failed_time = 0.0

        # Inter-Robot State Machine Initialization
        self.general_status = "IDLE"
        self.target_type = "NONE"  # "PERSON" or "HOME"
        self._publish_general_status("IDLE")

        # Temporal Filtering & Goal Smoothing Buffers (Tuned for ~3 FPS)
        self.declare_parameter('gesture_buffer_size', 6)
        self.declare_parameter('gesture_trigger_threshold', 4)
        self.declare_parameter('smooth_buffer_size', 5)

        gesture_buf_size = self.get_parameter('gesture_buffer_size').value
        self.gesture_trigger_thresh = self.get_parameter('gesture_trigger_threshold').value
        smooth_buf_size = self.get_parameter('smooth_buffer_size').value

        self.gesture_buffer = deque(maxlen=gesture_buf_size)
        self.target_pose_history = deque(maxlen=smooth_buf_size)

        # Visual Telemetry Stats
        self.prev_time = 0.0
        self.fps = 0.0
        self.tracker_mode = "Mono Est"
        self.fused_distance = 0.0
        self.gesture_active = False

        # Close-range (<50cm) Standing-in-front Trigger Parameters & State
        self.declare_parameter('enable_standing_trigger', True)
        self.declare_parameter('standing_duration_sec', 2.0)
        self.declare_parameter('standing_front_fov_deg', 45.0)
        self.declare_parameter('standing_max_lidar_dist_m', 0.55)
        self.declare_parameter('standing_min_lidar_points', 4)
        self.declare_parameter('standing_center_margin_px', 220.0)
        self.declare_parameter('standing_grace_sec', 0.6)
        self.declare_parameter('standing_cooldown_sec', 10.0)

        self.enable_standing_trigger = bool(self.get_parameter('enable_standing_trigger').value)
        self.standing_duration = float(self.get_parameter('standing_duration_sec').value)
        self.standing_half_fov_rad = np.radians(float(self.get_parameter('standing_front_fov_deg').value) * 0.5)
        self.standing_max_lidar_dist = float(self.get_parameter('standing_max_lidar_dist_m').value)
        self.standing_min_lidar_points = int(self.get_parameter('standing_min_lidar_points').value)
        self.standing_center_margin_px = float(self.get_parameter('standing_center_margin_px').value)
        self.standing_grace_sec = float(self.get_parameter('standing_grace_sec').value)
        self.standing_cooldown_sec = float(self.get_parameter('standing_cooldown_sec').value)

        self.standing_start_time = None
        self.standing_last_seen_time = 0.0
        self.last_standing_trigger_time = 0.0
        self.standing_elapsed = 0.0
        self.front_lidar_dist = None

    # ==========================================================================
    # Initialization & Status Helpers
    # ==========================================================================
    def _configure_process_isolation(self):
        """Pins YOLO to dedicated A73 big cores and lowers scheduling priority below control/Nav2 nodes."""
        if self.nice_increment > 0 and hasattr(os, 'nice'):
            try:
                new_nice = os.nice(self.nice_increment)
                self.get_logger().info(f"Adjusted process nice to {new_nice} (yielding to micro-ROS/Nav2)")
            except OSError as exc:
                self.get_logger().warn(f"Could not adjust process nice: {exc}")

        if self.cpu_affinity_cores and hasattr(os, 'sched_setaffinity'):
            try:
                allowed = os.sched_getaffinity(0)
                target = set(self.cpu_affinity_cores)
                if target.issubset(allowed):
                    os.sched_setaffinity(0, target)
                    self.get_logger().info(f"Pinned process CPU affinity to cores {sorted(target)} (leaving remaining cores for control/Nav2)")
                else:
                    self.get_logger().warn(
                        f"Requested CPU affinity {sorted(target)} not subset of allowed {sorted(allowed)}; keeping default affinity."
                    )
            except OSError as exc:
                self.get_logger().warn(f"Could not set CPU affinity: {exc}")

    def _init_yolo_model(self):
        """Loads NCNN (fastest on ARM CPU), ONNX Runtime fallback, or PyTorch YOLO."""
        base_stem = self.model_name.replace('.onnx', '').replace('.pt', '')
        ncnn_candidates = [
            (
                os.path.join(self.workspace_dir, f"{base_stem}.ncnn.param"),
                os.path.join(self.workspace_dir, f"{base_stem}.ncnn.bin"),
            ),
            (
                os.path.join(self.workspace_dir, f"{base_stem.replace('-', '_')}.ncnn.param"),
                os.path.join(self.workspace_dir, f"{base_stem.replace('-', '_')}.ncnn.bin"),
            ),
        ]

        if HAS_NCNN:
            for param_path, bin_path in ncnn_candidates:
                if os.path.exists(param_path) and os.path.exists(bin_path):
                    self.get_logger().info(f"Loading ARM-accelerated NCNN model: {param_path} ({self.onnx_threads} threads)")
                    net = ncnn.Net()
                    net.opt.use_vulkan_compute = False
                    net.opt.num_threads = int(self.onnx_threads)
                    net.opt.lightmode = True
                    net.opt.use_packing_layout = True
                    net.opt.use_fp16_packed = True
                    net.opt.use_fp16_storage = True
                    net.opt.use_fp16_arithmetic = True
                    if net.load_param(param_path) == 0 and net.load_model(bin_path) == 0:
                        self.ncnn_net = net
                        self.use_ncnn = True
                        self.get_logger().info("NCNN session initialized successfully!")
                        return
                    self.get_logger().warn("Failed to load NCNN model files; falling back to ONNX Runtime.")

        onnx_model_name = self.model_name if self.model_name.endswith('.onnx') else self.model_name.replace('.pt', '.onnx')
        onnx_model_path = os.path.join(self.workspace_dir, onnx_model_name)
        
        if HAS_ONNXRUNTIME:
            if not os.path.exists(onnx_model_path) and HAS_ULTRALYTICS:
                self.get_logger().info("ONNX model not found. Generating from PyTorch...")
                pt_model_name = self.model_name if self.model_name.endswith('.pt') else self.model_name.replace('.onnx', '.pt')
                pt_model_path = os.path.join(self.workspace_dir, pt_model_name)
                if not os.path.exists(pt_model_path):
                    _ = YOLO(pt_model_path)
                model_pt = YOLO(pt_model_path)
                model_pt.export(format='onnx', imgsz=self.onnx_input_size)
                
            if os.path.exists(onnx_model_path):
                self.get_logger().info(f"Loading accelerated ONNX model: {onnx_model_path}")
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = int(self.onnx_threads)
                opts.inter_op_num_threads = 1
                opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                
                self.session = ort.InferenceSession(onnx_model_path, sess_options=opts, providers=['CPUExecutionProvider'])
                self.input_name = self.session.get_inputs()[0].name
                self.use_onnx = True
                self.get_logger().info("ONNX Runtime session initialized successfully!")

        if not self.use_onnx:
            if not HAS_ULTRALYTICS:
                raise RuntimeError(
                    f"Neither onnxruntime (with model at {onnx_model_path}) nor ultralytics is available. "
                    "Install onnxruntime: pip install onnxruntime --break-system-packages"
                )
            pt_model_name = self.model_name if self.model_name.endswith('.pt') else self.model_name.replace('.onnx', '.pt')
            pt_model_path = os.path.join(self.workspace_dir, pt_model_name)
            self.model = YOLO(pt_model_path)
            self.get_logger().info("Fallback PyTorch model loaded successfully!")

    def _publish_general_status(self, status_str):
        """Updates internal status and publishes string to /general_status."""
        prev_status = getattr(self, 'general_status', 'IDLE')
        self.general_status = status_str
        if status_str == "IDLE":
            self.navigation_status = "IDLE"
            self.target_type = "NONE"
            self.standing_start_time = None
            self.standing_elapsed = 0.0
            if prev_status in ["SERVE", "RETURNING_HOME", "COMEBACK"]:
                self.last_standing_trigger_time = time.time()
        msg = String()
        msg.data = status_str
        self.status_pub.publish(msg)
        self.get_logger().info(f"Updated and published /general_status -> '{status_str}'")

    # ==========================================================================
    # ROS Callbacks
    # ==========================================================================
    def scan_callback(self, msg):
        self.latest_scan = msg

    def camera_info_callback(self, msg):
        if len(msg.k) >= 9 and msg.k[0] > 0.0:
            if not hasattr(self, '_camera_info_received'):
                self._camera_info_received = True
                self.get_logger().info(
                    f"Received valid CameraInfo intrinsics from topic: fx={msg.k[0]:.1f}, fy={msg.k[4]:.1f}, cx={msg.k[2]:.1f}, cy={msg.k[5]:.1f}"
                )
            self.f_x = msg.k[0]
            self.f_y = msg.k[4]
            self.c_x = msg.k[2]
            self.c_y = msg.k[5]

            # Extract distortion matrix D if available and precompute undistortion maps
            if len(msg.d) >= 4 and any(abs(val) > 1e-6 for val in msg.d):
                camera_matrix = np.array(msg.k, dtype=np.float32).reshape(3, 3)
                dist_coeffs = np.array(msg.d, dtype=np.float32)
                h, w = msg.height, msg.width
                if h > 0 and w > 0 and (not hasattr(self, '_undistort_map1') or getattr(self, '_undistort_shape', None) != (w, h)):
                    self._undistort_map1, self._undistort_map2 = cv2.initUndistortRectifyMap(
                        camera_matrix, dist_coeffs, None, camera_matrix, (w, h), cv2.CV_32FC1
                    )
                    self._undistort_shape = (w, h)
                    if not hasattr(self, '_undistort_logged'):
                        self._undistort_logged = True
                        self.get_logger().info(f"Initialized OpenCV Undistort maps for image shape ({w}x{h}).")
        else:
            if not hasattr(self, '_camera_info_warned'):
                self._camera_info_warned = True
                self.get_logger().warn("CameraInfo topic received uncalibrated intrinsics (all zeros). Retaining default focal length fallback (fx=550.0).")

    def general_status_callback(self, msg):
        """Listens to /general_status for inter-robot commands (e.g. 'COMEBACK', 'IDLE')."""
        cmd = msg.data.strip().upper()
        if cmd == "COMEBACK":
            if self.general_status != "RETURNING_HOME":
                self.get_logger().info("Received 'COMEBACK' command! Returning to home origin pose (0,0,0)...")
                self._send_home_navigation_goal()
        elif cmd == "IDLE":
            if self.general_status != "IDLE":
                self.get_logger().info("Received 'IDLE' command! Transitioning state to IDLE.")
                self._publish_general_status("IDLE")

    # ==========================================================================
    # Navigation Action Dispatch & Handlers
    # ==========================================================================
    def send_navigation_goal(self, pose_goal):
        if self.nav_goal_handle is not None:
            self.get_logger().info("Canceling previous navigation target...")
            self.nav_goal_handle.cancel_goal_async()
            
        self.get_logger().info("Dispatching goal target to Nav2...")
        self.navigation_status = "PLANNING"
        
        if not self.nav_client.server_is_ready():
            self.get_logger().warn("Nav2 Action Server is not ready yet!")
            self.navigation_status = "FAILED"
            self.last_goal_failed_time = time.time()
            if self.target_type == "HOME":
                self._publish_general_status("IDLE")
                self.target_type = "NONE"
            return
            
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose_goal
        
        self.send_goal_future = self.nav_client.send_goal_async(
            goal_msg,
            feedback_callback=self.nav_feedback_callback
        )
        self.send_goal_future.add_done_callback(self.nav_goal_response_callback)

    def _send_home_navigation_goal(self):
        """Constructs home origin pose (0,0,0) and dispatches to Nav2 if not already at home."""
        # Check if robot is already at home origin to prevent unnecessary movement
        try:
            if self.tf_buffer.can_transform(self.map_frame_id, self.base_frame_id, rclpy.time.Time()):
                t_base = self.tf_buffer.lookup_transform(self.map_frame_id, self.base_frame_id, rclpy.time.Time())
                robot_x = t_base.transform.translation.x
                robot_y = t_base.transform.translation.y
                
                # Extract yaw angle from orientation quaternion
                q = t_base.transform.rotation
                siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
                cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
                robot_yaw = np.arctan2(siny_cosp, cosy_cosp)
                
                dist_to_home = np.sqrt((robot_x - self.home_x)**2 + (robot_y - self.home_y)**2)
                yaw_diff = np.abs(np.arctan2(np.sin(robot_yaw - self.home_yaw), np.cos(robot_yaw - self.home_yaw)))
                
                if dist_to_home <= 0.15 and yaw_diff <= 0.25:
                    self.get_logger().info(
                        f"Robot is already at Home origin (dist={dist_to_home:.2f}m, yaw_diff={np.degrees(yaw_diff):.1f}°). Skipping home movement."
                    )
                    self._publish_general_status("IDLE")
                    return
        except Exception as tf_ex:
            self.get_logger().warn(f"Could not verify robot pose before returning home: {tf_ex}")

        self.target_type = "HOME"
        self._publish_general_status("RETURNING_HOME")

        home_pose = PoseStamped()
        home_pose.header.frame_id = self.map_frame_id
        home_pose.header.stamp = self.get_clock().now().to_msg()
        home_pose.pose.position.x = self.home_x
        home_pose.pose.position.y = self.home_y
        
        q_z = np.sin(self.home_yaw / 2.0)
        q_w = np.cos(self.home_yaw / 2.0)
        home_pose.pose.orientation.z = q_z
        home_pose.pose.orientation.w = q_w

        self.send_navigation_goal(home_pose)

    def nav_goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn("Navigation target REJECTED by Nav2.")
            self.navigation_status = "FAILED"
            self.last_goal_failed_time = time.time()
            if self.target_type == "PERSON":
                self.get_logger().warn("Navigation to person REJECTED by Nav2! Automatically returning home...")
                self._send_home_navigation_goal()
            elif self.target_type == "HOME":
                self._publish_general_status("IDLE")
                self.target_type = "NONE"
            return
            
        self.get_logger().info("Navigation target ACCEPTED by Nav2.")
        self.nav_goal_handle = goal_handle
        self.navigation_status = "EXECUTING"
        
        self.get_result_future = goal_handle.get_result_async()
        self.get_result_future.add_done_callback(self.nav_result_callback)

    def nav_feedback_callback(self, feedback_msg):
        pass

    def nav_result_callback(self, future):
        status = future.result().status
        if status == 4:  # GoalStatus.STATUS_SUCCEEDED
            self.get_logger().info("Robot successfully reached target position!")
            self.navigation_status = "ARRIVED"
            if self.target_type == "PERSON":
                self.get_logger().info("Arrived at person! Transitioning to SERVE state and standing by for commands.")
                self._publish_general_status("SERVE")
                self.target_type = "NONE"
            elif self.target_type == "HOME":
                self.get_logger().info("Arrived at home pose! Transitioning back to IDLE state.")
                self._publish_general_status("IDLE")
                self.target_type = "NONE"
        else:
            self.get_logger().warn(f"Navigation failed or aborted (status={status})")
            self.navigation_status = "FAILED"
            self.last_goal_failed_time = time.time()
            if self.target_type == "PERSON":
                self.get_logger().warn("Navigation to person stopped/failed. Transitioning to IDLE state.")
                self._publish_general_status("IDLE")
                self.target_type = "NONE"
            elif self.target_type == "HOME":
                self._publish_general_status("IDLE")
                self.target_type = "NONE"
        self.nav_goal_handle = None

    # ==========================================================================
    # Main Image Pipeline Callback
    # ==========================================================================
    def image_callback(self, msg):
        cur_wall_time = time.time()
        min_interval = 1.0 / max(0.1, self.target_fps)
        # Allow a 15% jitter margin so 10/15/30 Hz camera frames arriving slightly early aren't dropped for a full cycle
        if (cur_wall_time - self.last_inference_time) < (min_interval * 0.85):
            return
        self.last_inference_time = cur_wall_time

        start_time = cur_wall_time
        
        try:
            is_jpeg_payload = (
                msg.encoding in ['mjpeg', 'raw_mjpeg', '8UC1', 'jpeg', 'compressed']
                or (len(msg.data) >= 3 and msg.data[0] == 0xFF and msg.data[1] == 0xD8 and msg.data[2] == 0xFF)
            )
            if is_jpeg_payload:
                np_arr = np.frombuffer(msg.data, dtype=np.uint8)
                cv_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if cv_img is None:
                    return
            else:
                cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            if cv_img is None:
                self.get_logger().error("Decoded frame is None")
                return

            if hasattr(self, '_undistort_map1') and self._undistort_map1 is not None:
                cv_img = cv2.remap(cv_img, self._undistort_map1, self._undistort_map2, cv2.INTER_LINEAR)
        except Exception as e:
            self.get_logger().error(f"Image conversion failed: {e}")
            return
            
        has_debug_subs = self.publisher.get_subscription_count() > 0
        annotated_img = cv_img.copy() if has_debug_subs else None
        orig_h, orig_w = cv_img.shape[:2]
        
        self.gesture_active = False
        target_goal_pose = None

        # 1. Perform Inference (NCNN -> ONNX -> PyTorch)
        if self.use_ncnn:
            detections = self._run_ncnn_inference(cv_img, orig_w, orig_h)
        elif self.use_onnx:
            detections = self._run_onnx_inference(cv_img, orig_w, orig_h)
        else:
            detections = self._run_pytorch_inference(cv_img)

        num_persons = len(detections)

        # 2. Process Detections and Smart Multi-Person Selection
        raw_waving = False
        if num_persons > 0:
            target_idx, target_det, raw_waving = self._select_target_person(detections)

            # Update temporal ring buffer with active waving status
            self.gesture_buffer.append(raw_waving)
            num_positive_frames = sum(self.gesture_buffer)
            self.gesture_active = num_positive_frames >= self.gesture_trigger_thresh

            # Process tracking for the selected target person
            target_goal_pose = self._process_person_tracking(target_det['kpts'], target_det['kpts_conf'])

            # Render Visualizations only when debug_image has subscribers
            if has_debug_subs:
                for idx, det in enumerate(detections):
                    is_selected_waving = (idx == target_idx) and raw_waving
                    box_color = COLOR_EMERALD if is_selected_waving else COLOR_AMBER
                    label_prefix = "Target (Waving)" if is_selected_waving else "Person"
                    self._draw_detection_box(annotated_img, det['box'], det['score'], color=box_color, label_prefix=label_prefix)
                    self._draw_skeleton(annotated_img, det['kpts'], det['kpts_conf'])
        else:
            self.gesture_buffer.append(False)
            self.gesture_active = False


        if not self.gesture_active:
            self.target_pose_history.clear()

        cur_time = time.time()

        # 3. Auto-reset FAILED status to IDLE after 5-second failure cooldown
        if self.navigation_status == "FAILED" and (cur_time - self.last_goal_failed_time) > 5.0:
            self.navigation_status = "IDLE"

        # 4. Handle Navigation Action Triggering (Waving) & Close-Range Standing Trigger
        if self.gesture_active and target_goal_pose is not None:
            self.standing_start_time = None
            self.standing_elapsed = 0.0
            if self.general_status in ["IDLE", "SERVE"] and self.navigation_status in ["IDLE", "ARRIVED"]:
                if (cur_time - self.last_goal_sent_time) > self.goal_cooldown_sec:
                    if target_goal_pose == "ALREADY_THERE":
                        self.get_logger().info("Robot is already at target safety distance. Transitioning to SERVE state.")
                        self.navigation_status = "ARRIVED"
                        self._publish_general_status("SERVE")
                        self.target_type = "NONE"
                    elif isinstance(target_goal_pose, PoseStamped):
                        self.get_logger().info(f"Gesture triggered! Dispatching navigation goal towards person (state: {self.general_status})...")
                        self.last_goal_sent_time = cur_time
                        self.target_type = "PERSON"
                        self.send_navigation_goal(target_goal_pose)
            else:
                if not hasattr(self, '_last_gesture_block_log') or (cur_time - self._last_gesture_block_log) > 3.0:
                    self._last_gesture_block_log = cur_time
                    self.get_logger().warn(
                        f"Hand-wave gesture detected, but ignored because robot is busy in state: general_status='{self.general_status}', nav_status='{self.navigation_status}'."
                    )
        elif self._update_standing_trigger(detections, raw_waving, cur_time):
            self.get_logger().info(
                f"Person standing in front (lidar={self.front_lidar_dist:.2f}m <= {self.standing_max_lidar_dist:.2f}m) "
                f"for {self.standing_duration:.1f}s! Triggering Web SERVE..."
            )
            self.navigation_status = "ARRIVED"
            self.target_type = "NONE"
            self._publish_general_status("SERVE")

        # 4. Performance FPS & HUD Render (skip HUD & publish if nobody subscribes)
        inf_time_ms = (time.time() - start_time) * 1000.0
        self._update_fps(start_time)
        if has_debug_subs:
            self._draw_hud(annotated_img, inf_time_ms, num_persons)
            try:
                pub_msg = self.bridge.cv2_to_imgmsg(annotated_img, encoding='bgr8')
                pub_msg.header = msg.header
                self.publisher.publish(pub_msg)
            except Exception as e:
                self.get_logger().error(f"Debug image publishing failed: {e}")

    # ==========================================================================
    # Inference Helpers
    # ==========================================================================
    def _run_ncnn_inference(self, cv_img, orig_w, orig_h):
        """Runs ARM NEON-accelerated NCNN model inference."""
        mat_in = ncnn.Mat.from_pixels_resize(
            cv_img,
            ncnn.Mat.PixelType.PIXEL_BGR2RGB,
            orig_w,
            orig_h,
            self.onnx_input_size,
            self.onnx_input_size,
        )
        mat_in.substract_mean_normalize([], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])
        ex = self.ncnn_net.create_extractor()
        ex.input('in0', mat_in)
        _, mat_out = ex.extract('out0')
        predictions = np.array(mat_out).T
        return self._postprocess_yolo_pose(predictions, orig_w, orig_h)

    def _run_onnx_inference(self, cv_img, orig_w, orig_h):
        """Runs ONNX model inference and converts predictions to a list of detections."""
        img_resized = cv2.resize(cv_img, (self.onnx_input_size, self.onnx_input_size))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_norm = img_rgb.transpose(2, 0, 1)
        img_norm = np.expand_dims(img_norm, axis=0).astype(np.float32) / 255.0

        outputs = self.session.run(None, {self.input_name: img_norm})
        predictions = outputs[0][0].T
        return self._postprocess_yolo_pose(predictions, orig_w, orig_h)

    def _postprocess_yolo_pose(self, predictions, orig_w, orig_h):
        """Shared YOLO11-pose NMS and keypoint scaling for both NCNN and ONNX."""
        mask = predictions[:, 4] > self.conf_threshold
        predictions = predictions[mask]

        detections = []
        if len(predictions) == 0:
            return detections

        boxes = predictions[:, :4]
        scores = predictions[:, 4]
        kpts = predictions[:, 5:]

        nms_boxes = []
        for box in boxes:
            cx, cy, w, h = box
            x = cx - w / 2.0
            y = cy - h / 2.0
            nms_boxes.append([float(x), float(y), float(w), float(h)])

        indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), self.conf_threshold, self.nms_threshold)
        if len(indices) == 0:
            return detections

        if isinstance(indices, np.ndarray):
            indices = indices.flatten()

        x_scale = orig_w / float(self.onnx_input_size)
        y_scale = orig_h / float(self.onnx_input_size)

        for idx in indices:
            box = nms_boxes[idx]
            x1 = int(box[0] * x_scale)
            y1 = int(box[1] * y_scale)
            w_box = int(box[2] * x_scale)
            h_box = int(box[3] * y_scale)

            kp = kpts[idx].reshape(17, 3)
            kpts_scaled = kp[:, :2] * np.array([x_scale, y_scale])
            kpts_conf = kp[:, 2]

            detections.append({
                'box': (x1, y1, x1 + w_box, y1 + h_box),
                'score': float(scores[idx]),
                'kpts': kpts_scaled,
                'kpts_conf': kpts_conf
            })

        return detections

    def _run_pytorch_inference(self, cv_img):
        """Runs PyTorch YOLO fallback inference."""
        results = self.model.predict(source=cv_img, conf=self.conf_threshold, verbose=False)
        detections = []
        if len(results) == 0:
            return detections

        result = results[0]
        boxes = result.boxes
        keypoints = result.keypoints

        if keypoints is None or boxes is None:
            return detections

        for i in range(len(boxes)):
            box = boxes[i].xyxy[0].cpu().numpy().astype(int)
            conf = float(boxes[i].conf[0].cpu().numpy())
            kpts = keypoints.xy[i].cpu().numpy()
            kpts_conf = keypoints.conf[i].cpu().numpy() if keypoints.conf is not None else np.ones(17)

            detections.append({
                'box': (box[0], box[1], box[2], box[3]),
                'score': conf,
                'kpts': kpts,
                'kpts_conf': kpts_conf
            })

        return detections

    # ==========================================================================
    # Visualization Helpers
    # ==========================================================================
    def _draw_detection_box(self, img, box, score, color=COLOR_AMBER, label_prefix="Person"):
        """Draws tech-style bracket corners and overlay label with customizable color and prefix."""
        x1, y1, x2, y2 = box
        box_w, box_h = x2 - x1, y2 - y1
        bracket_len = int(min(box_w, box_h) * 0.15)

        # Corners
        cv2.line(img, (x1, y1), (x1 + bracket_len, y1), color, 2)
        cv2.line(img, (x1, y1), (x1, y1 + bracket_len), color, 2)
        cv2.line(img, (x1 + box_w, y1), (x1 + box_w - bracket_len, y1), color, 2)
        cv2.line(img, (x1 + box_w, y1), (x1 + box_w, y1 + bracket_len), color, 2)
        cv2.line(img, (x1, y1 + box_h), (x1 + bracket_len, y1 + box_h), color, 2)
        cv2.line(img, (x1, y1 + box_h), (x1, y1 + box_h - bracket_len), color, 2)
        cv2.line(img, (x1 + box_w, y1 + box_h), (x1 + box_w - bracket_len, y1 + box_h), color, 2)
        cv2.line(img, (x1 + box_w, y1 + box_h), (x1 + box_w, y1 + box_h - bracket_len), color, 2)

        # Semi-transparent overlay (ROI-only to avoid full-frame copy/blend)
        img_h, img_w = img.shape[:2]
        rx1, ry1 = max(0, x1), max(0, y1)
        rx2, ry2 = min(img_w, x2), min(img_h, y2)
        if rx2 > rx1 and ry2 > ry1:
            roi = img[ry1:ry2, rx1:rx2]
            tint = np.full_like(roi, color)
            cv2.addWeighted(tint, 0.1, roi, 0.9, 0, dst=roi)

        # Label tag
        label = f"{label_prefix}: {score:.2f}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - lh - 8), (x1 + lw + 12, y1), color, -1)
        cv2.putText(img, label, (x1 + 6, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)


    def _draw_skeleton(self, img, kpts, kpts_conf):
        """Draws body joints and skeleton connections."""
        for pt1_idx, pt2_idx in SKELETON_CONNECTIONS:
            if pt1_idx < len(kpts) and pt2_idx < len(kpts):
                if kpts_conf[pt1_idx] > self.kp_conf_threshold and kpts_conf[pt2_idx] > self.kp_conf_threshold:
                    x1_k, y1_k = kpts[pt1_idx].astype(int)
                    x2_k, y2_k = kpts[pt2_idx].astype(int)
                    cv2.line(img, (x1_k, y1_k), (x2_k, y2_k), COLOR_NEON_BLUE, 2, cv2.LINE_AA)

        for pt_idx in range(len(kpts)):
            if kpts_conf[pt_idx] > self.kp_conf_threshold:
                xk, yk = kpts[pt_idx].astype(int)
                cv2.circle(img, (xk, yk), 4, COLOR_NEON_PINK, -1, cv2.LINE_AA)
                cv2.circle(img, (xk, yk), 6, COLOR_WHITE, 1, cv2.LINE_AA)

    # ==========================================================================
    # Gesture & Tracking Logic Helpers
    # ==========================================================================
    def _is_arm_raised(self, kpts, kpts_conf):
        """
        Evaluates single-frame arm gesture with strict geometry criteria:
        1. Calculates spatial scale (shoulder width) and head position (head_top_y, head_center_x).
        2. Filters out false positives like holding/hugging head with 2 hands ("ôm đầu").
        3. Filters out single hand resting on head/face.
        4. Requires raised wrist to be significantly above head top, elbow, and shoulder.
        """
        l_sh_conf = kpts_conf[5] if len(kpts_conf) > 5 else 0.0
        r_sh_conf = kpts_conf[6] if len(kpts_conf) > 6 else 0.0
        l_el_conf = kpts_conf[7] if len(kpts_conf) > 7 else 0.0
        r_el_conf = kpts_conf[8] if len(kpts_conf) > 8 else 0.0
        l_wr_conf = kpts_conf[9] if len(kpts_conf) > 9 else 0.0
        r_wr_conf = kpts_conf[10] if len(kpts_conf) > 10 else 0.0

        # Require at least one shoulder to be valid
        if l_sh_conf <= self.kp_conf_threshold and r_sh_conf <= self.kp_conf_threshold:
            return False

        # Calculate spatial scale (shoulder_dist)
        if l_sh_conf > self.kp_conf_threshold and r_sh_conf > self.kp_conf_threshold:
            dx_sh = kpts[5, 0] - kpts[6, 0]
            dy_sh = kpts[5, 1] - kpts[6, 1]
            shoulder_dist = max(float(np.sqrt(dx_sh**2 + dy_sh**2)), 20.0)
            shoulder_avg_y = (kpts[5, 1] + kpts[6, 1]) / 2.0
            head_center_x = (kpts[5, 0] + kpts[6, 0]) / 2.0
        elif l_sh_conf > self.kp_conf_threshold:
            shoulder_dist = 60.0
            shoulder_avg_y = kpts[5, 1]
            head_center_x = kpts[5, 0]
        else:
            shoulder_dist = 60.0
            shoulder_avg_y = kpts[6, 1]
            head_center_x = kpts[6, 0]

        # Calculate Head Center & Head Top (smaller y = higher in image)
        head_kp_indices = [0, 1, 2, 3, 4]  # Nose, L_Eye, R_Eye, L_Ear, R_Ear
        valid_head_y = [kpts[idx, 1] for idx in head_kp_indices if idx < len(kpts_conf) and kpts_conf[idx] > self.kp_conf_threshold and (kpts[idx, 0] > 1e-3 or kpts[idx, 1] > 1e-3)]
        valid_head_x = [kpts[idx, 0] for idx in head_kp_indices if idx < len(kpts_conf) and kpts_conf[idx] > self.kp_conf_threshold and (kpts[idx, 0] > 1e-3 or kpts[idx, 1] > 1e-3)]

        if len(valid_head_x) > 0:
            head_center_x = float(np.mean(valid_head_x))

        if len(valid_head_y) > 0:
            head_top_y = min(valid_head_y) - 0.15 * shoulder_dist
        else:
            head_top_y = shoulder_avg_y - 0.65 * shoulder_dist

        head_margin = getattr(self, 'arm_raise_head_margin', 0.15)
        elbow_margin = getattr(self, 'arm_raise_elbow_margin', 0.20)

        # ----------------------------------------------------------------------
        # Anti-False-Positive 1: Reject 2 Hands Holding/Clutching Head ("Ôm đầu")
        # ----------------------------------------------------------------------
        if l_wr_conf > self.kp_conf_threshold and r_wr_conf > self.kp_conf_threshold:
            l_wr_x, l_wr_y = kpts[9, 0], kpts[9, 1]
            r_wr_x, r_wr_y = kpts[10, 0], kpts[10, 1]
            l_near_head = (abs(l_wr_x - head_center_x) < 0.75 * shoulder_dist) and (l_wr_y < shoulder_avg_y + 0.2 * shoulder_dist)
            r_near_head = (abs(r_wr_x - head_center_x) < 0.75 * shoulder_dist) and (r_wr_y < shoulder_avg_y + 0.2 * shoulder_dist)
            if l_near_head and r_near_head:
                return False

        # ----------------------------------------------------------------------
        # Evaluate Left Arm Raise
        # ----------------------------------------------------------------------
        left_raised = False
        if l_wr_conf > self.kp_conf_threshold and l_sh_conf > self.kp_conf_threshold:
            wrist_x, wrist_y = kpts[9, 0], kpts[9, 1]
            shoulder_y = kpts[5, 1]

            # Must be significantly above head top and shoulder
            if wrist_y < (head_top_y - head_margin * shoulder_dist) and wrist_y < (shoulder_y - 0.60 * shoulder_dist):
                if l_el_conf > self.kp_conf_threshold:
                    elbow_y = kpts[7, 1]
                    if wrist_y < (elbow_y - elbow_margin * shoulder_dist):
                        # Reject if wrist is resting directly over head center
                        if not (abs(wrist_x - head_center_x) < 0.35 * shoulder_dist and wrist_y > (head_top_y - 0.35 * shoulder_dist)):
                            left_raised = True
                else:
                    if not (abs(wrist_x - head_center_x) < 0.35 * shoulder_dist and wrist_y > (head_top_y - 0.35 * shoulder_dist)):
                        left_raised = True

        # ----------------------------------------------------------------------
        # Evaluate Right Arm Raise
        # ----------------------------------------------------------------------
        right_raised = False
        if r_wr_conf > self.kp_conf_threshold and r_sh_conf > self.kp_conf_threshold:
            wrist_x, wrist_y = kpts[10, 0], kpts[10, 1]
            shoulder_y = kpts[6, 1]

            # Must be significantly above head top and shoulder
            if wrist_y < (head_top_y - head_margin * shoulder_dist) and wrist_y < (shoulder_y - 0.60 * shoulder_dist):
                if r_el_conf > self.kp_conf_threshold:
                    elbow_y = kpts[8, 1]
                    if wrist_y < (elbow_y - elbow_margin * shoulder_dist):
                        # Reject if wrist is resting directly over head center
                        if not (abs(wrist_x - head_center_x) < 0.35 * shoulder_dist and wrist_y > (head_top_y - 0.35 * shoulder_dist)):
                            right_raised = True
                else:
                    if not (abs(wrist_x - head_center_x) < 0.35 * shoulder_dist and wrist_y > (head_top_y - 0.35 * shoulder_dist)):
                        right_raised = True

        return left_raised or right_raised

    def _select_target_person(self, detections):
        """
        Smart Multi-Person Selection:
        Scans all detected persons, identifies candidates with raised arms,
        and selects the candidate closest to the camera frame center (c_x).
        Returns: (target_index, target_detection_dict, is_any_person_waving)
        """
        waving_candidates = []
        for idx, det in enumerate(detections):
            if self._is_arm_raised(det['kpts'], det['kpts_conf']):
                box = det['box']
                center_x = (box[0] + box[2]) / 2.0
                dist_to_center = abs(center_x - self.c_x)
                waving_candidates.append((dist_to_center, idx, det))

        if len(waving_candidates) > 0:
            # Sort by proximity to center of FOV
            waving_candidates.sort(key=lambda item: item[0])
            best_idx = waving_candidates[0][1]
            best_det = waving_candidates[0][2]
            return best_idx, best_det, True

        # Fallback to primary detection if no arm raised
        return 0, detections[0], False

    def _check_front_lidar_presence(self):
        """Checks 45-deg front cone on /scan for a person-sized cluster <= standing_max_lidar_dist_m."""
        scan = self.latest_scan
        if scan is None or len(scan.ranges) == 0:
            return None

        ranges = np.asarray(scan.ranges, dtype=np.float32)
        angles = scan.angle_min + np.arange(len(ranges), dtype=np.float32) * scan.angle_increment
        front_mask = np.abs(angles) <= self.standing_half_fov_rad
        valid_mask = (
            front_mask
            & np.isfinite(ranges)
            & (ranges >= max(0.05, float(scan.range_min)))
            & (ranges <= self.standing_max_lidar_dist)
        )
        hits = ranges[valid_mask]
        if len(hits) < self.standing_min_lidar_points:
            return None
        return float(np.median(hits))

    def _update_standing_trigger(self, detections, raw_waving, cur_time):
        """
        Triggers SERVE directly to Web when a human stands within <50cm in front
        (Camera confirms person + 45-deg front LiDAR confirms <=0.55m) for 2.0s.
        """
        if not self.enable_standing_trigger:
            return False

        if self.general_status != "IDLE" or self.navigation_status != "IDLE" or raw_waving:
            self.standing_start_time = None
            self.standing_elapsed = 0.0
            self.front_lidar_dist = None
            return False

        if (cur_time - self.last_standing_trigger_time) < self.standing_cooldown_sec:
            self.standing_start_time = None
            self.standing_elapsed = 0.0
            return False

        has_center_person = any(
            abs(((det['box'][0] + det['box'][2]) * 0.5) - self.c_x) <= self.standing_center_margin_px
            for det in detections
        )
        front_dist = self._check_front_lidar_presence() if has_center_person else None
        self.front_lidar_dist = front_dist

        if has_center_person and front_dist is not None:
            if self.standing_start_time is None:
                self.standing_start_time = cur_time
            self.standing_last_seen_time = cur_time
            self.standing_elapsed = cur_time - self.standing_start_time
            if self.standing_elapsed >= self.standing_duration:
                self.standing_start_time = None
                self.standing_elapsed = 0.0
                self.last_standing_trigger_time = cur_time
                return True
        else:
            if self.standing_start_time is not None and (cur_time - self.standing_last_seen_time) > self.standing_grace_sec:
                self.standing_start_time = None
                self.standing_elapsed = 0.0

        return False


    def _process_person_tracking(self, kpts, kpts_conf):
        """Estimates distance, fuses LiDAR range data, and projects Nav2 target pose with moving average smoothing."""
        left_shoulder = kpts[5]
        right_shoulder = kpts[6]

        if not (kpts_conf[5] > self.kp_conf_threshold and kpts_conf[6] > self.kp_conf_threshold):
            return None

        dx = left_shoulder[0] - right_shoulder[0]
        dy = left_shoulder[1] - right_shoulder[1]
        d_pixel = np.sqrt(dx**2 + dy**2)

        if d_pixel <= 5.0:
            return None

        # 1. Monocular Coarse Range Estimation
        Z_est = (self.person_shoulder_width * self.f_x) / d_pixel
        Z_est = float(np.clip(Z_est, 0.8, 8.0))

        # Calculate Torso Centroid using Shoulders (5, 6) and Hips (11, 12) if available
        shoulder_center_u = (left_shoulder[0] + right_shoulder[0]) / 2.0
        shoulder_center_v = (left_shoulder[1] + right_shoulder[1]) / 2.0

        if len(kpts_conf) > 12 and kpts_conf[11] > self.kp_conf_threshold and kpts_conf[12] > self.kp_conf_threshold:
            hip_center_u = (kpts[11, 0] + kpts[12, 0]) / 2.0
            hip_center_v = (kpts[11, 1] + kpts[12, 1]) / 2.0
            body_center_u = (shoulder_center_u + hip_center_u) / 2.0
            body_center_v = (shoulder_center_v + hip_center_v) / 2.0
        else:
            body_center_u = shoulder_center_u
            body_center_v = shoulder_center_v

        # 2. LiDAR Ray-Casting & Smart Hybrid Window Gating
        d_lidar = self._fuse_lidar_distance(body_center_u, body_center_v, Z_est)
        self.fused_distance = d_lidar

        # 3. 3D Coordinates in Camera Optical Frame
        Z_cam = d_lidar
        X_cam = Z_cam * (body_center_u - self.c_x) / self.f_x
        Y_cam = Z_cam * (body_center_v - self.c_y) / self.f_y

        # 4. Map Frame Transformation
        target_coords = self._transform_camera_to_map(X_cam, Y_cam, Z_cam)
        if target_coords is None:
            return None

        # 5. Moving Average Position Smoothing (5-frame filter)
        self.target_pose_history.append(target_coords)
        avg_x = float(np.mean([pt[0] for pt in self.target_pose_history]))
        avg_y = float(np.mean([pt[1] for pt in self.target_pose_history]))

        # 6. Safety Offset Goal Pose Generation
        return self._generate_safety_goal_pose(avg_x, avg_y)


    def _fuse_lidar_distance(self, shoulder_center_u, shoulder_center_v, Z_est):
        """
        Ray-casting LiDAR fusion with Smart Hybrid Window Gating.
        Projects sight vector (u, v) from camera to laser frame via TF2 to get true LiDAR azimuth,
        then filters LiDAR points within depth window [0.6*Z_est, 1.5*Z_est] to reject low obstacles.
        """
        self.tracker_mode = "Mono Est"
        if self.latest_scan is None:
            return Z_est

        # 1. Project sight ray into camera optical frame
        x_cam = (shoulder_center_u - self.c_x) / self.f_x
        y_cam = (shoulder_center_v - self.c_y) / self.f_y
        z_cam = 1.0

        p_cam = PointStamped()
        p_cam.header.frame_id = self.camera_frame_id
        p_cam.header.stamp = rclpy.time.Time().to_msg()
        p_cam.point.x = x_cam
        p_cam.point.y = y_cam
        p_cam.point.z = z_cam

        # 2. Transform sight ray point from camera optical frame to laser frame using TF2
        theta_laser = None
        try:
            if self.tf_buffer.can_transform(self.laser_frame_id, self.camera_frame_id, rclpy.time.Time()):
                p_laser = self.tf_buffer.transform(p_cam, self.laser_frame_id)
                # In laser frame (x forward, y left), angle is arctan2(y, x)
                theta_laser = np.arctan2(p_laser.point.y, p_laser.point.x)
        except Exception as tf_ex:
            self.get_logger().warn(f"Sight ray TF transform camera->laser failed: {tf_ex}")

        # Fallback angle estimation if TF fails
        if theta_laser is None:
            theta_cam = np.arctan2(shoulder_center_u - self.c_x, self.f_x)
            theta_laser = -theta_cam + self.camera_laser_yaw_offset

        # 3. Smart Hybrid Window Gating: filter out foreground low obstacles
        z_min_window = max(0.4, Z_est * 0.6)
        z_max_window = min(12.0, Z_est * 1.5 + 0.5)

        scan = self.latest_scan
        angles = scan.angle_min + np.arange(len(scan.ranges)) * scan.angle_increment
        angles_norm = np.arctan2(np.sin(angles), np.cos(angles))

        angle_diff = np.arctan2(
            np.sin(angles_norm - theta_laser),
            np.cos(angles_norm - theta_laser)
        )

        mask_angle = np.abs(angle_diff) <= self.lidar_gate_angle_rad
        valid_ranges = []
        for s_idx in np.where(mask_angle)[0]:
            r = scan.ranges[s_idx]
            if scan.range_min <= r <= scan.range_max:
                if z_min_window <= r <= z_max_window:
                    valid_ranges.append(r)

        if len(valid_ranges) > 0:
            self.tracker_mode = "LiDAR Fused"
            return float(np.median(valid_ranges))

        return Z_est

    def _transform_camera_to_map(self, X_cam, Y_cam, Z_cam):
        """Transforms 3D optical camera coordinates to (map_x, map_y)."""
        point_cam = PointStamped()
        point_cam.header.frame_id = self.camera_frame_id
        point_cam.header.stamp = rclpy.time.Time().to_msg()
        point_cam.point.x = X_cam
        point_cam.point.y = Y_cam
        point_cam.point.z = Z_cam

        # Direct Transform: camera_frame -> map
        try:
            if self.tf_buffer.can_transform(self.map_frame_id, self.camera_frame_id, rclpy.time.Time()):
                point_map = self.tf_buffer.transform(point_cam, self.map_frame_id)
                return (point_map.point.x, point_map.point.y)
        except Exception as ex:
            self.get_logger().warn(f"Direct camera-to-map transform failed: {ex}")

        # Fallback Transform: base_link -> map
        X_base = self.camera_mount_x + Z_cam
        Y_base = self.camera_mount_y - X_cam
        point_base = PointStamped()
        point_base.header.frame_id = self.base_frame_id
        point_base.header.stamp = rclpy.time.Time().to_msg()
        point_base.point.x = X_base
        point_base.point.y = Y_base
        point_base.point.z = self.camera_mount_z - Y_cam

        try:
            if self.tf_buffer.can_transform(self.map_frame_id, self.base_frame_id, rclpy.time.Time()):
                point_map = self.tf_buffer.transform(point_base, self.map_frame_id)
                return (point_map.point.x, point_map.point.y)
        except Exception as tf_ex:
            self.get_logger().warn(f"Fallback base-to-map transform failed: {tf_ex}")

        return None

    def _generate_safety_goal_pose(self, target_x_map, target_y_map):
        """Computes safety distance offset position and target yaw orientation."""
        try:
            t_base = self.tf_buffer.lookup_transform(self.map_frame_id, self.base_frame_id, rclpy.time.Time())
            robot_x = t_base.transform.translation.x
            robot_y = t_base.transform.translation.y

            dx_map = target_x_map - robot_x
            dy_map = target_y_map - robot_y
            dist_to_target = np.sqrt(dx_map**2 + dy_map**2)

            if dist_to_target <= (self.safety_distance + 0.10):
                return "ALREADY_THERE"

            ratio = (dist_to_target - self.safety_distance) / dist_to_target
            goal_x = robot_x + dx_map * ratio
            goal_y = robot_y + dy_map * ratio

            dist_to_goal = np.sqrt((goal_x - robot_x)**2 + (goal_y - robot_y)**2)
            if dist_to_goal < 0.20:
                return "ALREADY_THERE"

            goal_yaw = np.arctan2(dy_map, dx_map)
            q_z = np.sin(goal_yaw / 2.0)
            q_w = np.cos(goal_yaw / 2.0)

            target_goal_pose = PoseStamped()
            target_goal_pose.header.frame_id = self.map_frame_id
            target_goal_pose.header.stamp = self.get_clock().now().to_msg()
            target_goal_pose.pose.position.x = goal_x
            target_goal_pose.pose.position.y = goal_y
            target_goal_pose.pose.orientation.z = q_z
            target_goal_pose.pose.orientation.w = q_w
            return target_goal_pose
        except Exception as tf_rob_ex:
            self.get_logger().warn(f"Could not retrieve robot pose for goal calculation: {tf_rob_ex}")
            return None

    # ==========================================================================
    # HUD & Performance Tracking
    # ==========================================================================
    def _update_fps(self, start_time):
        """Updates exponential moving average FPS counter."""
        current_time = time.time()
        if self.prev_time > 0.0:
            current_fps = 1.0 / (current_time - self.prev_time)
            self.fps = 0.9 * self.fps + 0.1 * current_fps
        else:
            self.fps = 1.0 / (current_time - start_time)
        self.prev_time = current_time

    def _draw_hud(self, img, inf_time_ms, num_persons):
        """Renders HUD telemetry overlay panel."""
        hud_w, hud_h = 240, 180
        img_h, img_w = img.shape[:2]
        x1, y1 = 10, 10
        x2, y2 = min(img_w, x1 + hud_w), min(img_h, y1 + hud_h)
        if x2 > x1 and y2 > y1:
            roi = img[y1:y2, x1:x2]
            hud_bg = np.full_like(roi, COLOR_DARK_GRAY)
            cv2.addWeighted(hud_bg, 0.65, roi, 0.35, 0, dst=roi)

        cv2.rectangle(img, (10, 10), (10 + hud_w, 10 + hud_h), COLOR_EMERALD, 1, cv2.LINE_AA)
        cv2.putText(img, "YOLOv11 SENSOR FUSION", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_EMERALD, 1, cv2.LINE_AA)
        cv2.line(img, (20, 38), (10 + hud_w - 10, 38), COLOR_EMERALD, 1)

        if self.use_ncnn:
            backend_name = f"NCNN (FP16-{self.onnx_threads}T)"
        elif self.use_onnx:
            backend_name = f"ONNX (CPU-{self.onnx_threads}T)"
        else:
            backend_name = "PyTorch (CPU)"
        cv2.putText(img, f"Engine: {backend_name}", (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, f"FPS: {self.fps:.1f}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, f"Latency: {inf_time_ms:.1f} ms", (20, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1, cv2.LINE_AA)

        dist_str = f"Range: {self.fused_distance:.2f} m ({self.tracker_mode})" if num_persons > 0 else "Range: N/A"
        cv2.putText(img, dist_str, (20, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1, cv2.LINE_AA)

        gest_color = COLOR_EMERALD if self.gesture_active else COLOR_WHITE
        if self.standing_elapsed > 0.0 and self.front_lidar_dist is not None:
            gest_str = f"Close: {self.front_lidar_dist:.2f}m ({self.standing_elapsed:.1f}/{self.standing_duration:.1f}s)"
            gest_color = COLOR_AMBER
        else:
            gest_str = "Gesture: TRIGGERED" if self.gesture_active else "Gesture: WAITING"
        cv2.putText(img, gest_str, (20, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.4, gest_color, 1, cv2.LINE_AA)

        status_color = COLOR_EMERALD if self.general_status in ["SERVE", "IDLE"] else COLOR_AMBER
        cv2.putText(img, f"Robot State: {self.general_status}", (20, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1, cv2.LINE_AA)

        nav_color = COLOR_EMERALD if self.navigation_status in ["ARRIVED", "EXECUTING"] else (
            COLOR_CRIMSON if self.navigation_status == "FAILED" else COLOR_WHITE
        )
        cv2.putText(img, f"Nav Status: {self.navigation_status}", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.4, nav_color, 1, cv2.LINE_AA)
        cv2.putText(img, f"Detections: {num_persons}", (20, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1, cv2.LINE_AA)


def main(args=None):
    rclpy.init(args=args)
    node = YoloV11PoseDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down YOLOv11 Pose Detector Node...")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
