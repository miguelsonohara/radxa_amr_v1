#!/usr/bin/env python3
"""
YOLOv11 Pose Detector & Sensor Fusion Node
-----------------------------------------
Refactored for ROS 2 Jazzy:
- Decoupled 3-stage pipeline (Non-blocking ROS Image Rx -> AI Worker -> Gated Render/MJPEG)
- Aspect-ratio-preserving letterbox preprocessing + inverse coordinate mapping
- ROI-only alpha blending for zero full-frame copies
- Big-core (Cortex-A73) CPU affinity option for AI inference worker
- Inter-robot state machine via /general_status (IDLE, SERVE, COMEBACK -> RETURNING_HOME -> IDLE)
"""

import os

# Prevent OpenMP/OpenBLAS/OpenCV thread contention on ARM SBC
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import queue
import threading
import time
from collections import deque

import cv2
cv2.setNumThreads(1)
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
    qos_profile_sensor_data,
)
from geometry_msgs.msg import PointStamped, PoseStamped
from nav2_msgs.action import NavigateToPose
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import String

import tf2_geometry_msgs  # noqa: F401 - registers PoseStamped/PointStamped with tf2
import tf2_ros
from cv_bridge import CvBridge

from yolov11_pose_detector.yolox_wave_engine import (
    CrowdPersonWaveTracker,
    NCNNYOLODetector,
    Wave1DCNNNumpy,
    resolve_model_file,
)

# Optional legacy backends stay lazy/disabled at module import to avoid loading unused runtimes into RAM.
YOLO = None
HAS_ULTRALYTICS = False
ort = None
HAS_ONNXRUNTIME = False

try:
    import ncnn
    HAS_NCNN = True
except ImportError:
    ncnn = None
    HAS_NCNN = False


# ==============================================================================
# Global Visual Constants
# ==============================================================================
COLOR_NEON_BLUE = (255, 191, 0)
COLOR_NEON_PINK = (203, 192, 255)
COLOR_EMERALD = (87, 207, 80)
COLOR_AMBER = (0, 165, 255)
COLOR_DARK_GRAY = (40, 40, 40)
COLOR_WHITE = (255, 255, 255)
COLOR_CRIMSON = (45, 0, 220)

SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),      # Facial landmarks
    (5, 6),                              # Shoulders
    (5, 7), (7, 9),                      # Left arm
    (6, 8), (8, 10),                     # Right arm
    (5, 11), (6, 12), (11, 12),          # Torso / Hips
    (11, 13), (13, 15),                  # Left leg
    (12, 14), (14, 16)                   # Right leg
]


def _get_memory_mb():
    """Returns current process physical RAM usage (RSS) in MB."""
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _detect_big_cpu_cores():
    """Returns indices of highest-frequency CPU cores (e.g. Cortex-A73 on A311D)."""
    freqs = {}
    cpu_count = os.cpu_count() or 0
    for cpu_idx in range(cpu_count):
        freq_path = f"/sys/devices/system/cpu/cpu{cpu_idx}/cpufreq/cpuinfo_max_freq"
        try:
            with open(freq_path, "r") as f:
                freqs[cpu_idx] = int(f.read().strip())
        except OSError:
            pass
    if len(freqs) < 2:
        return set()
    max_freq = max(freqs.values())
    min_freq = min(freqs.values())
    if max_freq <= min_freq:
        return set()
    return {idx for idx, freq in freqs.items() if freq == max_freq}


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
        self.declare_parameter('detector_backend', 'wavenet')
        self.declare_parameter('wavenet_model_path', '')
        self.declare_parameter('wavenet_input_size', 160)
        self.declare_parameter('wavenet_threads', 2)
        self.declare_parameter('yolox_param_path', '')
        self.declare_parameter('yolox_bin_path', '')
        self.declare_parameter('wave_npz_path', '')
        self.declare_parameter('yolox_input_w', 320)
        self.declare_parameter('yolox_input_h', 192)
        self.declare_parameter('person_conf', 0.45)
        self.declare_parameter('hand_conf', 0.22)
        self.declare_parameter('wave_high', 0.50)
        self.declare_parameter('wave_low', 0.18)
        self.declare_parameter('wave_hold', 0.12)
        self.declare_parameter('wave_confirm_frames', 2)
        self.declare_parameter('max_person_missed', 8)
        self.declare_parameter('person_avg_width', 0.48)

        self.declare_parameter('model_name', 'yolo11n-pose.onnx')
        self.declare_parameter('conf_threshold', 0.4)
        self.declare_parameter('nms_threshold', 0.45)
        self.declare_parameter('kp_conf_threshold', 0.4)
        self.declare_parameter('onnx_input_size', 320)
        self.declare_parameter('onnx_threads', 2)
        self.declare_parameter('target_fps', 12.0)
        self.declare_parameter('pin_ai_to_big_cores', True)
        self.declare_parameter('target_ui_fps', 12.0)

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

        self.declare_parameter('gesture_buffer_size', 6)
        self.declare_parameter('gesture_trigger_threshold', 4)
        self.declare_parameter('smooth_buffer_size', 5)

        self.declare_parameter('enable_standing_trigger', True)
        self.declare_parameter('standing_duration_sec', 2.0)
        self.declare_parameter('standing_front_fov_deg', 45.0)
        self.declare_parameter('standing_max_lidar_dist_m', 0.55)
        self.declare_parameter('standing_min_lidar_points', 4)
        self.declare_parameter('standing_center_margin_px', 220.0)
        self.declare_parameter('standing_grace_sec', 0.6)
        self.declare_parameter('standing_cooldown_sec', 10.0)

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
        self.detector_backend = str(self.get_parameter('detector_backend').value).strip().lower()
        self.wavenet_model_path = str(self.get_parameter('wavenet_model_path').value)
        self.wavenet_input_size = int(self.get_parameter('wavenet_input_size').value)
        self.wavenet_threads = int(self.get_parameter('wavenet_threads').value)
        self.yolox_param_path = str(self.get_parameter('yolox_param_path').value)
        self.yolox_bin_path = str(self.get_parameter('yolox_bin_path').value)
        self.wave_npz_path = str(self.get_parameter('wave_npz_path').value)
        self.yolox_input_w = int(self.get_parameter('yolox_input_w').value)
        self.yolox_input_h = int(self.get_parameter('yolox_input_h').value)
        self.person_conf = float(self.get_parameter('person_conf').value)
        self.hand_conf = float(self.get_parameter('hand_conf').value)
        self.wave_high = float(self.get_parameter('wave_high').value)
        self.wave_low = float(self.get_parameter('wave_low').value)
        self.wave_hold = float(self.get_parameter('wave_hold').value)
        self.wave_confirm_frames = int(self.get_parameter('wave_confirm_frames').value)
        self.max_person_missed = int(self.get_parameter('max_person_missed').value)
        self.person_avg_width = float(self.get_parameter('person_avg_width').value)

        self.model_name = self.get_parameter('model_name').value
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.nms_threshold = float(self.get_parameter('nms_threshold').value)
        self.kp_conf_threshold = float(self.get_parameter('kp_conf_threshold').value)
        self.onnx_input_size = int(self.get_parameter('onnx_input_size').value)
        self.onnx_threads = int(self.get_parameter('onnx_threads').value)
        self.target_fps = float(self.get_parameter('target_fps').value)
        self.pin_ai_to_big_cores = bool(self.get_parameter('pin_ai_to_big_cores').value)
        self.last_inference_time = 0.0
        self.target_ui_fps = float(self.get_parameter('target_ui_fps').value)

        self.f_x = float(self.get_parameter('focal_length_x').value)
        self.f_y = float(self.get_parameter('focal_length_y').value)
        self.c_x = float(self.get_parameter('center_x').value)
        self.c_y = float(self.get_parameter('center_y').value)

        self.camera_frame_id = self.get_parameter('camera_frame_id').value
        self.laser_frame_id = self.get_parameter('laser_frame_id').value
        self.base_frame_id = self.get_parameter('base_frame_id').value
        self.map_frame_id = self.get_parameter('map_frame_id').value

        self.safety_distance = float(self.get_parameter('safety_distance').value)
        self.camera_mount_x = float(self.get_parameter('camera_mount_x').value)
        self.camera_mount_y = float(self.get_parameter('camera_mount_y').value)
        self.camera_mount_z = float(self.get_parameter('camera_mount_z').value)
        self.camera_laser_yaw_offset = float(self.get_parameter('camera_laser_yaw_offset').value)

        self.person_shoulder_width = float(self.get_parameter('person_avg_shoulder_width').value)
        self.lidar_gate_margin = float(self.get_parameter('lidar_gate_range_margin').value)
        self.lidar_gate_angle_rad = np.radians(float(self.get_parameter('lidar_gate_angle_deg').value))
        self.goal_cooldown_sec = float(self.get_parameter('goal_cooldown_sec').value)

        self.arm_raise_head_margin = float(self.get_parameter('arm_raise_head_margin').value)
        self.arm_raise_elbow_margin = float(self.get_parameter('arm_raise_elbow_margin').value)

        self.home_x = float(self.get_parameter('home_x').value)
        self.home_y = float(self.get_parameter('home_y').value)
        self.home_yaw = float(self.get_parameter('home_yaw').value)

        gesture_buf_size = int(self.get_parameter('gesture_buffer_size').value)
        self.gesture_trigger_thresh = int(self.get_parameter('gesture_trigger_threshold').value)
        smooth_buf_size = int(self.get_parameter('smooth_buffer_size').value)

        self.gesture_buffer = deque(maxlen=gesture_buf_size)
        self.target_pose_history = deque(maxlen=smooth_buf_size)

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

        self.get_logger().info("Initializing YOLOv11 Pose & Sensor Fusion Node...")

        # ----------------------------------------------------------------------
        # 3. Concurrency State & Model Initialization
        # ----------------------------------------------------------------------
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._undistort_lock = threading.Lock()
        self._frame_cond = threading.Condition()

        self._latest_msg = None
        self._latest_msg_seq = 0
        self._decoded_cache_seq = -1
        self._decoded_cache_img = None
        self._decoded_cache_header = None

        self._latest_ai_state = {
            'detections': [],
            'valid_hands': [],
            'rejected_hands': [],
            'target_idx': -1,
            'raw_waving': False,
            'gesture_active': False,
            'frame_corrupted': False,
            'inf_time_ms': 0.0,
            'ai_fps': 0.0,
            'fused_distance': 0.0,
            'tracker_mode': 'Mono Est',
            'standing_elapsed': 0.0,
            'front_lidar_dist': None,
            'ram_mb': 0.0,
        }
        self._ros_cmd_queue = queue.Queue()

        self._big_cpu_cores = _detect_big_cpu_cores() if self.pin_ai_to_big_cores else set()

        self.use_wavenet = False
        self.wavenet_engine = None
        self.wavenet_runtime = "LiteRT"
        self._flat_frame_streak = 0
        self.use_yolox_cnn = False
        self.yolox_detector = None
        self.wave_tracker = None
        self.use_ncnn = False
        self.ncnn_net = None
        self.use_onnx = False
        self.session = None
        self.model = None
        self._init_yolo_model_pinned()

        # ----------------------------------------------------------------------
        # 4. ROS Subscriptions, Publishers & Action Client
        # ----------------------------------------------------------------------
        self.bridge = CvBridge()
        cam_sub_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.BEST_EFFORT
        )
        debug_pub_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE
        )
        self.publisher = self.create_publisher(Image, output_topic, debug_pub_qos)
        self.subscription = self.create_subscription(Image, input_topic, self.image_callback, cam_sub_qos)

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

        # Visual Telemetry Stats
        self.prev_time = 0.0
        self.fps = 0.0
        self.ui_fps = 0.0
        self.tracker_mode = "Mono Est"
        self.fused_distance = 0.0
        self.gesture_active = False

        # Process AI worker navigation/status commands safely on ROS executor thread
        self._cmd_timer = self.create_timer(0.02, self._drain_ros_command_queue)

        # ----------------------------------------------------------------------
        # 5. Start Worker Threads (AI Inference + Gated Debug Image Render)
        # ----------------------------------------------------------------------
        self._ai_thread = threading.Thread(target=self._ai_inference_worker, daemon=True)
        self._render_thread = threading.Thread(target=self._render_worker, daemon=True)
        self._ai_thread.start()
        self._render_thread.start()

    # ==========================================================================
    # Initialization & CPU Affinity Helpers
    # ==========================================================================
    def _init_yolo_model_pinned(self):
        """Pins big cores temporarily during model creation so worker threadpools inherit affinity."""
        orig_affinity = None
        if self._big_cpu_cores and hasattr(os, "sched_setaffinity"):
            try:
                orig_affinity = os.sched_getaffinity(0)
                os.sched_setaffinity(0, self._big_cpu_cores)
                self.get_logger().info(f"Pinning AI inference threads to big CPU cores: {sorted(self._big_cpu_cores)}")
            except OSError:
                orig_affinity = None

        try:
            self._init_yolo_model()
        finally:
            if orig_affinity is not None:
                try:
                    os.sched_setaffinity(0, orig_affinity)
                except OSError:
                    pass

    def _init_yolo_model(self):
        """Loads WaveNet LiteRT/ONNX (default), YOLOX-Nano NCNN + Wave1DCNN, or legacy YOLO11-Pose backends."""
        if self.detector_backend == 'wavenet':
            from yolov11_pose_detector.wavenet_engine import WaveNetWaveEngine

            if self.wavenet_model_path:
                model_path = resolve_model_file(
                    os.path.basename(self.wavenet_model_path),
                    self.workspace_dir,
                    self.wavenet_model_path,
                )
            else:
                model_path = resolve_model_file('movenet.tflite', self.workspace_dir, '')

            if not model_path:
                expected_name = self.wavenet_model_path or 'movenet.tflite'
                raise RuntimeError(
                    f"WaveNet model '{expected_name}' not found (wavenet_model_path='{self.wavenet_model_path}', "
                    f"workspace_dir='{self.workspace_dir}')."
                )
            expected_runtime = 'LiteRT' if str(model_path).lower().endswith('.tflite') else 'ONNX'
            self.get_logger().info(
                f"Loading WaveNet {expected_runtime} backend ({self.wavenet_input_size}px, {self.wavenet_threads} threads): {model_path}"
            )
            self.wavenet_engine = WaveNetWaveEngine(
                model_path=model_path,
                input_size=self.wavenet_input_size,
                threads=self.wavenet_threads,
            )
            self.wavenet_runtime = getattr(self.wavenet_engine.detector, 'runtime_name', 'LiteRT')
            self.use_wavenet = True
            self.get_logger().info(f"WaveNet {self.wavenet_runtime} backend initialized successfully!")
            return

        if self.detector_backend == 'yolox_cnn' and HAS_NCNN:
            param_path = resolve_model_file('model.ncnn.param', self.workspace_dir, self.yolox_param_path)
            bin_path = resolve_model_file('model.ncnn.bin', self.workspace_dir, self.yolox_bin_path)
            wave_npz_path = resolve_model_file('wave_1dcnn.npz', self.workspace_dir, self.wave_npz_path)
            if param_path and bin_path and wave_npz_path:
                self.get_logger().info(
                    f"Loading YOLOX+1DCNN NCNN pipeline ({self.onnx_threads} threads): "
                    f"{param_path}, {wave_npz_path}"
                )
                self.yolox_detector = NCNNYOLODetector(
                    param_path,
                    bin_path,
                    input_w=self.yolox_input_w,
                    input_h=self.yolox_input_h,
                    threads=self.onnx_threads,
                )
                wave_clf = Wave1DCNNNumpy(wave_npz_path)
                self.wave_tracker = CrowdPersonWaveTracker(
                    wave_clf,
                    wave_high=self.wave_high,
                    wave_low=self.wave_low,
                    wave_hold=self.wave_hold,
                    confirm_frames=self.wave_confirm_frames,
                    max_person_missed=self.max_person_missed,
                )
                self.use_yolox_cnn = True
                self.get_logger().info("YOLOX-Nano NCNN + Wave1DCNN initialized successfully!")
                return
            self.get_logger().warn(
                "YOLOX+1DCNN model files not found; falling back to legacy YOLO11-Pose backend."
            )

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
        with self._state_lock:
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
    # ROS Callbacks (Lightweight, Non-Blocking)
    # ==========================================================================
    def scan_callback(self, msg):
        with self._state_lock:
            self.latest_scan = msg

    def camera_info_callback(self, msg):
        if len(msg.k) >= 9 and msg.k[0] > 0.0:
            if not hasattr(self, '_camera_info_received'):
                self._camera_info_received = True
                self.get_logger().info(
                    f"Received valid CameraInfo intrinsics from topic: fx={msg.k[0]:.1f}, fy={msg.k[4]:.1f}, cx={msg.k[2]:.1f}, cy={msg.k[5]:.1f}"
                )
            with self._undistort_lock:
                self.f_x = msg.k[0]
                self.f_y = msg.k[4]
                self.c_x = msg.k[2]
                self.c_y = msg.k[5]

                if len(msg.d) >= 4 and any(abs(val) > 1e-6 for val in msg.d):
                    camera_matrix = np.array(msg.k, dtype=np.float32).reshape(3, 3)
                    dist_coeffs = np.array(msg.d, dtype=np.float32)
                    h, w = msg.height, msg.width
                    if h > 0 and w > 0 and (
                        not hasattr(self, '_undistort_map1') or getattr(self, '_undistort_shape', None) != (w, h)
                    ):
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
                self.get_logger().warn(
                    "CameraInfo topic received uncalibrated intrinsics (all zeros). Retaining default focal length fallback (fx=550.0)."
                )

    def general_status_callback(self, msg):
        """Listens to /general_status for inter-robot commands (e.g. 'COMEBACK', 'IDLE')."""
        cmd = msg.data.strip().upper()
        if cmd == "COMEBACK":
            with self._state_lock:
                already_returning = (self.general_status == "RETURNING_HOME")
            if not already_returning:
                self.get_logger().info("Received 'COMEBACK' command! Returning to home origin pose (0,0,0)...")
                self._send_home_navigation_goal()
        elif cmd == "IDLE":
            with self._state_lock:
                not_idle = (self.general_status != "IDLE")
            if not_idle:
                self.get_logger().info("Received 'IDLE' command! Transitioning state to IDLE.")
                self._publish_general_status("IDLE")

    def image_callback(self, msg):
        """Stores the latest raw ROS Image message without blocking the ROS 2 executor."""
        with self._frame_cond:
            self._latest_msg = msg
            self._latest_msg_seq += 1
            self._frame_cond.notify_all()

    # ==========================================================================
    # ROS Executor Command Queue & Navigation Action Handlers
    # ==========================================================================
    def _drain_ros_command_queue(self):
        """Executes Nav2 action / status updates queued by the AI worker on the ROS executor thread."""
        while True:
            try:
                cmd, payload = self._ros_cmd_queue.get_nowait()
            except queue.Empty:
                break

            if cmd == 'SEND_PERSON_GOAL':
                with self._state_lock:
                    if self.general_status not in ["IDLE", "SERVE"] or self.navigation_status not in ["IDLE", "ARRIVED"]:
                        continue
                    self.last_goal_sent_time = time.time()
                    self.target_type = "PERSON"
                self.send_navigation_goal(payload)
            elif cmd == 'SET_SERVE':
                with self._state_lock:
                    self.navigation_status = "ARRIVED"
                    self.target_type = "NONE"
                self._publish_general_status("SERVE")

    def send_navigation_goal(self, pose_goal):
        if self.nav_goal_handle is not None:
            self.get_logger().info("Canceling previous navigation target...")
            self.nav_goal_handle.cancel_goal_async()

        self.get_logger().info("Dispatching goal target to Nav2...")
        with self._state_lock:
            self.navigation_status = "PLANNING"

        if not self.nav_client.server_is_ready():
            self.get_logger().warn("Nav2 Action Server is not ready yet!")
            with self._state_lock:
                self.navigation_status = "FAILED"
                self.last_goal_failed_time = time.time()
                is_home = (self.target_type == "HOME")
            if is_home:
                self._publish_general_status("IDLE")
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
        try:
            if self.tf_buffer.can_transform(self.map_frame_id, self.base_frame_id, rclpy.time.Time()):
                t_base = self.tf_buffer.lookup_transform(self.map_frame_id, self.base_frame_id, rclpy.time.Time())
                robot_x = t_base.transform.translation.x
                robot_y = t_base.transform.translation.y

                q = t_base.transform.rotation
                siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
                cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
                robot_yaw = np.arctan2(siny_cosp, cosy_cosp)

                dist_to_home = np.sqrt((robot_x - self.home_x) ** 2 + (robot_y - self.home_y) ** 2)
                yaw_diff = np.abs(np.arctan2(np.sin(robot_yaw - self.home_yaw), np.cos(robot_yaw - self.home_yaw)))

                if dist_to_home <= 0.15 and yaw_diff <= 0.25:
                    self.get_logger().info(
                        f"Robot is already at Home origin (dist={dist_to_home:.2f}m, yaw_diff={np.degrees(yaw_diff):.1f}°). Skipping home movement."
                    )
                    self._publish_general_status("IDLE")
                    return
        except Exception as tf_ex:
            self.get_logger().warn(f"Could not verify robot pose before returning home: {tf_ex}")

        with self._state_lock:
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
            with self._state_lock:
                self.navigation_status = "FAILED"
                self.last_goal_failed_time = time.time()
                t_type = self.target_type
            if t_type == "PERSON":
                self.get_logger().warn("Navigation to person REJECTED by Nav2! Automatically returning home...")
                self._send_home_navigation_goal()
            elif t_type == "HOME":
                self._publish_general_status("IDLE")
            return

        self.get_logger().info("Navigation target ACCEPTED by Nav2.")
        self.nav_goal_handle = goal_handle
        with self._state_lock:
            self.navigation_status = "EXECUTING"

        self.get_result_future = goal_handle.get_result_async()
        self.get_result_future.add_done_callback(self.nav_result_callback)

    def nav_feedback_callback(self, feedback_msg):
        pass

    def nav_result_callback(self, future):
        status = future.result().status
        if status == 4:  # GoalStatus.STATUS_SUCCEEDED
            self.get_logger().info("Robot successfully reached target position!")
            with self._state_lock:
                self.navigation_status = "ARRIVED"
                t_type = self.target_type
            if t_type == "PERSON":
                self.get_logger().info("Arrived at person! Transitioning to SERVE state and standing by for commands.")
                self._publish_general_status("SERVE")
                with self._state_lock:
                    self.target_type = "NONE"
            elif t_type == "HOME":
                self.get_logger().info("Arrived at home pose! Transitioning back to IDLE state.")
                self._publish_general_status("IDLE")
        else:
            self.get_logger().warn(f"Navigation failed or aborted (status={status})")
            with self._state_lock:
                self.navigation_status = "FAILED"
                self.last_goal_failed_time = time.time()
                t_type = self.target_type
            if t_type in ("PERSON", "HOME"):
                self.get_logger().warn("Navigation stopped/failed. Transitioning to IDLE state.")
                self._publish_general_status("IDLE")
        self.nav_goal_handle = None

    # ==========================================================================
    # Frame Decode & Worker Threads (AI Inference + Gated 30 FPS Render/Stream)
    # ==========================================================================
    def _decode_image_msg(self, msg):
        """Decodes a ROS Image message (raw BGR/RGB or raw MJPEG) without extra full-frame copies."""
        try:
            encoding = msg.encoding
            buf = np.frombuffer(msg.data, dtype=np.uint8)
            if encoding == 'bgr8' and msg.height > 0 and msg.width > 0:
                cv_img = buf.reshape(msg.height, msg.width, 3)
            elif encoding == 'rgb8' and msg.height > 0 and msg.width > 0:
                cv_img = cv2.cvtColor(buf.reshape(msg.height, msg.width, 3), cv2.COLOR_RGB2BGR)
            elif (
                encoding in ('mjpeg', '8UC1', 'jpeg', 'compressed')
                or (len(buf) >= 2 and buf[0] == 0xFF and buf[1] == 0xD8)
            ):
                cv_img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if cv_img is None and encoding == '8UC1':
                    cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            else:
                cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            if cv_img is None:
                return None

            with self._undistort_lock:
                map1 = getattr(self, '_undistort_map1', None)
                map2 = getattr(self, '_undistort_map2', None)
            if map1 is not None and map2 is not None:
                cv_img = cv2.remap(cv_img, map1, map2, cv2.INTER_LINEAR)
            return cv_img
        except Exception as exc:
            self.get_logger().error(f"Image conversion failed: {exc}", throttle_duration_sec=5.0)
            return None

    def _get_decoded_frame(self, msg_seq, msg, copy=True):
        """Returns a decoded BGR frame for `msg_seq`, caching decode across AI and Render workers."""
        with self._state_lock:
            if self._decoded_cache_seq == msg_seq and self._decoded_cache_img is not None:
                cached = self._decoded_cache_img.copy() if copy else self._decoded_cache_img
                return cached, self._decoded_cache_header

        cv_img = self._decode_image_msg(msg)
        if cv_img is None:
            return None, None

        with self._state_lock:
            self._decoded_cache_seq = msg_seq
            self._decoded_cache_img = cv_img
            self._decoded_cache_header = msg.header
        return (cv_img.copy() if copy else cv_img), msg.header

    @staticmethod
    def _extract_frame_timestamp(header):
        """Extracts ROS header timestamp in seconds, falling back to monotonic clock."""
        if header is not None:
            stamp = getattr(header, 'stamp', None)
            if stamp is not None:
                sec = getattr(stamp, 'sec', 0)
                nanosec = getattr(stamp, 'nanosec', 0)
                if sec != 0 or nanosec != 0:
                    return float(sec) + float(nanosec) * 1e-9
        return time.monotonic()

    def _ai_inference_worker(self):
        """Dedicated worker thread running YOLO pose inference, LiDAR fusion, and gesture triggers."""
        if self._big_cpu_cores and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, self._big_cpu_cores)
            except OSError:
                pass

        last_processed_seq = -1
        ema_ai_fps = 0.0

        while not self._stop_event.is_set():
            with self._frame_cond:
                self._frame_cond.wait_for(
                    lambda: self._latest_msg_seq != last_processed_seq or self._stop_event.is_set(),
                    timeout=0.5,
                )
                if self._stop_event.is_set():
                    break

                if self.target_fps > 0.0:
                    min_interval = 1.0 / self.target_fps
                    while not self._stop_event.is_set():
                        remaining = (self.last_inference_time + min_interval) - time.perf_counter()
                        if remaining <= 0.0:
                            break
                        self._frame_cond.wait(timeout=remaining)
                    if self._stop_event.is_set():
                        break

                msg = self._latest_msg
                msg_seq = self._latest_msg_seq

            if msg is None or msg_seq == last_processed_seq:
                continue

            last_processed_seq = msg_seq
            try:
                t0 = time.perf_counter()
                self.last_inference_time = t0

                cv_img, header = self._get_decoded_frame(msg_seq, msg, copy=False)
                if cv_img is None:
                    continue

                sample = cv_img[::16, ::16]
                frame_std = float(sample.std(axis=(0, 1)).max()) if sample.ndim == 3 else float(sample.std())
                frame_corrupted = frame_std < 1.0
                if frame_corrupted:
                    self._flat_frame_streak += 1
                    if self._flat_frame_streak >= 5:
                        self.get_logger().error(
                            f"Camera feed appears corrupted/flat (std={frame_std:.2f}, "
                            f"mean_bgr={sample.mean(axis=(0, 1)).round(1).tolist()}, "
                            f"streak={self._flat_frame_streak}).",
                            throttle_duration_sec=5.0,
                        )
                else:
                    self._flat_frame_streak = 0

                orig_h, orig_w = cv_img.shape[:2]

                # 1. Perform Inference (WaveNet -> YOLOX+1DCNN -> NCNN -> ONNX -> PyTorch)
                valid_hands_px = []
                rejected_hands_px = []
                if self.use_wavenet:
                    frame_ts = self._extract_frame_timestamp(header)
                    detections = self.wavenet_engine.process_frame(cv_img, frame_ts)
                elif self.use_yolox_cnn:
                    persons, hands = self.yolox_detector.predict(
                        cv_img,
                        person_conf=self.person_conf,
                        hand_conf=self.hand_conf,
                        iou_thres=self.nms_threshold,
                    )
                    tracks, valid_hands, rejected_hands = self.wave_tracker.update(persons, hands)
                    detections = []
                    for tr in tracks:
                        bx1, by1, bx2, by2 = tr['box']
                        detections.append({
                            'box': (int(bx1 * orig_w), int(by1 * orig_h), int(bx2 * orig_w), int(by2 * orig_h)),
                            'score': float(tr['prob']),
                            'tid': int(tr['tid']),
                            'waving': bool(tr['waving']),
                            'stage': int(tr['stage']),
                            'kpts': None,
                            'kpts_conf': None,
                        })
                    valid_hands_px = [
                        ((int(h[0] * orig_w), int(h[1] * orig_h), int(h[2] * orig_w), int(h[3] * orig_h)), int(tid))
                        for h, tid in valid_hands
                    ]
                    rejected_hands_px = [
                        (int(h[0] * orig_w), int(h[1] * orig_h), int(h[2] * orig_w), int(h[3] * orig_h))
                        for h in rejected_hands
                    ]
                elif self.use_ncnn:
                    detections = self._run_ncnn_inference(cv_img, orig_w, orig_h)
                elif self.use_onnx:
                    detections = self._run_onnx_inference(cv_img, orig_w, orig_h)
                else:
                    detections = self._run_pytorch_inference(cv_img)

                # 2. Target Selection & Temporal Gesture Filtering
                raw_waving = False
                target_idx = -1
                target_goal_pose = None

                if len(detections) > 0:
                    target_idx, target_det, raw_waving = self._select_target_person(detections)
                    if self.use_wavenet or self.use_yolox_cnn:
                        # Stateful backends already maintain temporal confirmation & hold logic
                        self.gesture_active = raw_waving
                    else:
                        self.gesture_buffer.append(raw_waving)
                        self.gesture_active = sum(self.gesture_buffer) >= self.gesture_trigger_thresh
                    if target_det.get('kpts') is not None:
                        target_goal_pose = self._process_person_tracking(target_det['kpts'], target_det['kpts_conf'])
                        if target_goal_pose is None and self.use_wavenet:
                            target_goal_pose = self._process_person_tracking_from_box(target_det['box'])
                    else:
                        target_goal_pose = self._process_person_tracking_from_box(target_det['box'])
                else:
                    self.gesture_buffer.append(False)
                    self.gesture_active = False

                if not self.gesture_active:
                    self.target_pose_history.clear()

                # 3. Handle Navigation & Close-Range Standing Triggers (dispatched to ROS thread)
                cur_time = time.time()
                with self._state_lock:
                    if self.navigation_status == "FAILED" and (cur_time - self.last_goal_failed_time) > 5.0:
                        self.navigation_status = "IDLE"
                    gen_status = self.general_status
                    nav_status = self.navigation_status
                    last_sent = self.last_goal_sent_time

                if self.gesture_active and target_goal_pose is not None:
                    self.standing_start_time = None
                    self.standing_elapsed = 0.0
                    if gen_status in ["IDLE", "SERVE"] and nav_status in ["IDLE", "ARRIVED"]:
                        if (cur_time - last_sent) > self.goal_cooldown_sec:
                            if target_goal_pose == "ALREADY_THERE":
                                self.get_logger().info("Robot is already at target safety distance. Transitioning to SERVE state.")
                                self._ros_cmd_queue.put(('SET_SERVE', None))
                            elif isinstance(target_goal_pose, PoseStamped):
                                self.get_logger().info(
                                    f"Gesture triggered! Dispatching navigation goal towards person (state: {gen_status})..."
                                )
                                self._ros_cmd_queue.put(('SEND_PERSON_GOAL', target_goal_pose))
                    else:
                        if not hasattr(self, '_last_gesture_block_log') or (cur_time - self._last_gesture_block_log) > 3.0:
                            self._last_gesture_block_log = cur_time
                            self.get_logger().warn(
                                f"Hand-wave gesture detected, but ignored because robot is busy in state: general_status='{gen_status}', nav_status='{nav_status}'."
                            )
                elif self._update_standing_trigger(detections, raw_waving, cur_time):
                    self.get_logger().info(
                        f"Person standing in front (lidar={self.front_lidar_dist:.2f}m <= {self.standing_max_lidar_dist:.2f}m) "
                        f"for {self.standing_duration:.1f}s! Triggering Web SERVE..."
                    )
                    self._ros_cmd_queue.put(('SET_SERVE', None))

                # 4. Publish Snapshot for Render Worker
                inf_time_ms = (time.perf_counter() - t0) * 1000.0
                inst_fps = 1000.0 / max(inf_time_ms, 1e-3)
                ema_ai_fps = inst_fps if ema_ai_fps == 0.0 else (0.9 * ema_ai_fps + 0.1 * inst_fps)
                self.fps = ema_ai_fps

                with self._state_lock:
                    self._latest_ai_state = {
                        'detections': detections,
                        'valid_hands': valid_hands_px,
                        'rejected_hands': rejected_hands_px,
                        'target_idx': target_idx,
                        'raw_waving': raw_waving,
                        'gesture_active': self.gesture_active,
                        'frame_corrupted': frame_corrupted,
                        'inf_time_ms': inf_time_ms,
                        'ai_fps': ema_ai_fps,
                        'fused_distance': self.fused_distance,
                        'tracker_mode': self.tracker_mode,
                        'standing_elapsed': self.standing_elapsed,
                        'front_lidar_dist': self.front_lidar_dist,
                        'ram_mb': _get_memory_mb(),
                    }
            except Exception as exc:
                self.get_logger().error(f"AI inference worker error: {exc}", throttle_duration_sec=5.0)

    def _render_worker(self):
        """Renders overlays and publishes /yolov11_pose/debug_image ONLY when subscribed."""
        frame_interval = 1.0 / max(1.0, self.target_ui_fps)
        ema_ui_fps = self.target_ui_fps
        last_rendered_seq = -1

        while not self._stop_event.is_set():
            try:
                has_ros_subs = self.publisher.get_subscription_count() > 0
            except Exception:
                has_ros_subs = False
            with self._frame_cond:
                if not has_ros_subs:
                    self._frame_cond.wait(timeout=0.5)
                    continue

                if self._latest_msg is None or self._latest_msg_seq == last_rendered_seq:
                    self._frame_cond.wait(timeout=frame_interval)
                    continue

                msg = self._latest_msg
                msg_seq = self._latest_msg_seq

            t_start = time.perf_counter()
            try:
                raw_frame, header = self._get_decoded_frame(msg_seq, msg)
                if raw_frame is None:
                    continue
                last_rendered_seq = msg_seq

                with self._state_lock:
                    ai_state = self._latest_ai_state.copy()
                    gen_status = self.general_status
                    nav_status = self.navigation_status

                detections = ai_state['detections']
                valid_hands = ai_state.get('valid_hands', [])
                rejected_hands = ai_state.get('rejected_hands', [])
                target_idx = ai_state['target_idx']
                raw_waving = ai_state['raw_waving']

                for hx1, hy1, hx2, hy2 in rejected_hands:
                    cv2.rectangle(raw_frame, (hx1, hy1), (hx2, hy2), (120, 120, 120), 1)
                for (hx1, hy1, hx2, hy2), owner_tid in valid_hands:
                    cv2.rectangle(raw_frame, (hx1, hy1), (hx2, hy2), (0, 255, 120), 2)
                    cv2.putText(
                        raw_frame, f"H->P{owner_tid}",
                        (hx1, max(16, hy1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 120), 1,
                    )

                for idx, det in enumerate(detections):
                    is_selected_waving = (idx == target_idx) and raw_waving
                    is_det_waving = bool(det.get('waving', is_selected_waving))
                    box_color = COLOR_EMERALD if (is_selected_waving or is_det_waving) else COLOR_AMBER
                    if 'tid' in det:
                        if is_det_waving and det.get('gesture'):
                            label_prefix = f"ID {det['tid']} {det['gesture']}"
                        elif is_det_waving:
                            label_prefix = f"ID {det['tid']} WAVE[S{det.get('stage', 1)}]"
                        else:
                            label_prefix = f"ID {det['tid']}"
                    else:
                        label_prefix = "Target (Waving)" if is_selected_waving else "Person"
                    self._draw_detection_box(raw_frame, det['box'], det['score'], color=box_color, label_prefix=label_prefix)
                    if det.get('kpts') is not None and det.get('kpts_conf') is not None:
                        skel_conf = 0.2 if self.use_wavenet else self.kp_conf_threshold
                        self._draw_skeleton(raw_frame, det['kpts'], det['kpts_conf'], conf_threshold=skel_conf)

                self.ui_fps = ema_ui_fps
                self._draw_hud(
                    raw_frame,
                    ai_state['inf_time_ms'],
                    len(detections),
                    ai_state=ai_state,
                    gen_status=gen_status,
                    nav_status=nav_status,
                )

                pub_msg = self.bridge.cv2_to_imgmsg(raw_frame, encoding='bgr8')
                if header is not None:
                    pub_msg.header = header
                self.publisher.publish(pub_msg)
            except Exception as exc:
                self.get_logger().error(f"Debug image rendering/publishing failed: {exc}", throttle_duration_sec=5.0)
                continue

            elapsed = time.perf_counter() - t_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

            total_dt = time.perf_counter() - t_start
            inst_ui_fps = 1.0 / max(total_dt, 1e-4)
            ema_ui_fps = 0.9 * ema_ui_fps + 0.1 * inst_ui_fps

    # ==========================================================================
    # Inference & Letterbox Pre/Post-Processing Helpers
    # ==========================================================================
    @staticmethod
    def _letterbox(img, new_shape=(320, 320), color=(114, 114, 114)):
        """Resizes keeping aspect ratio with Ultralytics gray padding (114, 114, 114)."""
        shape = img.shape[:2]  # (height, width)
        ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

        new_unpad = (int(round(shape[1] * ratio)), int(round(shape[0] * ratio)))  # (w, h)
        dw = (new_shape[1] - new_unpad[0]) / 2.0
        dh = (new_shape[0] - new_unpad[1]) / 2.0

        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return img, ratio, (dw, dh)

    def _run_ncnn_inference(self, cv_img, orig_w, orig_h):
        """Runs ARM NEON-accelerated NCNN model inference with letterbox preprocessing."""
        img_lb, ratio, pad = self._letterbox(cv_img, new_shape=(self.onnx_input_size, self.onnx_input_size))
        lb_h, lb_w = img_lb.shape[:2]
        mat_in = ncnn.Mat.from_pixels(
            img_lb,
            ncnn.Mat.PixelType.PIXEL_BGR2RGB,
            lb_w,
            lb_h,
        )
        mat_in.substract_mean_normalize([], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])
        ex = self.ncnn_net.create_extractor()
        ex.input('in0', mat_in)
        _, mat_out = ex.extract('out0')
        predictions = np.array(mat_out).T
        return self._postprocess_yolo_pose(predictions, orig_w, orig_h, ratio=ratio, pad=pad)

    def _run_onnx_inference(self, cv_img, orig_w, orig_h):
        """Runs ONNX model inference with letterbox preprocessing."""
        img_lb, ratio, pad = self._letterbox(cv_img, new_shape=(self.onnx_input_size, self.onnx_input_size))
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_norm = np.transpose(img_rgb, (2, 0, 1))[np.newaxis, ...]

        outputs = self.session.run(None, {self.input_name: img_norm})[0]
        predictions = np.squeeze(outputs).T
        return self._postprocess_yolo_pose(predictions, orig_w, orig_h, ratio=ratio, pad=pad)

    def _postprocess_yolo_pose(self, predictions, orig_w, orig_h, ratio=None, pad=(0.0, 0.0)):
        """Shared YOLO11-pose NMS and inverse-letterbox keypoint mapping for NCNN and ONNX."""
        scores = predictions[:, 4]
        mask = scores > self.conf_threshold
        predictions = predictions[mask]
        scores = scores[mask]

        detections = []
        if len(predictions) == 0:
            return detections

        boxes_xywh = predictions[:, :4].copy()
        boxes_xywh[:, 0] -= boxes_xywh[:, 2] / 2.0
        boxes_xywh[:, 1] -= boxes_xywh[:, 3] / 2.0

        indices = cv2.dnn.NMSBoxes(
            bboxes=boxes_xywh.tolist(),
            scores=scores.tolist(),
            score_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
        )
        if len(indices) == 0:
            return detections

        indices = np.array(indices).flatten()
        dw, dh = pad

        if ratio is not None:
            x_scale = 1.0 / ratio
            y_scale = 1.0 / ratio
        else:
            x_scale = orig_w / float(self.onnx_input_size)
            y_scale = orig_h / float(self.onnx_input_size)

        for idx in indices:
            row = predictions[idx]
            x, y, w_b, h_b = boxes_xywh[idx]
            x1 = int(np.clip((x - dw) * x_scale, 0, orig_w))
            y1 = int(np.clip((y - dh) * y_scale, 0, orig_h))
            x2 = int(np.clip(((x + w_b) - dw) * x_scale, 0, orig_w))
            y2 = int(np.clip(((y + h_b) - dh) * y_scale, 0, orig_h))

            kp = row[5:].reshape(17, 3).copy()
            kp[:, 0] = np.clip((kp[:, 0] - dw) * x_scale, 0, orig_w)
            kp[:, 1] = np.clip((kp[:, 1] - dh) * y_scale, 0, orig_h)

            detections.append({
                'box': (x1, y1, x2, y2),
                'score': float(scores[idx]),
                'kpts': kp[:, :2],
                'kpts_conf': kp[:, 2],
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
    # Visualization Helpers (ROI-only blending, zero full-frame copies)
    # ==========================================================================
    def _draw_detection_box(self, img, box, score, color=COLOR_AMBER, label_prefix="Person"):
        """Draws tech-style corner brackets, ROI translucent tint, and clamped label pill."""
        h_img, w_img = img.shape[:2]
        x1 = max(0, min(int(box[0]), w_img - 1))
        y1 = max(0, min(int(box[1]), h_img - 1))
        x2 = max(x1 + 1, min(int(box[2]), w_img))
        y2 = max(y1 + 1, min(int(box[3]), h_img))

        box_w, box_h = x2 - x1, y2 - y1
        bracket_len = int(min(box_w, box_h) * 0.15)

        roi = img[y1:y2, x1:x2]
        tint = np.full(roi.shape, color, dtype=np.uint8)
        cv2.addWeighted(tint, 0.12, roi, 0.88, 0, roi)

        cv2.line(img, (x1, y1), (x1 + bracket_len, y1), color, 2)
        cv2.line(img, (x1, y1), (x1, y1 + bracket_len), color, 2)
        cv2.line(img, (x2, y1), (x2 - bracket_len, y1), color, 2)
        cv2.line(img, (x2, y1), (x2, y1 + bracket_len), color, 2)
        cv2.line(img, (x1, y2), (x1 + bracket_len, y2), color, 2)
        cv2.line(img, (x1, y2), (x1, y2 - bracket_len), color, 2)
        cv2.line(img, (x2, y2), (x2 - bracket_len, y2), color, 2)
        cv2.line(img, (x2, y2), (x2, y2 - bracket_len), color, 2)

        label = f"{label_prefix}: {score:.2f}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        tag_y1 = max(0, y1 - lh - 8)
        tag_x2 = min(w_img, x1 + lw + 12)
        cv2.rectangle(img, (x1, tag_y1), (tag_x2, tag_y1 + lh + 8), color, -1)
        cv2.putText(img, label, (x1 + 6, tag_y1 + lh + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)

    def _draw_skeleton(self, img, kpts, kpts_conf, conf_threshold=None):
        """Draws body joints and skeleton connections."""
        thr = self.kp_conf_threshold if conf_threshold is None else conf_threshold
        for pt1_idx, pt2_idx in SKELETON_CONNECTIONS:
            if pt1_idx < len(kpts) and pt2_idx < len(kpts):
                if kpts_conf[pt1_idx] > thr and kpts_conf[pt2_idx] > thr:
                    x1_k, y1_k = kpts[pt1_idx].astype(int)
                    x2_k, y2_k = kpts[pt2_idx].astype(int)
                    cv2.line(img, (x1_k, y1_k), (x2_k, y2_k), COLOR_NEON_BLUE, 2, cv2.LINE_AA)

        for pt_idx in range(len(kpts)):
            if kpts_conf[pt_idx] > thr:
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

        if l_sh_conf <= self.kp_conf_threshold and r_sh_conf <= self.kp_conf_threshold:
            return False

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

        head_kp_indices = [0, 1, 2, 3, 4]
        valid_head_y = [
            kpts[idx, 1] for idx in head_kp_indices
            if idx < len(kpts_conf) and kpts_conf[idx] > self.kp_conf_threshold and (kpts[idx, 0] > 1e-3 or kpts[idx, 1] > 1e-3)
        ]
        valid_head_x = [
            kpts[idx, 0] for idx in head_kp_indices
            if idx < len(kpts_conf) and kpts_conf[idx] > self.kp_conf_threshold and (kpts[idx, 0] > 1e-3 or kpts[idx, 1] > 1e-3)
        ]

        if valid_head_x:
            head_center_x = float(np.mean(valid_head_x))

        head_top_y = (
            min(valid_head_y) - 0.15 * shoulder_dist
            if valid_head_y
            else shoulder_avg_y - 0.65 * shoulder_dist
        )

        head_margin = getattr(self, 'arm_raise_head_margin', 0.15)
        elbow_margin = getattr(self, 'arm_raise_elbow_margin', 0.20)

        # Reject 2 hands clutching/holding head ("ôm đầu")
        if l_wr_conf > self.kp_conf_threshold and r_wr_conf > self.kp_conf_threshold:
            l_near_head = (
                abs(kpts[9, 0] - head_center_x) < 0.75 * shoulder_dist
                and kpts[9, 1] < shoulder_avg_y + 0.2 * shoulder_dist
            )
            r_near_head = (
                abs(kpts[10, 0] - head_center_x) < 0.75 * shoulder_dist
                and kpts[10, 1] < shoulder_avg_y + 0.2 * shoulder_dist
            )
            if l_near_head and r_near_head:
                return False

        def _check_arm(wrist_idx, elbow_idx, shoulder_idx, wr_conf, el_conf, sh_conf):
            if wr_conf <= self.kp_conf_threshold or sh_conf <= self.kp_conf_threshold:
                return False
            wrist_x, wrist_y = kpts[wrist_idx, 0], kpts[wrist_idx, 1]
            shoulder_y = kpts[shoulder_idx, 1]

            if wrist_y >= (head_top_y - head_margin * shoulder_dist):
                return False
            if wrist_y >= (shoulder_y - 0.60 * shoulder_dist):
                return False
            if el_conf > self.kp_conf_threshold:
                if wrist_y >= (kpts[elbow_idx, 1] - elbow_margin * shoulder_dist):
                    return False

            if (
                abs(wrist_x - head_center_x) < 0.35 * shoulder_dist
                and wrist_y > (head_top_y - 0.35 * shoulder_dist)
            ):
                return False
            return True

        left_raised = _check_arm(9, 7, 5, l_wr_conf, l_el_conf, l_sh_conf)
        right_raised = _check_arm(10, 8, 6, r_wr_conf, r_el_conf, r_sh_conf)
        return left_raised or right_raised

    def _select_target_person(self, detections):
        """
        Smart Multi-Person Selection:
        Scans all detected persons, identifies candidates waving,
        and selects the candidate closest to the camera frame center (c_x).
        """
        waving_candidates = []
        for idx, det in enumerate(detections):
            if 'waving' in det:
                is_waving = bool(det['waving'])
            elif det.get('kpts') is not None and det.get('kpts_conf') is not None:
                is_waving = self._is_arm_raised(det['kpts'], det['kpts_conf'])
            else:
                is_waving = False

            if is_waving:
                box = det['box']
                center_x = (box[0] + box[2]) / 2.0
                dist_to_center = abs(center_x - self.c_x)
                waving_candidates.append((dist_to_center, idx, det))

        if waving_candidates:
            waving_candidates.sort(key=lambda item: item[0])
            return waving_candidates[0][1], waving_candidates[0][2], True

        return 0, detections[0], False

    def _check_front_lidar_presence(self):
        """Checks 45-deg front cone on /scan for a person-sized cluster <= standing_max_lidar_dist_m."""
        with self._state_lock:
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

        with self._state_lock:
            gen_status = self.general_status
            nav_status = self.navigation_status

        if gen_status != "IDLE" or nav_status != "IDLE" or raw_waving:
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

    def _get_intrinsics(self):
        lock = getattr(self, '_undistort_lock', None)
        if lock is not None:
            with lock:
                return self.f_x, self.f_y, self.c_x, self.c_y
        return self.f_x, self.f_y, self.c_x, self.c_y

    def _get_latest_scan(self):
        lock = getattr(self, '_state_lock', None)
        if lock is not None:
            with lock:
                return self.latest_scan
        return getattr(self, 'latest_scan', None)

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

        f_x, f_y, c_x, c_y = self._get_intrinsics()

        Z_est = (self.person_shoulder_width * f_x) / d_pixel
        Z_est = float(np.clip(Z_est, 0.8, 8.0))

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

        d_lidar = self._fuse_lidar_distance(body_center_u, body_center_v, Z_est)
        return self._project_and_smooth_target(body_center_u, body_center_v, d_lidar)

    def _process_person_tracking_from_box(self, box):
        """Estimates distance from person bbox width, fuses LiDAR range, and projects Nav2 target pose."""
        box_w = float(box[2] - box[0])
        box_h = float(box[3] - box[1])
        if box_w <= 5.0 or box_h <= 10.0:
            return None

        f_x, f_y, c_x, c_y = self._get_intrinsics()
        Z_est = float(np.clip((self.person_avg_width * f_x) / box_w, 0.8, 8.0))
        body_center_u = (float(box[0]) + float(box[2])) * 0.5
        body_center_v = float(box[1]) + 0.35 * box_h

        d_lidar = self._fuse_lidar_distance(body_center_u, body_center_v, Z_est)
        return self._project_and_smooth_target(body_center_u, body_center_v, d_lidar)

    def _project_and_smooth_target(self, body_center_u, body_center_v, d_lidar):
        """Projects fused 3D target point to map frame, smooths history, and builds safety goal pose."""
        f_x, f_y, c_x, c_y = self._get_intrinsics()
        self.fused_distance = d_lidar

        Z_cam = d_lidar
        X_cam = Z_cam * (body_center_u - c_x) / f_x
        Y_cam = Z_cam * (body_center_v - c_y) / f_y

        target_coords = self._transform_camera_to_map(X_cam, Y_cam, Z_cam)
        if target_coords is None:
            return None

        self.target_pose_history.append(target_coords)
        avg_x = float(np.mean([pt[0] for pt in self.target_pose_history]))
        avg_y = float(np.mean([pt[1] for pt in self.target_pose_history]))

        return self._generate_safety_goal_pose(avg_x, avg_y)

    def _fuse_lidar_distance(self, shoulder_center_u, shoulder_center_v, Z_est):
        """
        Ray-casting LiDAR fusion with Smart Hybrid Window Gating.
        Projects sight vector (u, v) from camera to laser frame via TF2 to get true LiDAR azimuth,
        then filters LiDAR points within depth window [0.6*Z_est, 1.5*Z_est] to reject low obstacles.
        """
        self.tracker_mode = "Mono Est"
        scan = self._get_latest_scan()
        if scan is None:
            return Z_est

        f_x, f_y, c_x, c_y = self._get_intrinsics()

        x_cam = (shoulder_center_u - c_x) / f_x
        y_cam = (shoulder_center_v - c_y) / f_y
        z_cam = 1.0

        p_cam = PointStamped()
        p_cam.header.frame_id = self.camera_frame_id
        p_cam.header.stamp = rclpy.time.Time().to_msg()
        p_cam.point.x = x_cam
        p_cam.point.y = y_cam
        p_cam.point.z = z_cam

        theta_laser = None
        try:
            if self.tf_buffer.can_transform(self.laser_frame_id, self.camera_frame_id, rclpy.time.Time()):
                p_laser = self.tf_buffer.transform(p_cam, self.laser_frame_id)
                theta_laser = np.arctan2(p_laser.point.y, p_laser.point.x)
        except Exception as tf_ex:
            self.get_logger().warn(f"Sight ray TF transform camera->laser failed: {tf_ex}")

        if theta_laser is None:
            theta_cam = np.arctan2(shoulder_center_u - c_x, f_x)
            theta_laser = -theta_cam + self.camera_laser_yaw_offset

        z_min_window = max(0.4, Z_est * 0.6)
        z_max_window = min(12.0, Z_est * 1.5 + 0.5)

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

        if valid_ranges:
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

        try:
            if self.tf_buffer.can_transform(self.map_frame_id, self.camera_frame_id, rclpy.time.Time()):
                point_map = self.tf_buffer.transform(point_cam, self.map_frame_id)
                return (point_map.point.x, point_map.point.y)
        except Exception as ex:
            self.get_logger().warn(f"Direct camera-to-map transform failed: {ex}")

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
    # HUD & Shutdown
    # ==========================================================================
    def _draw_hud(self, img, inf_time_ms, num_persons, ai_state=None, gen_status=None, nav_status=None):
        """Renders compact HUD telemetry overlay panel using ROI-only blending."""
        h_img, w_img = img.shape[:2]
        hud_x, hud_y = 10, 10
        hud_w = min(255, max(1, w_img - hud_x))
        hud_h = min(198, max(1, h_img - hud_y))

        roi = img[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w]
        bg = np.full(roi.shape, COLOR_DARK_GRAY, dtype=np.uint8)
        cv2.addWeighted(bg, 0.65, roi, 0.35, 0, roi)

        cv2.rectangle(img, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), COLOR_EMERALD, 1, cv2.LINE_AA)
        if self.use_wavenet:
            hud_title = "WAVENET SENSOR FUSION"
        elif self.use_yolox_cnn:
            hud_title = "YOLOX+CNN SENSOR FUSION"
        else:
            hud_title = "YOLOv11 SENSOR FUSION"
        cv2.putText(img, hud_title, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_EMERALD, 1, cv2.LINE_AA)
        cv2.line(img, (20, 38), (hud_x + hud_w - 10, 38), COLOR_EMERALD, 1)

        if self.use_wavenet:
            runtime_tag = getattr(self, 'wavenet_runtime', 'LiteRT')
            backend_name = f"WaveNet {runtime_tag} ({self.wavenet_input_size}px-{self.wavenet_threads}T)"
        elif self.use_yolox_cnn:
            backend_name = f"YOLOX+1DCNN NCNN ({self.onnx_threads}T)"
        elif self.use_ncnn:
            backend_name = f"NCNN (FP16-{self.onnx_threads}T)"
        elif self.use_onnx:
            backend_name = f"ONNX (CPU-{self.onnx_threads}T)"
        else:
            backend_name = "PyTorch (CPU)"

        ai_fps = ai_state['ai_fps'] if ai_state else self.fps
        fused_dist = ai_state['fused_distance'] if ai_state else self.fused_distance
        tracker_mode = ai_state['tracker_mode'] if ai_state else self.tracker_mode
        gesture_active = ai_state['gesture_active'] if ai_state else self.gesture_active
        standing_elapsed = ai_state['standing_elapsed'] if ai_state else self.standing_elapsed
        front_lidar_dist = ai_state['front_lidar_dist'] if ai_state else self.front_lidar_dist
        ram_mb = ai_state['ram_mb'] if ai_state else 0.0
        gen_status = gen_status if gen_status is not None else self.general_status
        nav_status = nav_status if nav_status is not None else self.navigation_status

        cv2.putText(img, f"Engine: {backend_name}", (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, f"AI: {ai_fps:.1f} FPS ({inf_time_ms:.0f} ms) | UI: {self.ui_fps:.1f}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.38, COLOR_WHITE, 1, cv2.LINE_AA)
        cv2.putText(img, f"RAM: {ram_mb:.1f} MB", (20, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1, cv2.LINE_AA)

        dist_str = f"Range: {fused_dist:.2f} m ({tracker_mode})" if num_persons > 0 else "Range: N/A"
        cv2.putText(img, dist_str, (20, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1, cv2.LINE_AA)

        gest_color = COLOR_EMERALD if gesture_active else COLOR_WHITE
        if ai_state and ai_state.get('frame_corrupted'):
            gest_str = "CAM ERROR: FLAT/GREEN FEED"
            gest_color = COLOR_CRIMSON
        elif standing_elapsed > 0.0 and front_lidar_dist is not None:
            gest_str = f"Close: {front_lidar_dist:.2f}m ({standing_elapsed:.1f}/{self.standing_duration:.1f}s)"
            gest_color = COLOR_AMBER
        else:
            gest_str = "Gesture: TRIGGERED" if gesture_active else "Gesture: WAITING"
        cv2.putText(img, gest_str, (20, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.4, gest_color, 1, cv2.LINE_AA)

        status_color = COLOR_EMERALD if gen_status in ["SERVE", "IDLE"] else COLOR_AMBER
        cv2.putText(img, f"Robot State: {gen_status}", (20, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.4, status_color, 1, cv2.LINE_AA)

        nav_color = COLOR_EMERALD if nav_status in ["ARRIVED", "EXECUTING"] else (
            COLOR_CRIMSON if nav_status == "FAILED" else COLOR_WHITE
        )
        cv2.putText(img, f"Nav Status: {nav_status}", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.4, nav_color, 1, cv2.LINE_AA)
        cv2.putText(img, f"Detections: {num_persons}", (20, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1, cv2.LINE_AA)

    def destroy_node(self):
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()

        for attr in ('_ai_thread', '_render_thread'):
            thread = getattr(self, attr, None)
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)

        super().destroy_node()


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
