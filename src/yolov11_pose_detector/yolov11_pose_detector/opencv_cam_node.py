from __future__ import annotations

import glob
import os
import subprocess

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


def _is_usb_capture_cam(dev: str) -> bool:
    """Return True only for a real USB V4L2 video capture camera."""
    if not dev or not os.path.exists(dev):
        return False

    try:
        out = subprocess.check_output(
            ['udevadm', 'info', '-q', 'property', '-n', dev],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except Exception:
        out = ''

    if out.strip():
        props = {}
        for line in out.splitlines():
            if '=' in line:
                key, value = line.split('=', 1)
                props[key.strip()] = value.strip()
        return (
            props.get('ID_BUS') == 'usb'
            and ':capture:' in props.get('ID_V4L_CAPABILITIES', '')
        )

    base = os.path.basename(os.path.realpath(dev) if os.path.islink(dev) else dev)
    sys_dev = f'/sys/class/video4linux/{base}/device'
    sys_real = os.path.realpath(sys_dev)
    if sys_real == sys_dev or 'usb' not in sys_real.lower():
        return False

    try:
        v4l_out = subprocess.check_output(
            ['v4l2-ctl', '--device', dev, '--all'],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        )
    except Exception:
        return False

    return (
        'Video Capture' in v4l_out
        and 'Video Memory-to-Memory' not in v4l_out
        and 'Metadata Capture' not in v4l_out
    )


def resolve_camera_device(configured_dev: str) -> str:
    """Resolve configured camera device, auto-discovering USB capture cams when needed."""
    if configured_dev in ('auto', '', '/dev/video0') and not _is_usb_capture_cam(configured_dev):
        if _is_usb_capture_cam('/dev/my_camera') or (
            os.path.islink('/dev/my_camera')
            and _is_usb_capture_cam(os.path.realpath('/dev/my_camera'))
        ):
            return '/dev/my_camera'

        for dev in sorted(glob.glob('/dev/v4l/by-id/*-index0')):
            real_dev = os.path.realpath(dev)
            if _is_usb_capture_cam(real_dev):
                return dev

        for dev in sorted(glob.glob('/dev/video*')):
            if _is_usb_capture_cam(dev):
                return dev

        return configured_dev or '/dev/video0'

    return configured_dev


def is_flat_frame(frame, std_threshold: float = 1.0) -> tuple[bool, float]:
    """Detect flat/corrupted frames (e.g. solid green/blank canvas) via per-channel spatial std."""
    if frame is None or getattr(frame, 'size', 0) == 0:
        return (True, 0.0)
    sample = frame[::16, ::16]
    val = float(sample.std(axis=(0, 1)).max()) if sample.ndim == 3 else float(sample.std())
    return (val < float(std_threshold), val)


class OpenCVCamNode(Node):
    def __init__(self):
        super().__init__('usb_cam')
        self.declare_parameter('video_device', '/dev/video0')
        self.declare_parameter('image_width', 640)
        self.declare_parameter('image_height', 480)
        self.declare_parameter('framerate', 15.0)
        self.declare_parameter('camera_frame_id', 'camera_color_optical_frame')
        self.declare_parameter('pixel_format', 'MJPG')
        self.declare_parameter('warmup_frames', 8)
        self.declare_parameter('flat_std_threshold', 1.0)
        self.declare_parameter('flat_frame_max_streak', 15)

        self._configured_device = str(self.get_parameter('video_device').value)
        self.device_path = resolve_camera_device(self._configured_device)
        self.width = int(self.get_parameter('image_width').value)
        self.height = int(self.get_parameter('image_height').value)
        self.fps = float(self.get_parameter('framerate').value)
        self.frame_id = str(self.get_parameter('camera_frame_id').value)
        self.pixel_format = str(self.get_parameter('pixel_format').value)
        self.warmup_frames = int(self.get_parameter('warmup_frames').value)
        self.flat_std_threshold = float(self.get_parameter('flat_std_threshold').value)
        self.flat_frame_max_streak = int(self.get_parameter('flat_frame_max_streak').value)
        self._bad_streak = 0
        self.cap = None

        self._open_camera()

        self.publisher = self.create_publisher(Image, '/image_raw', 10)
        self.bridge = CvBridge()
        timer_period = 1.0 / max(1.0, self.fps)
        self.timer = self.create_timer(timer_period, self.timer_callback)
        self.get_logger().info("OpenCV Camera Publisher Node started successfully!")

    def _open_camera(self) -> bool:
        self.get_logger().info(
            f"Opening OpenCV V4L2 camera device: {self.device_path} "
            f"(configured={self._configured_device}) at "
            f"{self.width}x{self.height} @ {self.fps:.1f} FPS ({self.pixel_format})"
        )
        cap = cv2.VideoCapture(self.device_path, cv2.CAP_V4L2)
        if not cap.isOpened():
            self.get_logger().error(
                f"Failed to open V4L2 camera device: {self.device_path} "
                f"(configured={self._configured_device})"
            )
            cap.release()
            self.cap = None
            return False

        self.cap = cap
        fmt = self.pixel_format.upper()
        if fmt == 'MJPG':
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        elif len(fmt) == 4:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fmt))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        for _ in range(max(0, self.warmup_frames)):
            self.cap.read()

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        fourcc_int = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_str = ''.join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))
        self.get_logger().info(
            f"Negotiated V4L2 camera {self.device_path}: "
            f"{actual_w}x{actual_h} @ {actual_fps:.1f} FPS, FOURCC={fourcc_str!r}"
        )
        return True

    def _reopen_camera(self, reason: str) -> bool:
        self.get_logger().error(
            f"Reopening V4L2 camera ({self.device_path}): {reason}"
        )
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.device_path = resolve_camera_device(self._configured_device)
        ok = self._open_camera()
        self._bad_streak = 0
        return ok

    def timer_callback(self):
        if self.cap is None or not self.cap.isOpened():
            self._bad_streak += 1
            if self._bad_streak >= self.flat_frame_max_streak:
                self._reopen_camera("camera not opened")
            return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            self._bad_streak += 1
            self.get_logger().warn(
                "Failed to capture frame from camera device.",
                throttle_duration_sec=5.0,
            )
            if self._bad_streak >= self.flat_frame_max_streak:
                self._reopen_camera("read failed")
            return

        flat, std_val = is_flat_frame(frame, self.flat_std_threshold)
        if flat:
            self._bad_streak += 1
            if self._bad_streak >= self.flat_frame_max_streak:
                mean_bgr = frame[::16, ::16].mean(axis=(0, 1)).round(1).tolist()
                self._reopen_camera(
                    f"flat/corrupted frame streak ({self._bad_streak}) "
                    f"mean_BGR={mean_bgr} std={std_val:.2f}"
                )
                return
            if self._bad_streak >= 3:
                self.get_logger().warn(
                    f"Dropping flat/corrupted frame (streak={self._bad_streak}, "
                    f"std={std_val:.2f} < {self.flat_std_threshold:.2f}).",
                    throttle_duration_sec=5.0,
                )
                return
        else:
            self._bad_streak = 0

        msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        self.publisher.publish(msg)

    def destroy_node(self):
        if getattr(self, 'cap', None) is not None and self.cap.isOpened():
            self.cap.release()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = OpenCVCamNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
