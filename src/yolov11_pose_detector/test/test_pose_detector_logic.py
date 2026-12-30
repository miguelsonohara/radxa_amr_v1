import threading
import cv2
import pytest
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from yolov11_pose_detector.pose_detector_node import YoloV11PoseDetectorNode
from yolov11_pose_detector.yolox_wave_engine import (
    CrowdPersonWaveTracker,
    Wave1DCNNNumpy,
    resolve_model_file,
)


class MockPoseDetectorNode(YoloV11PoseDetectorNode):
    """Subclass of YoloV11PoseDetectorNode overriding ROS 2 init for pure unit testing."""
    def __init__(self):
        self.c_x = 320.0
        self.c_y = 240.0
        self.f_x = 550.0
        self.f_y = 550.0
        self.kp_conf_threshold = 0.5
        self.person_shoulder_width = 0.38
        self.person_avg_width = 0.48
        self.safety_distance = 1.4
        self.camera_laser_yaw_offset = 0.0
        self.arm_raise_head_margin = 0.15
        self.arm_raise_elbow_margin = 0.20
        self.conf_threshold = 0.4
        self.nms_threshold = 0.45
        self.onnx_input_size = 320
        self._undistort_lock = threading.Lock()
        self.bridge = CvBridge()


@pytest.fixture
def node():
    return MockPoseDetectorNode()


def test_is_arm_raised_left_arm_high_raise(node):
    """Verifies left arm raised detection when wrist is significantly above head top, elbow, and shoulder."""
    kpts = np.zeros((17, 2), dtype=np.float32)
    kpts_conf = np.ones(17, dtype=np.float32)

    # Nose (0): y=100. Shoulders (5, 6): dx=200 -> shoulder_dist=200. Head top y=100-30=70.
    kpts[0] = [300.0, 100.0]
    kpts[5] = [200.0, 200.0]  # L_Shoulder
    kpts[6] = [400.0, 200.0]  # R_Shoulder

    # L_Elbow (7): y=80, L_Wrist (9): y=20 (high up in air, x=150 away from head center)
    kpts[7] = [180.0, 80.0]
    kpts[9] = [150.0, 20.0]

    # Right arm down
    kpts[8] = [420.0, 250.0]
    kpts[10] = [420.0, 300.0]

    assert node._is_arm_raised(kpts, kpts_conf) is True


def test_is_arm_raised_head_clutch_rejected(node):
    """Verifies False return when person holds head with 2 hands ('ôm đầu')."""
    kpts = np.zeros((17, 2), dtype=np.float32)
    kpts_conf = np.ones(17, dtype=np.float32)

    # Shoulders at y=200, Nose at y=100 -> head_center_x=300, shoulder_dist=200
    kpts[0] = [300.0, 100.0]
    kpts[5] = [200.0, 200.0]
    kpts[6] = [400.0, 200.0]

    # Both wrists touching/clutching near head level (y=90, x near 300)
    kpts[7] = [220.0, 120.0]
    kpts[9] = [280.0, 90.0]  # L_Wrist near head

    kpts[8] = [380.0, 120.0]
    kpts[10] = [320.0, 90.0]  # R_Wrist near head

    assert node._is_arm_raised(kpts, kpts_conf) is False


def test_is_arm_raised_slightly_above_head_rejected(node):
    """Verifies False return when hand is only slightly above head or resting near head level."""
    kpts = np.zeros((17, 2), dtype=np.float32)
    kpts_conf = np.ones(17, dtype=np.float32)

    kpts[0] = [300.0, 100.0]
    kpts[5] = [200.0, 200.0]  # shoulder_dist = 200, head top y ~ 70
    kpts[6] = [400.0, 200.0]

    # L_Wrist at y=65 (only slightly above head top y=70, margin threshold requires y < 70 - 30 = 40)
    kpts[7] = [180.0, 110.0]
    kpts[9] = [180.0, 65.0]

    kpts[8] = [420.0, 250.0]
    kpts[10] = [420.0, 300.0]

    assert node._is_arm_raised(kpts, kpts_conf) is False


def test_is_arm_raised_both_down(node):
    """Verifies return False when both arms are below shoulders."""
    kpts = np.zeros((17, 2), dtype=np.float32)
    kpts_conf = np.ones(17, dtype=np.float32)

    kpts[0] = [300.0, 100.0]
    kpts[5] = [200.0, 200.0]
    kpts[7] = [200.0, 250.0]
    kpts[9] = [200.0, 300.0]
    kpts[6] = [400.0, 200.0]
    kpts[8] = [400.0, 250.0]
    kpts[10] = [400.0, 300.0]

    assert node._is_arm_raised(kpts, kpts_conf) is False


def test_select_target_person_multi_person(node):
    """Verifies Smart Multi-Person Selection picks the candidate waving arm."""
    kpts_waving = np.zeros((17, 2), dtype=np.float32)
    kpts_waving[0] = [310.0, 100.0]
    kpts_waving[5] = [210.0, 200.0]
    kpts_waving[6] = [410.0, 200.0]
    kpts_waving[7] = [180.0, 80.0]
    kpts_waving[9] = [150.0, 20.0]

    kpts_bystander = np.zeros((17, 2), dtype=np.float32)
    kpts_bystander[0] = [100.0, 100.0]
    kpts_bystander[5] = [50.0, 200.0]
    kpts_bystander[6] = [150.0, 200.0]
    kpts_bystander[7] = [100.0, 250.0]
    kpts_bystander[9] = [100.0, 300.0]

    detections = [
        {
            'box': np.array([50.0, 100.0, 150.0, 400.0]),
            'score': 0.9,
            'kpts': kpts_bystander,
            'kpts_conf': np.ones(17, dtype=np.float32)
        },
        {
            'box': np.array([260.0, 100.0, 360.0, 400.0]),
            'score': 0.95,
            'kpts': kpts_waving,
            'kpts_conf': np.ones(17, dtype=np.float32)
        }
    ]

    target_idx, target_det, is_waving = node._select_target_person(detections)

    assert target_idx == 1
    assert is_waving is True
    assert target_det['score'] == 0.95


def test_process_person_tracking_low_pixel_width(node):
    """Verifies that shoulder pixel width <= 5.0 returns None to prevent zero division."""
    kpts = np.zeros((17, 2), dtype=np.float32)
    kpts[5] = [200.0, 200.0]
    kpts[6] = [202.0, 200.0]  # dx = 2 pixels (< 5.0)

    result = node._process_person_tracking(kpts, np.ones(17, dtype=np.float32))
    assert result is None


def test_letterbox_and_inverse_postprocess(node):
    """Verifies 640x480 letterbox preserves 4:3 aspect ratio and postprocess maps coordinates back accurately."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    lb_img, ratio, (dw, dh) = node._letterbox(img, new_shape=(320, 320))

    assert lb_img.shape == (320, 320, 3)
    assert np.isclose(ratio, 0.5)
    assert np.isclose(dw, 0.0)
    assert np.isclose(dh, 40.0)
    assert np.all(lb_img[0, 0] == [114, 114, 114])

    # Prediction at letterbox center (160, 160), size (100, 120) -> orig (320, 240), size (200, 240)
    preds = np.zeros((1, 56), dtype=np.float32)
    preds[0, 0:5] = [160.0, 160.0, 100.0, 120.0, 0.9]
    # Nose at (160, 100) in letterbox -> (320, 120) in orig
    preds[0, 5:8] = [160.0, 100.0, 0.95]

    dets = node._postprocess_yolo_pose(preds, orig_w=640, orig_h=480, ratio=ratio, pad=(dw, dh))
    assert len(dets) == 1
    assert dets[0]['box'] == (220, 120, 420, 360)
    assert np.allclose(dets[0]['kpts'][0], [320.0, 120.0], atol=1e-3)


def test_draw_detection_box_clamps_top_edge(node):
    """Verifies ROI-based drawing clamps coordinates safely when bbox touches top-left edge."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    node._draw_detection_box(img, (-5, 0, 120, 200), 0.88, label_prefix="Target (Waving)")
    # ROI should have non-zero tint / bracket pixels inside [0:200, 0:120], outside remains 0
    assert img[100, 60].sum() > 0
    assert img[300, 300].sum() == 0


def test_decode_image_msg_jpeg_mislabeled_yuv422_and_rgb8(node):
    """Verifies JPEG SOI frames mislabeled as yuv422 and rgb8 frames decode to true BGR colors."""
    # Pure red image in BGR: (0, 0, 255)
    red_bgr = np.zeros((32, 32, 3), dtype=np.uint8)
    red_bgr[:, :] = [0, 0, 255]

    ok, jpg = cv2.imencode('.jpg', red_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    padded_jpg = jpg.tobytes() + b'\x00' * (32 * 32 * 2 - len(jpg))

    msg_mjpeg = Image()
    msg_mjpeg.height = 32
    msg_mjpeg.width = 32
    msg_mjpeg.encoding = 'yuv422'
    msg_mjpeg.step = 64
    msg_mjpeg.data = padded_jpg

    decoded_mjpeg = node._decode_image_msg(msg_mjpeg)
    assert decoded_mjpeg is not None
    assert decoded_mjpeg.shape == (32, 32, 3)
    # Red channel dominates; green/blue near 0
    assert decoded_mjpeg[16, 16, 2] > 200
    assert decoded_mjpeg[16, 16, 1] < 20
    assert decoded_mjpeg[16, 16, 0] < 20

    # rgb8 frame (R=255, G=0, B=0) should decode to BGR [0, 0, 255]
    red_rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    red_rgb[:, :] = [255, 0, 0]
    msg_rgb = node.bridge.cv2_to_imgmsg(red_rgb, encoding='rgb8')
    decoded_rgb = node._decode_image_msg(msg_rgb)
    assert decoded_rgb is not None
    assert np.array_equal(decoded_rgb[16, 16], [0, 0, 255])


def test_yolox_cnn_selection_and_box_tracking(node):
    """Verifies multi-person selection for YOLOX+CNN detections and low-width bbox guard."""
    dets = [
        {'box': (50, 80, 170, 400), 'score': 0.15, 'tid': 1, 'waving': False, 'stage': 0},
        {'box': (260, 80, 380, 400), 'score': 0.85, 'tid': 2, 'waving': True, 'stage': 1},
    ]
    target_idx, target_det, is_waving = node._select_target_person(dets)
    assert target_idx == 1
    assert is_waving is True
    assert target_det['tid'] == 2

    # Tiny bbox width <= 5.0 returns None safely
    assert node._process_person_tracking_from_box((10, 10, 14, 100)) is None


def test_wave_1dcnn_and_crowd_tracker():
    """Verifies Wave1DCNNNumpy loads packaged weights and CrowdPersonWaveTracker detects side-to-side wave."""
    npz_path = resolve_model_file(
        'wave_1dcnn.npz', workspace_dir='/home/rctrobot/radxa_amr_v1'
    )
    assert npz_path, "wave_1dcnn.npz not found"
    clf = Wave1DCNNNumpy(npz_path)

    # Stationary low-hand sequence should have low probability and not trigger wave
    tracker_idle = CrowdPersonWaveTracker(clf)
    p_box = (0.35, 0.15, 0.65, 0.90)
    for _ in range(15):
        h_box = (0.48, 0.55, 0.53, 0.65)
        res, _, _ = tracker_idle.update([p_box], [h_box])
    assert len(res) == 1
    assert res[0]['waving'] is False

    # High raised hand waving left-right over 15 frames should trigger wave
    tracker_wave = CrowdPersonWaveTracker(clf)
    offsets = [0.08 * np.sin(i * 1.4) for i in range(16)]
    triggered = False
    for dx in offsets:
        h_x = 0.50 + dx
        h_box = (h_x - 0.04, 0.16, h_x + 0.04, 0.28)
        res, _, _ = tracker_wave.update([p_box], [h_box])
        if res and res[0]['waving']:
            triggered = True
    assert triggered is True


def test_opencv_cam_resolve_device_skips_non_usb_video0(monkeypatch):
    """Verifies resolve_camera_device skips non-USB /dev/video0 (meson-vdec) and preserves valid USB by-id paths."""
    import yolov11_pose_detector.opencv_cam_node as cam_mod

    valid_devices = {'/dev/video1', '/dev/v4l/by-id/my-cam-index0'}
    existing_paths = {'/dev/video0', '/dev/video1', '/dev/v4l/by-id/my-cam-index0'}

    def fake_is_usb(path):
        return path in valid_devices

    def fake_exists(path):
        return path in existing_paths

    def fake_realpath(path):
        if path == '/dev/v4l/by-id/my-cam-index0':
            return '/dev/video1'
        return path

    def fake_glob(pattern):
        if 'video' in pattern:
            return ['/dev/video0', '/dev/video1']
        return []

    monkeypatch.setattr(cam_mod, '_is_usb_capture_cam', fake_is_usb)
    monkeypatch.setattr(cam_mod.os.path, 'exists', fake_exists)
    monkeypatch.setattr(cam_mod.os.path, 'realpath', fake_realpath)
    monkeypatch.setattr(cam_mod.glob, 'glob', fake_glob)

    assert cam_mod.resolve_camera_device('/dev/video0') == '/dev/video1'
    assert cam_mod.resolve_camera_device('/dev/v4l/by-id/my-cam-index0') == '/dev/v4l/by-id/my-cam-index0'


def test_opencv_cam_is_flat_frame_detects_solid_green():
    """Verifies is_flat_frame flags solid green YUV-corrupted frames and accepts textured frames."""
    from yolov11_pose_detector.opencv_cam_node import is_flat_frame

    solid_green = np.empty((480, 640, 3), dtype=np.uint8)
    solid_green[:, :] = [0, 135, 0]
    flat_green, std_green = is_flat_frame(solid_green)
    assert flat_green is True
    assert std_green < 1.0

    rng = np.random.default_rng(42)
    textured = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    flat_tex, std_tex = is_flat_frame(textured)
    assert flat_tex is False
    assert std_tex > 10.0




