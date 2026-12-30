"""Unit tests for WaveNet (MoveNet MultiPose LiteRT & ONNX) backend, tracker, gestures, and node helpers."""

from types import SimpleNamespace
import sys
import numpy as np
import pytest

from yolov11_pose_detector.pose_detector_node import YoloV11PoseDetectorNode
from yolov11_pose_detector.wavenet_engine import (
    WaveNetDetector,
    WaveNetPersonTracker,
    WaveNetWaveEngine,
)
from yolov11_pose_detector.yolox_wave_engine import resolve_model_file


def _make_base_person(x_shift=0.0, conf_val=0.8):
    kp = np.zeros((17, 2), dtype=np.float32)
    kp[0] = [320.0 + x_shift, 120.0]   # nose
    kp[5] = [370.0 + x_shift, 180.0]   # L shoulder (right side of image -> facing camera)
    kp[6] = [270.0 + x_shift, 180.0]   # R shoulder
    kp[7] = [395.0 + x_shift, 195.0]   # L elbow
    kp[8] = [245.0 + x_shift, 230.0]   # R elbow
    kp[9] = [405.0 + x_shift, 130.0]   # L wrist
    kp[10] = [245.0 + x_shift, 280.0]  # R wrist
    conf = np.full(17, conf_val, dtype=np.float32)
    box = np.array([230.0 + x_shift, 80.0, 420.0 + x_shift, 420.0], dtype=np.float32)
    return box, 0.9, kp, conf


class _FakeInterpreter:
    """Fake LiteRT/TFLite Interpreter capturing resize/allocate/set_tensor/invoke calls."""

    def __init__(self, output):
        self._output = output
        self.resize_calls = []
        self.allocate_calls = 0
        self.invoke_calls = 0
        self.last_input = None
        self.last_input_index = None

    def get_input_details(self):
        return [{"index": 0, "dtype": np.uint8}]

    def get_output_details(self):
        return [{"index": 1}]

    def resize_tensor_input(self, idx, shape):
        self.resize_calls.append((idx, tuple(shape)))

    def allocate_tensors(self):
        self.allocate_calls += 1

    def set_tensor(self, idx, arr):
        self.last_input_index = idx
        self.last_input = np.array(arr, copy=True)

    def invoke(self):
        self.invoke_calls += 1

    def get_tensor(self, idx):
        assert idx == 1
        return self._output


class _FakeInput:
    name = "input"
    type = "tensor(int32)"


class _FakeSession:
    def __init__(self, output):
        self._output = output
        self.last_feed = None

    def get_inputs(self):
        return [_FakeInput()]

    def run(self, _outputs, feed_dict):
        self.last_feed = feed_dict["input"]
        return [self._output]


def test_wavenet_detector_litert_preprocess_and_pixel_mapping(monkeypatch, tmp_path):
    """Verifies LiteRT resize-160/pad-32/RGB/uint8 preprocess, single resize across calls, and pixel mapping."""
    out = np.zeros((1, 6, 56), dtype=np.float32)
    # 640x480 with input_size=160 -> r=0.25, nw=160, nh=120, pw=160, ph=128
    # scale_xy = [160/0.25, 128/0.25] = [640.0, 512.0]
    # Nose at [320.0, 120.0] -> y=120/512=0.234375, x=320/640=0.5
    out[0, 0, 0:3] = [120.0 / 512.0, 0.5, 0.9]
    out[0, 0, 51:55] = [0.1, 0.2, 0.8, 0.7]
    out[0, 0, 55] = 0.85
    # Person 1 below threshold: must be filtered out
    out[0, 1, 51:55] = [0.0, 0.0, 0.5, 0.5]
    out[0, 1, 55] = 0.15

    fake_interp = _FakeInterpreter(out)
    fake_interp_mod = SimpleNamespace(Interpreter=lambda *args, **kwargs: fake_interp)
    fake_litert_pkg = SimpleNamespace(interpreter=fake_interp_mod)
    monkeypatch.setitem(sys.modules, "ai_edge_litert", fake_litert_pkg)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", fake_interp_mod)

    dummy_tflite = tmp_path / "movenet.tflite"
    dummy_tflite.write_bytes(b"fake")

    det = WaveNetDetector(str(dummy_tflite), input_size=160, threads=2, score_thr=0.2)
    assert det.runtime_name == "LiteRT"

    # Solid BGR red image (0, 0, 255) -> RGB (255, 0, 0)
    img_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    img_bgr[:, :] = [0, 0, 255]

    raw_dets = det.predict(img_bgr)
    raw_dets_2 = det.predict(img_bgr)

    assert fake_interp.last_input_index == 0
    assert fake_interp.last_input.shape == (1, 128, 160, 3)
    assert fake_interp.last_input.dtype == np.uint8
    assert np.array_equal(fake_interp.last_input[0, 60, 80], [255, 0, 0])
    assert np.all(fake_interp.last_input[0, 120:128, :, :] == 0)
    assert len(fake_interp.resize_calls) == 1
    assert fake_interp.resize_calls[0] == (0, (1, 128, 160, 3))
    assert fake_interp.invoke_calls == 2

    for dets in (raw_dets, raw_dets_2):
        assert len(dets) == 1
        box, score, kpts, kpts_conf = dets[0]
        assert np.isclose(score, 0.85)
        assert kpts.shape == (17, 2)
        assert kpts_conf.shape == (17,)
        assert np.allclose(kpts[0], [320.0, 120.0], atol=1e-2)
        assert np.isclose(kpts_conf[0], 0.9)
        assert np.allclose(box, [128.0, 51.2, 448.0, 409.6], atol=1e-2)


def test_wavenet_detector_onnx_preprocess_and_pixel_mapping():
    """Verifies ONNX resize-192/pad-32/RGB/int32 preprocess and inverse pixel coordinate mapping."""
    out = np.zeros((1, 6, 56), dtype=np.float32)
    # Person 0 above threshold: nose at (y=0.225, x=0.5, conf=0.9), box (y1=0.1, x1=0.2, y2=0.8, x2=0.7)
    out[0, 0, 0:3] = [0.225, 0.5, 0.9]
    out[0, 0, 51:55] = [0.1, 0.2, 0.8, 0.7]
    out[0, 0, 55] = 0.85
    # Person 1 below threshold: must be filtered out
    out[0, 1, 51:55] = [0.0, 0.0, 0.5, 0.5]
    out[0, 1, 55] = 0.15

    fake_sess = _FakeSession(out)
    det = WaveNetDetector.__new__(WaveNetDetector)
    det.input_size = 192
    det.score_thr = 0.2
    det.interpreter = None
    det.session = fake_sess
    det.runtime_name = "ONNX"
    det.input_name = "input"
    det.input_dtype = np.int32
    det._pad_buf = None
    det._feed_buf = None
    det._pad_shape = None
    det._resize_buf = None
    det._unpad_shape = None

    # Solid BGR red image (0, 0, 255) -> RGB (255, 0, 0)
    img_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
    img_bgr[:, :] = [0, 0, 255]

    raw_dets = det.predict(img_bgr)
    assert fake_sess.last_feed.shape == (1, 160, 192, 3)
    assert fake_sess.last_feed.dtype == np.int32
    assert np.array_equal(fake_sess.last_feed[0, 70, 96], [255, 0, 0])
    assert np.all(fake_sess.last_feed[0, 144:, :, :] == 0)

    assert len(raw_dets) == 1
    box, score, kpts, kpts_conf = raw_dets[0]
    assert np.isclose(score, 0.85)
    assert kpts.shape == (17, 2)
    assert kpts_conf.shape == (17,)
    assert np.allclose(kpts[0], [320.0, 120.0], atol=1e-2)
    assert np.isclose(kpts_conf[0], 0.9)
    assert np.allclose(box, [128.0, 53.3333, 448.0, 426.6667], atol=1e-2)


def test_wavenet_tracker_iou_and_missed_pruning():
    """Verifies stable IDs, distinct multi-person IDs, survival for max_missed, and pruning after."""
    tracker = WaveNetPersonTracker(iou_threshold=0.3, max_missed=2, confirm_sec=0.3, hold_sec=1.0)
    p1 = _make_base_person(x_shift=-100.0)
    p2 = _make_base_person(x_shift=150.0)

    d0 = tracker.update([p1, p2], 0.0)
    assert {d["tid"] for d in d0} == {1, 2}

    # Shift p1 slightly (still high IoU) -> keeps tid=1
    p1_shift = _make_base_person(x_shift=-85.0)
    d1 = tracker.update([p1_shift], 0.1)
    assert len(d1) == 1 and d1[0]["tid"] == 1

    # Survive exactly max_missed=2 empty frames
    assert tracker.update([], 0.2) == []
    assert tracker.update([], 0.3) == []
    d_re = tracker.update([p1_shift], 0.4)
    assert len(d_re) == 1 and d_re[0]["tid"] == 1

    # Exceed max_missed (3 empty frames) -> track pruned, new tid assigned
    for k in range(3):
        tracker.update([], 0.5 + 0.1 * k)
    d_new = tracker.update([p1_shift], 0.9)
    assert len(d_new) == 1 and d_new[0]["tid"] == 3


@pytest.mark.parametrize("expected_gesture", ["WAVE", "SIDE_WAVE", "BECKON", "RAISE"])
def test_wavenet_all_four_gestures_trigger_waving(expected_gesture):
    """Verifies WAVE, SIDE_WAVE, BECKON, and RAISE all trigger waving=True with node dict contract."""
    tracker = WaveNetPersonTracker(confirm_sec=0.3, hold_sec=1.0)
    matched = None

    for i in range(45):
        t = i * 0.10
        box, sc, kp, conf = _make_base_person()
        if expected_gesture == "WAVE":
            kp[9, 0] = 395.0 + 30.0 * np.sin(2.0 * np.pi * 1.0 * t)
            kp[9, 1] = 130.0 + 30.0 * np.cos(2.0 * np.pi * 1.0 * t)
        elif expected_gesture == "SIDE_WAVE":
            kp[9, 0] = 395.0 + 35.0 * np.sin(2.0 * np.pi * 1.0 * t)
            kp[9, 1] = 130.0
        elif expected_gesture == "BECKON":
            kp[9, 0] = 395.0
            kp[9, 1] = 140.0 + 20.0 * np.sin(2.0 * np.pi * 1.0 * t)
        else:  # RAISE
            kp[7] = [385.0, 145.0]
            kp[9] = [385.0, 70.0]

        dets = tracker.update([(box, sc, kp, conf)], t)
        assert len(dets) == 1
        d = dets[0]
        assert set(["box", "score", "tid", "waving", "gesture", "kpts", "kpts_conf"]).issubset(d.keys())
        assert d["kpts"].shape == (17, 2)
        assert d["kpts_conf"].shape == (17,)
        if d["waving"]:
            matched = d
            break

    assert matched is not None, f"{expected_gesture} did not trigger waving=True"
    assert matched["gesture"].startswith(expected_gesture), f"Expected {expected_gesture}, got {matched['gesture']}"


def test_wavenet_confirm_and_hold_timing():
    """Verifies 0.3s confirmation delay, 1.0s hold duration, and no false hold extension on arm drop."""
    tracker = WaveNetPersonTracker(confirm_sec=0.3, hold_sec=1.0)
    first_label_t = None
    first_waving_t = None

    for i in range(45):
        t = round(i * 0.10, 4)
        box, sc, kp, conf = _make_base_person()
        kp[7] = [385.0, 145.0]
        kp[9] = [385.0, 70.0]
        d = tracker.update([(box, sc, kp, conf)], t)[0]
        tr = tracker.tracks[0]
        if tr.cand and first_label_t is None:
            first_label_t = t
        if d["waving"] and first_waving_t is None:
            first_waving_t = t
            break

    assert first_label_t is not None and first_waving_t is not None
    assert (first_waving_t - first_label_t) >= 0.3 - 1e-6

    # Stop raising arm: hold keeps waving=True inside 1.0s window, arm drop must not falsely
    # extend hold even on classify_stride=2 skipped frames (+0.1s), and clears after >= 1.0s.
    box, sc, kp, conf = _make_base_person()
    kp[9] = [405.0, 260.0]
    assert tracker.update([(box, sc, kp, conf)], first_waving_t + 0.1)[0]["waving"] is True
    assert tracker.tracks[0].until <= first_waving_t + 1.0 + 1e-6
    assert tracker.update([(box, sc, kp, conf)], first_waving_t + 0.5)[0]["waving"] is True
    assert tracker.tracks[0].until <= first_waving_t + 1.0 + 1e-6
    assert tracker.update([(box, sc, kp, conf)], first_waving_t + 1.05)[0]["waving"] is False


def test_wavenet_conf_threshold_and_slow_fps_rejection():
    """Verifies CONF=0.2 keypoint threshold and rejection of median frame gaps > 0.13s."""
    # Conf 0.25 (> 0.2) triggers RAISE
    tr_ok = WaveNetPersonTracker(confirm_sec=0.3, hold_sec=1.0)
    triggered_ok = False
    for i in range(35):
        box, sc, kp, conf = _make_base_person(conf_val=0.25)
        kp[7] = [385.0, 145.0]
        kp[9] = [385.0, 70.0]
        if tr_ok.update([(box, sc, kp, conf)], i * 0.10)[0]["waving"]:
            triggered_ok = True
            break
    assert triggered_ok is True

    # Conf 0.15 (< 0.2) does NOT trigger
    tr_low = WaveNetPersonTracker(confirm_sec=0.3, hold_sec=1.0)
    for i in range(35):
        box, sc, kp, conf = _make_base_person(conf_val=0.15)
        kp[7] = [385.0, 145.0]
        kp[9] = [385.0, 70.0]
        assert tr_low.update([(box, sc, kp, conf)], i * 0.10)[0]["waving"] is False

    # Slow FPS (dt = 0.15s > 0.13s) does NOT trigger
    tr_slow = WaveNetPersonTracker(confirm_sec=0.3, hold_sec=1.0)
    for i in range(35):
        box, sc, kp, conf = _make_base_person(conf_val=0.8)
        kp[7] = [385.0, 145.0]
        kp[9] = [385.0, 70.0]
        assert tr_slow.update([(box, sc, kp, conf)], i * 0.15)[0]["waving"] is False


def test_wavenet_missing_model_and_missing_runtime_raise_runtime_error(monkeypatch, tmp_path):
    """Verifies explicit RuntimeError when model file or LiteRT/ONNX runtime is missing."""
    with pytest.raises(RuntimeError, match="not found"):
        WaveNetWaveEngine(str(tmp_path / "does_not_exist.tflite"))

    with pytest.raises(RuntimeError, match="not found"):
        WaveNetWaveEngine(str(tmp_path / "does_not_exist.onnx"))

    dummy_tflite = tmp_path / "movenet.tflite"
    dummy_tflite.write_bytes(b"fake")
    monkeypatch.setitem(sys.modules, "ai_edge_litert", None)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", None)
    monkeypatch.setitem(sys.modules, "tflite_runtime", None)
    monkeypatch.setitem(sys.modules, "tflite_runtime.interpreter", None)
    with pytest.raises(RuntimeError, match="(?i)(litert|tflite)"):
        WaveNetWaveEngine(str(dummy_tflite))

    dummy_onnx = tmp_path / "wavenet.onnx"
    dummy_onnx.write_bytes(b"fake")
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(RuntimeError, match="onnxruntime"):
        WaveNetWaveEngine(str(dummy_onnx))


def test_wavenet_node_timestamp_extraction_and_hud():
    """Verifies header timestamp conversion, zero-stamp fallback, and WaveNet HUD rendering."""
    hdr = SimpleNamespace(stamp=SimpleNamespace(sec=123, nanosec=456000000))
    assert np.isclose(YoloV11PoseDetectorNode._extract_frame_timestamp(hdr), 123.456, atol=1e-9)

    zero_hdr = SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0))
    assert YoloV11PoseDetectorNode._extract_frame_timestamp(zero_hdr) > 0.0

    mock_node = YoloV11PoseDetectorNode.__new__(YoloV11PoseDetectorNode)
    mock_node.use_wavenet = True
    mock_node.use_yolox_cnn = False
    mock_node.use_ncnn = False
    mock_node.use_onnx = False
    mock_node.wavenet_runtime = "LiteRT"
    mock_node.wavenet_input_size = 160
    mock_node.wavenet_threads = 2
    mock_node.ui_fps = 12.0
    mock_node.standing_duration = 2.0

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    ai_state = {
        "ai_fps": 11.8,
        "fused_distance": 1.5,
        "tracker_mode": "LiDAR Fused",
        "gesture_active": True,
        "standing_elapsed": 0.0,
        "front_lidar_dist": None,
        "ram_mb": 200.0,
        "frame_corrupted": False,
    }
    mock_node._draw_hud(img, 84.0, 1, ai_state=ai_state, gen_status="IDLE", nav_status="IDLE")
    assert img[10:208, 10:265].sum() > 0

    img_corrupt = np.zeros((480, 640, 3), dtype=np.uint8)
    ai_state_corrupt = dict(ai_state, frame_corrupted=True)
    mock_node._draw_hud(img_corrupt, 84.0, 0, ai_state=ai_state_corrupt, gen_status="IDLE", nav_status="IDLE")
    assert img_corrupt[10:208, 10:265].sum() > 0


def test_wavenet_debug_overlay_box_and_keypoints():
    """Verifies box, 17-kpt skeleton at conf_threshold=0.2, and WaveNet HUD render cleanly."""
    mock_node = YoloV11PoseDetectorNode.__new__(YoloV11PoseDetectorNode)
    mock_node.use_wavenet = True
    mock_node.use_yolox_cnn = False
    mock_node.use_ncnn = False
    mock_node.use_onnx = False
    mock_node.kp_conf_threshold = 0.4
    mock_node.wavenet_runtime = "LiteRT"
    mock_node.wavenet_input_size = 160
    mock_node.wavenet_threads = 2
    mock_node.ui_fps = 12.0
    mock_node.standing_duration = 2.0

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    box, score, kpts, kpts_conf = _make_base_person(x_shift=60.0, conf_val=0.25)
    mock_node._draw_detection_box(img, box, score, label_prefix="ID 1 WAVE (L)")
    mock_node._draw_skeleton(img, kpts, kpts_conf, conf_threshold=0.2)
    ai_state = {
        "ai_fps": 11.5,
        "fused_distance": 1.8,
        "tracker_mode": "Mono Est",
        "gesture_active": True,
        "standing_elapsed": 0.0,
        "front_lidar_dist": None,
        "ram_mb": 200.0,
        "frame_corrupted": False,
    }
    mock_node._draw_hud(img, 85.0, 1, ai_state=ai_state, gen_status="IDLE", nav_status="IDLE")

    # HUD region, box region, and nose keypoint (conf=0.25 < 0.4) must all be rendered
    assert img[10:208, 10:265].sum() > 0
    assert img[80:420, 290:480].sum() > 0
    assert img[120, 380].sum() > 0


def test_wavenet_real_tflite_model_smoke():
    """Smoke-tests real packaged movenet.tflite through WaveNetWaveEngine (LiteRT)."""
    model_path = resolve_model_file("movenet.tflite", workspace_dir="/home/rctrobot/radxa_amr_v1")
    assert model_path, "movenet.tflite not found"
    eng = WaveNetWaveEngine(model_path, input_size=160, threads=2)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = eng.process_frame(img, 1.0)
    assert isinstance(dets, list)


def test_wavenet_real_onnx_model_smoke():
    """Smoke-tests real packaged wavenet.onnx through WaveNetWaveEngine."""
    model_path = resolve_model_file("wavenet.onnx", workspace_dir="/home/rctrobot/radxa_amr_v1")
    assert model_path, "wavenet.onnx not found"
    eng = WaveNetWaveEngine(model_path, input_size=192, threads=4)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = eng.process_frame(img, 1.0)
    assert isinstance(dets, list)
