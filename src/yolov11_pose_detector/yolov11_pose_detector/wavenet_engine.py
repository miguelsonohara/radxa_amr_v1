"""WaveNet (MoveNet MultiPose Lightning LiteRT/ONNX) detector, IoU tracker, and gesture engine."""

from dataclasses import dataclass, field
import os
from typing import Optional

import cv2
import numpy as np

from yolov11_pose_detector.wavenet_gestures import WAVE_WIN, classify


def _box_iou(a, b):
    """Compute IoU between two (x1, y1, x2, y2) boxes."""
    ix1 = a[0] if a[0] > b[0] else b[0]
    iy1 = a[1] if a[1] > b[1] else b[1]
    ix2 = a[2] if a[2] < b[2] else b[2]
    iy2 = a[3] if a[3] < b[3] else b[3]
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = float(iw * ih)
    area_a = float(max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0))
    area_b = float(max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0))
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


class WaveNetDetector:
    """LiteRT / ONNX Runtime runner for WaveNet/MoveNet MultiPose Lightning ([1, H, W, 3] -> [1, 6, 56])."""

    def __init__(self, model_path, input_size=160, threads=2, score_thr=0.2):
        if not model_path or not os.path.isfile(str(model_path)):
            raise RuntimeError(f"WaveNet model not found: {model_path}")
        self.input_size = int(input_size)
        if self.input_size < 32:
            raise RuntimeError(f"WaveNet input_size must be >= 32, got {self.input_size}")
        self.score_thr = float(score_thr)

        is_tflite = str(model_path).lower().endswith(".tflite")
        if is_tflite:
            self.runtime_name = "LiteRT"
            try:
                from ai_edge_litert.interpreter import Interpreter
            except ImportError:
                try:
                    from tflite_runtime.interpreter import Interpreter
                except ImportError as exc:
                    raise RuntimeError(
                        "ai-edge-litert is required for WaveNet .tflite models "
                        "(pip install --user --break-system-packages ai-edge-litert)."
                    ) from exc

            self.interpreter = Interpreter(model_path=str(model_path), num_threads=int(threads))
            inp = self.interpreter.get_input_details()[0]
            self.input_index = inp["index"]
            self.input_dtype = inp["dtype"]
            self.output_index = self.interpreter.get_output_details()[0]["index"]
            self.session = None
            self._allocated_shape = None
            self._unpad_shape = None
            self._feed_buf = None
            self._resize_buf = None
            self._rgb_tmp = None
        else:
            self.runtime_name = "ONNX"
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError(
                    "onnxruntime is required for WaveNet .onnx models "
                    "(install onnxruntime or use a .tflite model)."
                ) from exc

            so = ort.SessionOptions()
            so.intra_op_num_threads = int(threads)
            so.inter_op_num_threads = 1
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")

            self.interpreter = None
            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=so,
                providers=["CPUExecutionProvider"],
            )
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            self.input_dtype = {
                "tensor(int32)": np.int32,
                "tensor(uint8)": np.uint8,
            }.get(inp.type, np.float32)
            self._pad_buf = None
            self._feed_buf = None
            self._resize_buf = None
            self._pad_shape = None
            self._unpad_shape = None

    def _ensure_allocated(self, ph, pw, nh, nw):
        if getattr(self, "_allocated_shape", None) != (ph, pw) or getattr(self, "_feed_buf", None) is None:
            self.interpreter.resize_tensor_input(self.input_index, [1, ph, pw, 3])
            self.interpreter.allocate_tensors()
            self._feed_buf = np.zeros((1, ph, pw, 3), dtype=self.input_dtype)
            self._rgb_tmp = None if self.input_dtype == np.uint8 else np.empty((ph, pw, 3), dtype=np.uint8)
            self._allocated_shape = (ph, pw)
            self._unpad_shape = None
        if getattr(self, "_unpad_shape", None) != (nh, nw) or getattr(self, "_resize_buf", None) is None:
            self._resize_buf = np.empty((nh, nw, 3), dtype=np.uint8)
            if nh < ph:
                self._feed_buf[0, nh:ph, :, :] = 0
            if nw < pw:
                self._feed_buf[0, :nh, nw:pw, :] = 0
            self._unpad_shape = (nh, nw)

    def _get_buffers(self, ph, pw, nh, nw):
        if getattr(self, "_pad_shape", None) != (ph, pw) or getattr(self, "_feed_buf", None) is None:
            self._pad_buf = None if self.input_dtype == np.uint8 else np.empty((ph, pw, 3), dtype=np.uint8)
            self._feed_buf = np.zeros((1, ph, pw, 3), dtype=self.input_dtype)
            self._pad_shape = (ph, pw)
            self._unpad_shape = None
        if getattr(self, "_unpad_shape", None) != (nh, nw) or getattr(self, "_resize_buf", None) is None:
            self._resize_buf = np.empty((nh, nw, 3), dtype=np.uint8)
            if nh < ph:
                self._feed_buf[0, nh:ph, :, :] = 0
            if nw < pw:
                self._feed_buf[0, :nh, nw:pw, :] = 0
            self._unpad_shape = (nh, nw)
        return self._pad_buf, self._feed_buf, self._resize_buf

    def predict(self, img_bgr):
        """Run inference on BGR frame and return list of (box, score, kpts, kpts_conf)."""
        h, w = img_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return []

        r = self.input_size / float(max(h, w))
        nw = max(1, round(w * r))
        nh = max(1, round(h * r))
        pw = -(-nw // 32) * 32
        ph = -(-nh // 32) * 32

        if getattr(self, "interpreter", None) is not None:
            self._ensure_allocated(ph, pw, nh, nw)
            cv2.resize(img_bgr, (nw, nh), dst=self._resize_buf, interpolation=cv2.INTER_LINEAR)
            if self.input_dtype == np.uint8:
                cv2.cvtColor(self._resize_buf, cv2.COLOR_BGR2RGB, dst=self._feed_buf[0, :nh, :nw])
            else:
                cv2.cvtColor(self._resize_buf, cv2.COLOR_BGR2RGB, dst=self._rgb_tmp[:nh, :nw])
                self._feed_buf[0, :nh, :nw] = self._rgb_tmp[:nh, :nw]
            self.interpreter.set_tensor(self.input_index, self._feed_buf)
            self.interpreter.invoke()
            out = self.interpreter.get_tensor(self.output_index)[0]  # [6, 56]
        else:
            pad, feed, rbuf = self._get_buffers(ph, pw, nh, nw)
            cv2.resize(img_bgr, (nw, nh), dst=rbuf, interpolation=cv2.INTER_LINEAR)
            if self.input_dtype == np.uint8:
                cv2.cvtColor(rbuf, cv2.COLOR_BGR2RGB, dst=feed[0, :nh, :nw])
            else:
                cv2.cvtColor(rbuf, cv2.COLOR_BGR2RGB, dst=pad[:nh, :nw])
                feed[0, :nh, :nw] = pad[:nh, :nw]
            out = self.session.run(None, {self.input_name: feed})[0][0]  # [6, 56]

        scale_xy = np.array([pw, ph], dtype=np.float32) / float(r)
        detections = []
        for p in out[out[:, 55] > self.score_thr]:
            kp = p[:51].reshape(17, 3)  # y, x, score normalized to padded input
            kpts = kp[:, [1, 0]].astype(np.float32) * scale_xy
            kpts[:, 0] = np.clip(kpts[:, 0], 0.0, float(w))
            kpts[:, 1] = np.clip(kpts[:, 1], 0.0, float(h))
            kpts_conf = kp[:, 2].astype(np.float32).copy()

            y1, x1, y2, x2 = p[51:55]
            box = np.array([x1 * pw, y1 * ph, x2 * pw, y2 * ph], dtype=np.float32) / float(r)
            box[0] = np.clip(box[0], 0.0, float(w))
            box[1] = np.clip(box[1], 0.0, float(h))
            box[2] = np.clip(box[2], 0.0, float(w))
            box[3] = np.clip(box[3], 0.0, float(h))
            score = float(p[55])
            detections.append((box, score, kpts, kpts_conf))

        return detections


@dataclass
class WaveNetTrack:
    """Single tracked person state with rolling keypoint history and gesture hold."""

    tid: int
    box: np.ndarray
    score: float
    kpts: np.ndarray
    kpts_conf: np.ndarray
    miss: int = 0
    cand: Optional[str] = None
    since: float = 0.0
    label: str = ""
    until: float = -1.0
    _ts_buf: np.ndarray = field(default_factory=lambda: np.empty(96, dtype=np.float64))
    _kp_buf: np.ndarray = field(default_factory=lambda: np.empty((96, 17, 2), dtype=np.float32))
    _conf_buf: np.ndarray = field(default_factory=lambda: np.empty((96, 17), dtype=np.float32))
    _head: int = 0
    _tail: int = 0
    _eval_tick: int = 0
    _last_eval_ts: float = -1e9

    @property
    def hist_len(self) -> int:
        return self._tail - self._head

    def clear_history(self, ts: float):
        self._head = 0
        self._tail = 0
        self._eval_tick = 0
        self._last_eval_ts = -1e9
        self.cand = None
        self.since = ts
        self.label = ""
        self.until = -1.0

    def append_history(self, ts: float, kpts: np.ndarray, kpts_conf: np.ndarray, min_ts: float):
        if self._tail > self._head and ts <= self._ts_buf[self._tail - 1]:
            self.clear_history(ts)
        while self._head < self._tail and self._ts_buf[self._head] < min_ts:
            self._head += 1
        cap = len(self._ts_buf)
        if self._tail == cap:
            count = self._tail - self._head
            if count == cap:
                new_cap = cap * 2
                new_ts = np.empty(new_cap, dtype=np.float64)
                new_kp = np.empty((new_cap, 17, 2), dtype=np.float32)
                new_conf = np.empty((new_cap, 17), dtype=np.float32)
                new_ts[:count] = self._ts_buf[self._head:self._tail]
                new_kp[:count] = self._kp_buf[self._head:self._tail]
                new_conf[:count] = self._conf_buf[self._head:self._tail]
                self._ts_buf = new_ts
                self._kp_buf = new_kp
                self._conf_buf = new_conf
            elif count > 0:
                self._ts_buf[:count] = self._ts_buf[self._head:self._tail]
                self._kp_buf[:count] = self._kp_buf[self._head:self._tail]
                self._conf_buf[:count] = self._conf_buf[self._head:self._tail]
            self._head = 0
            self._tail = count
        self._ts_buf[self._tail] = ts
        self._kp_buf[self._tail] = kpts
        self._conf_buf[self._tail] = kpts_conf
        self._tail += 1

    def history_views(self):
        return (
            self._ts_buf[self._head:self._tail],
            self._kp_buf[self._head:self._tail],
            self._conf_buf[self._head:self._tail],
        )


class WaveNetPersonTracker:
    """Greedy IoU multi-person tracker with per-person history and confirm/hold logic."""

    def __init__(
        self,
        iou_threshold=0.3,
        max_missed=10,
        confirm_sec=0.3,
        hold_sec=1.0,
        hist_margin_sec=0.2,
        classify_stride=2,
    ):
        self.iou_threshold = float(iou_threshold)
        self.max_missed = int(max_missed)
        self.confirm_sec = float(confirm_sec)
        self.hold_sec = float(hold_sec)
        self.hist_margin_sec = float(hist_margin_sec)
        self.classify_stride = max(1, int(classify_stride))
        self.tracks = []
        self.next_id = 1

    def update(self, raw_detections, timestamp):
        """Match detections by IoU, update gesture state, and return node detection dicts."""
        ts = float(timestamp)
        pairs = []
        for t_idx, tr in enumerate(self.tracks):
            for d_idx, (box, _, _, _) in enumerate(raw_detections):
                iou = _box_iou(tr.box, box)
                if iou >= self.iou_threshold:
                    pairs.append((iou, t_idx, d_idx))
        pairs.sort(key=lambda item: item[0], reverse=True)

        matched_t = set()
        matched_d = set()
        for _, t_idx, d_idx in pairs:
            if t_idx in matched_t or d_idx in matched_d:
                continue
            matched_t.add(t_idx)
            matched_d.add(d_idx)
            box, score, kpts, kpts_conf = raw_detections[d_idx]
            tr = self.tracks[t_idx]
            tr.box = box
            tr.score = float(score)
            tr.kpts = kpts
            tr.kpts_conf = kpts_conf
            tr.miss = 0

        for t_idx, tr in enumerate(self.tracks):
            if t_idx not in matched_t:
                tr.miss += 1

        self.tracks = [tr for tr in self.tracks if tr.miss <= self.max_missed]

        for d_idx, (box, score, kpts, kpts_conf) in enumerate(raw_detections):
            if d_idx in matched_d:
                continue
            self.tracks.append(
                WaveNetTrack(
                    tid=self.next_id,
                    box=box,
                    score=float(score),
                    kpts=kpts,
                    kpts_conf=kpts_conf,
                    since=ts,
                )
            )
            self.next_id += 1

        results = []
        max_hist_age = WAVE_WIN + self.hist_margin_sec
        for tr in self.tracks:
            if tr.miss > 0:
                continue

            tr.append_history(ts, tr.kpts, tr.kpts_conf, ts - max_hist_age)

            if tr.hist_len >= 8:
                should_classify = (
                    (self.classify_stride <= 1)
                    or (tr._eval_tick % self.classify_stride == 0)
                    or ((ts - tr._last_eval_ts) >= 0.25)
                    or (tr.cand is not None and (ts - tr.since >= self.confirm_sec) and (ts >= tr.until))
                )
                tr._eval_tick += 1
                if should_classify:
                    ts_arr, kp_arr, conf_arr = tr.history_views()
                    label = classify(ts_arr, kp_arr, conf_arr)
                    tr._last_eval_ts = ts
                    if label != tr.cand:
                        tr.cand, tr.since = label, ts
                    if label and (ts - tr.since >= self.confirm_sec):
                        tr.label, tr.until = label, ts + self.hold_sec
            else:
                if tr.cand is not None:
                    tr.cand, tr.since = None, ts

            is_waving = bool(ts < tr.until)
            x1, y1, x2, y2 = tr.box
            results.append({
                "box": (int(round(float(x1))), int(round(float(y1))), int(round(float(x2))), int(round(float(y2)))),
                "score": float(tr.score),
                "tid": int(tr.tid),
                "waving": is_waving,
                "gesture": tr.label if is_waving else "",
                "kpts": tr.kpts,
                "kpts_conf": tr.kpts_conf,
            })

        return results


class WaveNetWaveEngine:
    """Facade combining WaveNetDetector and WaveNetPersonTracker."""

    def __init__(
        self,
        model_path,
        input_size=160,
        threads=2,
        score_thr=0.2,
        iou_threshold=0.3,
        max_missed=10,
        confirm_sec=0.3,
        hold_sec=1.0,
        classify_stride=2,
    ):
        self.detector = WaveNetDetector(
            model_path=model_path,
            input_size=input_size,
            threads=threads,
            score_thr=score_thr,
        )
        self.tracker = WaveNetPersonTracker(
            iou_threshold=iou_threshold,
            max_missed=max_missed,
            confirm_sec=confirm_sec,
            hold_sec=hold_sec,
            classify_stride=classify_stride,
        )

    def process_frame(self, img_bgr, timestamp):
        """Detect people and update gesture tracks using frame timestamp (seconds)."""
        raw_dets = self.detector.predict(img_bgr)
        return self.tracker.update(raw_dets, timestamp)
