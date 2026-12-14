import argparse
import os
import platform
import signal
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

# Model & camera configuration
ONNX_MODEL_PATH = "/home/rctrobot/radxa_amr_v1/yolo11n-pose.onnx"
NCNN_PARAM_PATH = "/home/rctrobot/radxa_amr_v1/yolo11n_pose.ncnn.param"
NCNN_BIN_PATH = "/home/rctrobot/radxa_amr_v1/yolo11n_pose.ncnn.bin"
CAMERA_INDEX = "https://ambroise-unnavigated-maryland.ngrok-free.dev/video"

STREAM_HOST = "127.0.0.1"
STREAM_PORT = 8081

# Model & post-processing thresholds
IMG_SIZE = 320
CONF_THRES = 0.5
IOU_THRES = 0.45

# Runtime & stream settings
DEFAULT_THREADS = min(4, os.cpu_count() or 2)
WARMUP_FRAMES = 10
TARGET_UI_FPS = 30.0
STREAM_WIDTH = 640
JPEG_QUALITY = 75

# Raised-hand heuristics & temporal smoothing
KP_CONF_THRES = 0.4
ARM_RAISE_HEAD_MARGIN = 0.15
ARM_RAISE_ELBOW_MARGIN = 0.20
GESTURE_BUFFER_SIZE = 6
GESTURE_TRIGGER_THRESH = 4
SHOW_WINDOW = False

# BGR colors
COLOR_NEON_BLUE = (255, 191, 0)
COLOR_NEON_PINK = (203, 192, 255)
COLOR_EMERALD = (87, 207, 80)
COLOR_AMBER = (0, 165, 255)
COLOR_DARK_GRAY = (40, 40, 40)
COLOR_WHITE = (255, 255, 255)

SKELETON_CONNECTIONS = [
    (0, 1), (0, 2), (1, 3), (2, 4),  # head
    (5, 6),                          # shoulders
    (5, 7), (7, 9),                  # left arm
    (6, 8), (8, 10),                 # right arm
    (5, 11), (6, 12), (11, 12),      # torso
    (11, 13), (13, 15),              # left leg
    (12, 14), (14, 16),              # right leg
]

stop_event = threading.Event()


def get_memory_mb():
    """Read current RSS memory in MB on Linux."""
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


class PoseRunner:
    """Unified wrapper so ONNX Runtime and NCNN run with identical settings."""

    def __init__(self, backend="onnx", num_threads=2):
        self.backend = backend.lower()
        self.num_threads = num_threads

        if self.backend == "onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = num_threads
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            self.session = ort.InferenceSession(
                ONNX_MODEL_PATH, opts, providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name

        elif self.backend == "ncnn":
            import ncnn

            self.ncnn = ncnn
            self.net = ncnn.Net()
            self.net.opt.use_vulkan_compute = False
            self.net.opt.num_threads = num_threads
            self.net.load_param(NCNN_PARAM_PATH)
            self.net.load_model(NCNN_BIN_PATH)
            self.in_name = self.net.input_names()[0]
            self.out_name = self.net.output_names()[0]
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def infer(self, img_lb_bgr):
        img_rgb = cv2.cvtColor(img_lb_bgr, cv2.COLOR_BGR2RGB)

        if self.backend == "onnx":
            blob = img_rgb.astype(np.float32) / 255.0
            blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]
            return self.session.run(None, {self.input_name: blob})[0]

        h, w = img_rgb.shape[:2]
        mat_in = self.ncnn.Mat.from_pixels(
            img_rgb, self.ncnn.Mat.PixelType.PIXEL_RGB, w, h
        )
        mat_in.substract_mean_normalize([], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])

        ex = self.net.create_extractor()
        ex.input(self.in_name, mat_in)
        _, mat_out = ex.extract(self.out_name)
        return np.array(mat_out)


def letterbox(img, new_shape=(320, 320), color=(114, 114, 114)):
    """Resize with aspect ratio preserved and pad to square."""
    shape = img.shape[:2]
    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    new_unpad = (int(round(shape[1] * ratio)), int(round(shape[0] * ratio)))
    dw = (new_shape[1] - new_unpad[0]) / 2.0
    dh = (new_shape[0] - new_unpad[1]) / 2.0

    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return img, ratio, (dw, dh)


def postprocess_pose(outputs, orig_shape, ratio, pad, conf_thres=0.5, iou_thres=0.45):
    """Filter low-confidence detections, run NMS, and map coords back to original frame."""
    preds = np.squeeze(outputs)
    if preds.ndim == 2 and preds.shape[0] == 56 and preds.shape[1] != 56:
        preds = preds.T

    scores = preds[:, 4]
    mask = scores > conf_thres
    preds = preds[mask]
    scores = scores[mask]

    if len(preds) == 0:
        return []

    # Convert center (cx, cy, w, h) to top-left (x, y, w, h) for OpenCV NMS
    boxes_xywh = preds[:, :4].copy()
    boxes_xywh[:, 0] -= boxes_xywh[:, 2] / 2.0
    boxes_xywh[:, 1] -= boxes_xywh[:, 3] / 2.0

    indices = cv2.dnn.NMSBoxes(
        bboxes=boxes_xywh.tolist(),
        scores=scores.tolist(),
        score_threshold=conf_thres,
        nms_threshold=iou_thres,
    )

    if len(indices) == 0:
        return []

    indices = np.array(indices).flatten()
    orig_h, orig_w = orig_shape
    dw, dh = pad
    results = []

    for idx in indices:
        row = preds[idx]
        conf = float(row[4])

        x1, y1, w, h = boxes_xywh[idx]
        x2, y2 = x1 + w, y1 + h
        x1 = np.clip((x1 - dw) / ratio, 0, orig_w)
        y1 = np.clip((y1 - dh) / ratio, 0, orig_h)
        x2 = np.clip((x2 - dw) / ratio, 0, orig_w)
        y2 = np.clip((y2 - dh) / ratio, 0, orig_h)

        kpts = row[5:].reshape(17, 3).copy()
        kpts[:, 0] = np.clip((kpts[:, 0] - dw) / ratio, 0, orig_w)
        kpts[:, 1] = np.clip((kpts[:, 1] - dh) / ratio, 0, orig_h)

        results.append({
            "box": np.array([x1, y1, x2, y2]),
            "conf": conf,
            "keypoints": kpts,
        })

    return results


def is_arm_raised(keypoints, kp_conf_thres=KP_CONF_THRES):
    """Check single-frame pose geometry to see if either hand is clearly raised."""
    kpts = keypoints[:, :2]
    kpts_conf = keypoints[:, 2]

    l_sh_conf, r_sh_conf = kpts_conf[5], kpts_conf[6]
    l_el_conf, r_el_conf = kpts_conf[7], kpts_conf[8]
    l_wr_conf, r_wr_conf = kpts_conf[9], kpts_conf[10]

    # Need at least one visible shoulder as a scale/position anchor
    if l_sh_conf <= kp_conf_thres and r_sh_conf <= kp_conf_thres:
        return False

    if l_sh_conf > kp_conf_thres and r_sh_conf > kp_conf_thres:
        dx_sh = kpts[5, 0] - kpts[6, 0]
        dy_sh = kpts[5, 1] - kpts[6, 1]
        shoulder_dist = max(float(np.sqrt(dx_sh**2 + dy_sh**2)), 20.0)
        shoulder_avg_y = (kpts[5, 1] + kpts[6, 1]) / 2.0
        head_center_x = (kpts[5, 0] + kpts[6, 0]) / 2.0
    elif l_sh_conf > kp_conf_thres:
        shoulder_dist = 60.0
        shoulder_avg_y = kpts[5, 1]
        head_center_x = kpts[5, 0]
    else:
        shoulder_dist = 60.0
        shoulder_avg_y = kpts[6, 1]
        head_center_x = kpts[6, 0]

    head_kp_indices = [0, 1, 2, 3, 4]
    valid_head_y = [
        kpts[idx, 1]
        for idx in head_kp_indices
        if kpts_conf[idx] > kp_conf_thres and (kpts[idx, 0] > 1e-3 or kpts[idx, 1] > 1e-3)
    ]
    valid_head_x = [
        kpts[idx, 0]
        for idx in head_kp_indices
        if kpts_conf[idx] > kp_conf_thres and (kpts[idx, 0] > 1e-3 or kpts[idx, 1] > 1e-3)
    ]

    if valid_head_x:
        head_center_x = float(np.mean(valid_head_x))

    head_top_y = (
        min(valid_head_y) - 0.15 * shoulder_dist
        if valid_head_y
        else shoulder_avg_y - 0.65 * shoulder_dist
    )

    # Ignore false positives when both hands are holding/covering the head
    if l_wr_conf > kp_conf_thres and r_wr_conf > kp_conf_thres:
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
        if wr_conf <= kp_conf_thres or sh_conf <= kp_conf_thres:
            return False
        wrist_x, wrist_y = kpts[wrist_idx, 0], kpts[wrist_idx, 1]
        shoulder_y = kpts[shoulder_idx, 1]

        # Image Y grows downward, so higher means smaller Y
        if wrist_y >= (head_top_y - ARM_RAISE_HEAD_MARGIN * shoulder_dist):
            return False
        if wrist_y >= (shoulder_y - 0.60 * shoulder_dist):
            return False
        if el_conf > kp_conf_thres:
            if wrist_y >= (kpts[elbow_idx, 1] - ARM_RAISE_ELBOW_MARGIN * shoulder_dist):
                return False

        # Ignore a single hand resting directly on top of the head
        if (
            abs(wrist_x - head_center_x) < 0.35 * shoulder_dist
            and wrist_y > (head_top_y - 0.35 * shoulder_dist)
        ):
            return False
        return True

    left_raised = _check_arm(9, 7, 5, l_wr_conf, l_el_conf, l_sh_conf)
    right_raised = _check_arm(10, 8, 6, r_wr_conf, r_el_conf, r_sh_conf)
    return left_raised or right_raised


def select_target_person(poses, frame_center_x):
    """Pick the waving person closest to the horizontal center of the frame."""
    candidates = []
    for idx, pose in enumerate(poses):
        if is_arm_raised(pose["keypoints"]):
            box = pose["box"]
            box_cx = (box[0] + box[2]) / 2.0
            candidates.append((abs(box_cx - frame_center_x), idx, pose))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        return candidates[0][1], candidates[0][2], True

    return 0, poses[0], False


def draw_detection_box(img, box, score, color=COLOR_AMBER, label_prefix="Person"):
    """Draw corner brackets, subtle ROI tint, and confidence tag."""
    h_img, w_img = img.shape[:2]
    x1 = max(0, min(int(box[0]), w_img - 1))
    y1 = max(0, min(int(box[1]), h_img - 1))
    x2 = max(x1 + 1, min(int(box[2]), w_img))
    y2 = max(y1 + 1, min(int(box[3]), h_img))

    box_w, box_h = x2 - x1, y2 - y1
    bracket_len = int(min(box_w, box_h) * 0.15)

    # Blend only inside the bounding box ROI to avoid copying the whole frame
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
    cv2.rectangle(img, (x1, tag_y1), (x1 + lw + 12, tag_y1 + lh + 8), color, -1)
    cv2.putText(img, label, (x1 + 6, tag_y1 + lh + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1, cv2.LINE_AA)


def draw_skeleton(img, keypoints, kp_conf_thres=KP_CONF_THRES):
    """Draw COCO bones and joint dots."""
    kpts = keypoints[:, :2]
    kpts_conf = keypoints[:, 2]

    for pt1_idx, pt2_idx in SKELETON_CONNECTIONS:
        if kpts_conf[pt1_idx] > kp_conf_thres and kpts_conf[pt2_idx] > kp_conf_thres:
            p1 = (int(kpts[pt1_idx, 0]), int(kpts[pt1_idx, 1]))
            p2 = (int(kpts[pt2_idx, 0]), int(kpts[pt2_idx, 1]))
            cv2.line(img, p1, p2, COLOR_NEON_BLUE, 2, cv2.LINE_AA)

    for pt_idx in range(len(kpts)):
        if kpts_conf[pt_idx] > kp_conf_thres:
            center = (int(kpts[pt_idx, 0]), int(kpts[pt_idx, 1]))
            cv2.circle(img, center, 4, COLOR_NEON_PINK, -1, cv2.LINE_AA)
            cv2.circle(img, center, 6, COLOR_WHITE, 1, cv2.LINE_AA)


def draw_hud(img, backend, ai_latency_ms, ai_fps, ui_fps, num_persons, gesture_active):
    """Draw small telemetry overlay in the top-left corner."""
    hud_x, hud_y, hud_w, hud_h = 10, 10, 265, 148
    roi = img[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w]
    bg = np.full(roi.shape, COLOR_DARK_GRAY, dtype=np.uint8)
    cv2.addWeighted(bg, 0.65, roi, 0.35, 0, roi)

    cv2.rectangle(img, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), COLOR_EMERALD, 1, cv2.LINE_AA)
    cv2.putText(img, f"YOLOv11-POSE ({backend.upper()})", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, COLOR_EMERALD, 1, cv2.LINE_AA)
    cv2.line(img, (20, 38), (hud_x + hud_w - 10, 38), COLOR_EMERALD, 1)

    cv2.putText(img, f"Stream UI : {ui_fps:.1f} FPS", (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, f"AI Rate   : {ai_fps:.1f} FPS ({ai_latency_ms:.0f} ms)", (20, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_WHITE, 1, cv2.LINE_AA)

    gest_color = COLOR_EMERALD if gesture_active else COLOR_WHITE
    gest_str = "Gesture   : TRIGGERED" if gesture_active else "Gesture   : WAITING"
    cv2.putText(img, gest_str, (20, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.42, gest_color, 1, cv2.LINE_AA)
    cv2.putText(img, f"Detections: {num_persons}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_WHITE, 1, cv2.LINE_AA)


# Shared state between camera reader, AI thread, and MJPEG server
state_lock = threading.Lock()
latest_raw_frame = None
latest_frame_id = 0

latest_detections = {
    "poses": [],
    "target_idx": -1,
    "raw_waving": False,
    "gesture_active": False,
    "ai_latency": 0.0,
    "ai_fps": 0.0,
}

stream_cond = threading.Condition()
latest_jpeg = None
latest_jpeg_seq = 0

benchmark_stats = {
    "e2e_latencies": [],    # preprocess + inference + postprocess
    "infer_latencies": [],  # pure model forward pass only
    "max_ram": 0.0,
}


class MJPEGHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/result":
            self.send_response(404)
            self.end_headers()
            return

        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.end_headers()

        last_sent_seq = -1
        try:
            while not stop_event.is_set():
                with stream_cond:
                    stream_cond.wait_for(
                        lambda: latest_jpeg_seq != last_sent_seq or stop_event.is_set(),
                        timeout=0.5,
                    )
                    if stop_event.is_set():
                        break
                    data = latest_jpeg
                    last_sent_seq = latest_jpeg_seq

                if data is not None:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass


def camera_reader_worker():
    """Continuously read from the integrated camera so latest_raw_frame stays fresh."""
    global latest_raw_frame, latest_frame_id

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    while not stop_event.is_set():
        if not cap.isOpened():
            time.sleep(1.0)
            cap.open(CAMERA_INDEX)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            continue

        ret, frame = cap.read()
        if not ret:
            cap.release()
            time.sleep(0.5)
            continue

        with state_lock:
            latest_raw_frame = frame
            latest_frame_id += 1

    cap.release()


def ai_inference_worker(runner):
    """Run pose inference and gesture smoothing on the latest available frame."""
    gesture_buffer = deque(maxlen=GESTURE_BUFFER_SIZE)
    ema_ai_fps = 0.0
    last_processed_id = -1
    frame_count = 0

    while not stop_event.is_set():
        with state_lock:
            if latest_raw_frame is None or latest_frame_id == last_processed_id:
                frame = None
            else:
                frame = latest_raw_frame.copy()
                last_processed_id = latest_frame_id

        if frame is None:
            time.sleep(0.005)
            continue

        t0 = time.perf_counter()
        img_lb, ratio, pad = letterbox(frame, new_shape=(IMG_SIZE, IMG_SIZE))

        t_infer_start = time.perf_counter()
        outputs = runner.infer(img_lb)
        t_infer_ms = (time.perf_counter() - t_infer_start) * 1000.0

        valid_poses = postprocess_pose(
            outputs,
            orig_shape=frame.shape[:2],
            ratio=ratio,
            pad=pad,
            conf_thres=CONF_THRES,
            iou_thres=IOU_THRES,
        )
        t_e2e_ms = (time.perf_counter() - t0) * 1000.0

        orig_w = frame.shape[1]
        raw_waving = False
        target_idx = -1

        if valid_poses:
            target_idx, _, raw_waving = select_target_person(valid_poses, frame_center_x=orig_w / 2.0)
            gesture_buffer.append(raw_waving)
        else:
            gesture_buffer.append(False)

        gesture_active = sum(gesture_buffer) >= GESTURE_TRIGGER_THRESH

        inst_fps = 1000.0 / max(t_e2e_ms, 1e-3)
        ema_ai_fps = inst_fps if ema_ai_fps == 0.0 else (0.9 * ema_ai_fps + 0.1 * inst_fps)

        with state_lock:
            latest_detections["poses"] = valid_poses
            latest_detections["target_idx"] = target_idx
            latest_detections["raw_waving"] = raw_waving
            latest_detections["gesture_active"] = gesture_active
            latest_detections["ai_latency"] = t_e2e_ms
            latest_detections["ai_fps"] = ema_ai_fps

        frame_count += 1
        current_ram = get_memory_mb()

        # Exclude initial warmup frames so cold-start allocation doesn't bias averages
        if frame_count > WARMUP_FRAMES:
            benchmark_stats["e2e_latencies"].append(t_e2e_ms)
            benchmark_stats["infer_latencies"].append(t_infer_ms)
            if current_ram > benchmark_stats["max_ram"]:
                benchmark_stats["max_ram"] = current_ram

        if frame_count % 10 == 0:
            tag = "WARMUP" if frame_count <= WARMUP_FRAMES else f"Frame {frame_count}"
            print(
                f"[{runner.backend.upper()}] {tag} | "
                f"Infer: {t_infer_ms:.1f} ms | E2E: {t_e2e_ms:.1f} ms ({ema_ai_fps:.1f} FPS) | "
                f"RAM: {current_ram:.1f} MB | Poses: {len(valid_poses)} | HandRaised: {gesture_active}"
            )


def handle_sigint(sig, frame):
    print("\nShutting down...")
    stop_event.set()
    with stream_cond:
        stream_cond.notify_all()


def main():
    global latest_jpeg, latest_jpeg_seq

    parser = argparse.ArgumentParser(description="YOLOv11-Pose integrated camera benchmark (ONNX vs NCNN)")
    parser.add_argument("--backend", choices=["onnx", "ncnn"], default="onnx", help="Inference runtime")
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS, help="CPU threads for inference")
    args = parser.parse_args()

    signal.signal(signal.SIGINT, handle_sigint)
    signal.signal(signal.SIGTERM, handle_sigint)

    runner = PoseRunner(backend=args.backend, num_threads=args.threads)

    httpd = ThreadingHTTPServer((STREAM_HOST, STREAM_PORT), MJPEGHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"MJPEG stream ready at: http://{STREAM_HOST}:{STREAM_PORT}/result")
    print(
        f"System: {platform.machine()} ({os.cpu_count()} logical CPUs) | "
        f"Camera: {CAMERA_INDEX} | Backend: {args.backend} | Threads: {args.threads}"
    )

    cam_thread = threading.Thread(target=camera_reader_worker, daemon=True)
    ai_thread = threading.Thread(target=ai_inference_worker, args=(runner,), daemon=True)
    cam_thread.start()
    ai_thread.start()

    frame_interval = 1.0 / TARGET_UI_FPS
    ema_ui_fps = TARGET_UI_FPS

    # Render loop: overlays latest AI results onto the live camera feed at ~30 FPS
    while not stop_event.is_set():
        t_start = time.perf_counter()

        with state_lock:
            if latest_raw_frame is None:
                raw_frame = None
            else:
                raw_frame = latest_raw_frame.copy()
                poses = latest_detections["poses"]
                target_idx = latest_detections["target_idx"]
                raw_waving = latest_detections["raw_waving"]
                gesture_active = latest_detections["gesture_active"]
                ai_latency = latest_detections["ai_latency"]
                ai_fps = latest_detections["ai_fps"]

        if raw_frame is None:
            time.sleep(0.01)
            continue

        for idx, pose in enumerate(poses):
            is_waving_target = (idx == target_idx) and raw_waving
            box_color = COLOR_EMERALD if is_waving_target else COLOR_AMBER
            label_prefix = "Target (Waving)" if is_waving_target else "Person"

            draw_detection_box(raw_frame, pose["box"], pose["conf"], color=box_color, label_prefix=label_prefix)
            draw_skeleton(raw_frame, pose["keypoints"])

        draw_hud(
            raw_frame,
            backend=args.backend,
            ai_latency_ms=ai_latency,
            ai_fps=ai_fps,
            ui_fps=ema_ui_fps,
            num_persons=len(poses),
            gesture_active=gesture_active,
        )

        h, w = raw_frame.shape[:2]
        if w > STREAM_WIDTH:
            new_h = int(h * (STREAM_WIDTH / w))
            stream_img = cv2.resize(raw_frame, (STREAM_WIDTH, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            stream_img = raw_frame

        _, jpeg_buf = cv2.imencode(".jpg", stream_img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        with stream_cond:
            latest_jpeg = jpeg_buf.tobytes()
            latest_jpeg_seq += 1
            stream_cond.notify_all()

        if SHOW_WINDOW:
            cv2.imshow("YOLOv11 Hand Raise Detection", raw_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_event.set()
                break

        elapsed = time.perf_counter() - t_start
        sleep_time = frame_interval - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

        total_dt = time.perf_counter() - t_start
        inst_ui_fps = 1.0 / max(total_dt, 1e-4)
        ema_ui_fps = 0.9 * ema_ui_fps + 0.1 * inst_ui_fps

    httpd.shutdown()
    if SHOW_WINDOW:
        cv2.destroyAllWindows()

    e2e = np.array(benchmark_stats["e2e_latencies"], dtype=np.float64)
    inf = np.array(benchmark_stats["infer_latencies"], dtype=np.float64)
    if len(e2e) > 0:
        print(f"\n=== BENCHMARK ({args.backend.upper()} | {args.threads} threads | {platform.machine()}) ===")
        print(f"Measured frames  : {len(e2e)} (after {WARMUP_FRAMES} warmup)")
        print(
            f"Forward pass     : avg {inf.mean():.2f} ms | "
            f"p50 {np.percentile(inf, 50):.2f} ms | p95 {np.percentile(inf, 95):.2f} ms"
        )
        print(
            f"End-to-end AI    : avg {e2e.mean():.2f} ms (~{1000.0 / e2e.mean():.2f} FPS) | "
            f"p50 {np.percentile(e2e, 50):.2f} ms | p95 {np.percentile(e2e, 95):.2f} ms"
        )
        if benchmark_stats["max_ram"] > 0:
            print(f"Peak RSS RAM     : {benchmark_stats['max_ram']:.2f} MB")


if __name__ == "__main__":
    main()