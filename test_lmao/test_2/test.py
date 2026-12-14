import os

# Lock threading
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import argparse
import ctypes
import gc
import resource
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import ncnn
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except OSError:
    _LIBC = None


def _get_rss_mb():
    """Return current process physical RAM (RSS) in MB."""
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            rss_pages = int(f.read().split()[1])
        return (rss_pages * _PAGE_SIZE) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _get_peak_rss_mb():
    """Return kernel-tracked peak RSS (ru_maxrss) in MB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _trim_memory():
    """Run Python GC and ask glibc to release free heap pages."""
    gc.collect()
    if _LIBC is not None and hasattr(_LIBC, "malloc_trim"):
        _LIBC.malloc_trim(0)


def _apply_hardware_limits(cpu_core, max_ram_mb):
    """Pin process to 1 CPU core and cap heap data segment below max_ram_mb."""
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {cpu_core})
        except OSError as exc:
            print(f"[WARN] Could not pin to CPU core {cpu_core}: {exc}")

    limit_bytes = max_ram_mb * 1024 * 1024
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
        target = limit_bytes if hard == resource.RLIM_INFINITY else min(limit_bytes, hard)
        resource.setrlimit(resource.RLIMIT_DATA, (target, hard if hard != resource.RLIM_INFINITY else target))
    except (ValueError, resource.error) as exc:
        print(f"[WARN] Could not set RLIMIT_DATA={max_ram_mb}MB: {exc}")


class _MJPEGStreamServer:
    """Lightweight single-frame-buffer MJPEG HTTP server for headless HUD viewing."""

    def __init__(self, port, jpeg_quality=70, max_width=640):
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self._clients = 0
        self._running = True
        self._quality = jpeg_quality
        self._max_width = max_width
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    body = (
                        b"<html><body style='margin:0;background:#111;display:flex;"
                        b"justify-content:center;align-items:center;height:100vh'>"
                        b"<img src='/stream.mjpg' style='max-width:100%;max-height:100%'/>"
                        b"</body></html>"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path != "/stream.mjpg":
                    self.send_error(404)
                    return

                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()

                with parent._cond:
                    parent._clients += 1
                last_seq = -1
                try:
                    while parent._running:
                        with parent._cond:
                            if not parent._cond.wait_for(
                                lambda: (not parent._running)
                                or (parent._seq != last_seq and parent._jpeg is not None),
                                timeout=1.0,
                            ):
                                continue
                            if not parent._running:
                                break
                            jpg = parent._jpeg
                            last_seq = parent._seq
                        hdr = (
                            f"--FRAME\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpg)}\r\n\r\n"
                        ).encode("ascii")
                        self.wfile.write(hdr)
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with parent._cond:
                        parent._clients = max(0, parent._clients - 1)

            def log_message(self, format, *args):
                return

        self._server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        print(f"[STREAM] MJPEG HUD live at http://0.0.0.0:{port}/ (stream: /stream.mjpg)")

    def update_frame(self, frame_bgr):
        with self._cond:
            if self._clients <= 0:
                return
        h, w = frame_bgr.shape[:2]
        if self._max_width > 0 and w > self._max_width:
            nh = max(1, int(round(h * (self._max_width / float(w)))))
            out_frame = cv2.resize(frame_bgr, (self._max_width, nh), interpolation=cv2.INTER_LINEAR)
        else:
            out_frame = frame_bgr
        ok, buf = cv2.imencode(".jpg", out_frame, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
        if ok:
            with self._cond:
                self._jpeg = buf.tobytes()
                self._seq += 1
                self._cond.notify_all()

    def close(self):
        with self._cond:
            self._running = False
            self._cond.notify_all()
        self._server.shutdown()
        self._server.server_close()


class _HTTPMJPEGReader:
    """Low-latency direct HTTP/HTTPS MJPEG reader keeping only the newest raw JPEG."""

    def __init__(self, url, initial_resp=None, timeout=8.0):
        self._url = url
        self._timeout = timeout
        self._initial_resp = initial_resp
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self._last_seq = -1
        self._running = True
        self._resp = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _open_stream(self):
        req = urllib.request.Request(
            self._url,
            headers={
                "User-Agent": "WaveDetector/1.0",
                "ngrok-skip-browser-warning": "true",
                "Connection": "keep-alive",
                "Cache-Control": "no-cache",
            },
        )
        return urllib.request.urlopen(req, timeout=self._timeout)

    def _loop(self):
        buf = bytearray()
        last_warn = 0.0
        while self._running:
            resp = None
            try:
                if self._initial_resp is not None:
                    resp = self._initial_resp
                    self._initial_resp = None
                else:
                    resp = self._open_stream()
                self._resp = resp
                buf.clear()

                while self._running:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)

                    # Extract all complete JPEGs in buffer and keep only the newest one
                    latest_jpg = None
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi < 0:
                            if len(buf) > 2:
                                del buf[:-2]
                            break
                        if soi > 0:
                            del buf[:soi]
                        eoi = buf.find(b"\xff\xd9", 2)
                        if eoi < 0:
                            if len(buf) > 4 * 1024 * 1024:
                                buf.clear()
                            break
                        latest_jpg = bytes(buf[: eoi + 2])
                        del buf[: eoi + 2]

                    if latest_jpg is not None:
                        with self._cond:
                            self._jpeg = latest_jpg
                            self._seq += 1
                            self._cond.notify_all()
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if self._running:
                    now = time.perf_counter()
                    if now - last_warn >= 3.0:
                        print(f"[WARN] MJPEG stream reconnect ({exc})")
                        last_warn = now
                    time.sleep(0.5)
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
                self._resp = None

    def read(self, timeout=5.0):
        deadline = time.perf_counter() + timeout
        while self._running:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                return False, None
            with self._cond:
                if not self._cond.wait_for(
                    lambda: (not self._running)
                    or (self._seq != self._last_seq and self._jpeg is not None),
                    timeout=min(rem, 0.5),
                ):
                    continue
                if not self._running:
                    return False, None
                jpg = self._jpeg
                self._last_seq = self._seq
            arr = np.frombuffer(jpg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                return True, frame
        return False, None

    def release(self):
        with self._cond:
            self._running = False
            self._cond.notify_all()
        resp = self._resp
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        self._thread.join(timeout=1.5)


class _OpenCVLatestFrameReader:
    """Background grabber for camera/RTSP sources that always exposes only the latest frame."""

    def __init__(self, cap):
        self._cap = cap
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._last_seq = -1
        self._running = True
        self._eof = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        fail_streak = 0
        while self._running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                fail_streak += 1
                if fail_streak >= 15:
                    with self._cond:
                        self._eof = True
                        self._cond.notify_all()
                    break
                time.sleep(0.02)
                continue
            fail_streak = 0
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout=5.0):
        deadline = time.perf_counter() + timeout
        while self._running:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                return False, None
            with self._cond:
                if not self._cond.wait_for(
                    lambda: (not self._running)
                    or self._eof
                    or (self._seq != self._last_seq and self._frame is not None),
                    timeout=min(rem, 0.5),
                ):
                    continue
                if (not self._running) or (self._eof and self._seq == self._last_seq):
                    return False, None
                frame = self._frame
                self._last_seq = self._seq
            return True, frame
        return False, None

    def release(self):
        with self._cond:
            self._running = False
            self._cond.notify_all()
        self._thread.join(timeout=1.5)
        self._cap.release()


def _create_live_reader(source, is_cam):
    """Create the lowest-latency latest-frame reader for cameras and network streams."""
    if is_cam:
        cap = cv2.VideoCapture(int(source), cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(source))
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        assert cap.isOpened(), f"Could not open camera: {source}"
        return _OpenCVLatestFrameReader(cap), float(cap.get(cv2.CAP_PROP_FPS) or 15.0)

    if source.startswith(("http://", "https://")):
        try:
            req = urllib.request.Request(
                source,
                headers={
                    "User-Agent": "WaveDetector/1.0",
                    "ngrok-skip-browser-warning": "true",
                    "Connection": "keep-alive",
                    "Cache-Control": "no-cache",
                },
            )
            resp = urllib.request.urlopen(req, timeout=8.0)
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "multipart" in ctype or "jpeg" in ctype or "mjpeg" in ctype:
                print(f"[INPUT] Direct low-latency HTTP MJPEG reader ({ctype or 'mjpeg'})")
                return _HTTPMJPEGReader(source, initial_resp=resp), 15.0
            resp.close()
        except Exception as exc:
            print(f"[WARN] Direct HTTP MJPEG probe failed ({exc}); falling back to OpenCV.")

    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "fflags;nobuffer|flags;low_delay|probesize;32|analyzeduration;0",
    )
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    assert cap.isOpened(), f"Could not open source: {source}"
    print("[INPUT] OpenCV background latest-frame reader")
    return _OpenCVLatestFrameReader(cap), float(cap.get(cv2.CAP_PROP_FPS) or 15.0)


class NCNNYOLODetector:
    """1-thread NCNN YOLOX-Nano with zero-alloc letterbox and per-class geometric filtering."""

    def __init__(self, param_path, bin_path, input_w=320, input_h=192, threads=1):
        self.input_w = input_w
        self.input_h = input_h
        self.strides = (8, 16, 32)
        self._canvas = np.full((input_h, input_w, 3), 114, dtype=np.uint8)
        self._grids, self._expanded_strides = self._generate_grids()

        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_packed = True
        self.net.opt.lightmode = True
        self.net.opt.num_threads = threads
        assert self.net.load_param(str(param_path)) == 0, f"Failed to load {param_path}"
        assert self.net.load_model(str(bin_path)) == 0, f"Failed to load {bin_path}"
        self.in_name = self.net.input_names()[0]
        self.out_name = self.net.output_names()[0]

    def _generate_grids(self):
        grids, expanded_strides = [], []
        for stride in self.strides:
            hsize, wsize = self.input_h // stride, self.input_w // stride
            yv, xv = np.meshgrid(np.arange(hsize), np.arange(wsize), indexing="ij")
            grid = np.stack((xv, yv), axis=2).reshape(-1, 2).astype(np.float32)
            grids.append(grid)
            expanded_strides.append(np.full((grid.shape[0], 1), stride, dtype=np.float32))
        return np.concatenate(grids, axis=0), np.concatenate(expanded_strides, axis=0)

    def _letterbox(self, img_bgr):
        h, w = img_bgr.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        left = (self.input_w - nw) // 2
        top = (self.input_h - nh) // 2

        self._canvas.fill(114)
        cv2.resize(
            img_bgr,
            (nw, nh),
            dst=self._canvas[top : top + nh, left : left + nw],
            interpolation=cv2.INTER_LINEAR,
        )
        return self._canvas, scale, left, top

    @staticmethod
    def _box_ok(cid, x1, y1, x2, y2):
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 1e-4 or bh <= 1e-4:
            return False
        area = bw * bh
        ar = bh / bw
        if cid == 0:  # person
            return (bw >= 0.04) and (bh >= 0.08) and (area >= 0.004) and (0.35 <= ar <= 5.5)
        # hand
        return (bw >= 0.012) and (bh >= 0.012) and (area <= 0.30) and (0.25 <= ar <= 4.0)

    def predict(self, img_bgr, person_conf=0.45, hand_conf=0.22, iou_thres=0.45):
        h, w = img_bgr.shape[:2]
        canvas, scale, pad_left, pad_top = self._letterbox(img_bgr)
        inv_sw = 1.0 / (scale * w)
        inv_sh = 1.0 / (scale * h)

        # YOLOX expects raw BGR in [0, 255] (no RGB swap, no /255 normalization)
        mat_in = ncnn.Mat.from_pixels(
            canvas, ncnn.Mat.PixelType.PIXEL_BGR, self.input_w, self.input_h
        )

        ex = self.net.create_extractor()
        ex.input(self.in_name, mat_in)
        _, mat_out = ex.extract(self.out_name)
        out = np.asarray(mat_out, dtype=np.float32)

        if out.ndim == 3:
            out = out[0]
        if out.shape[0] == 7 and out.shape[1] != 7:
            out = out.T

        # Decode YOLOX anchor-free grid output: [dx, dy, dw, dh, obj, cls0, cls1]
        xy = (out[:, :2] + self._grids) * self._expanded_strides
        wh = np.exp(out[:, 2:4]) * self._expanded_strides
        obj_conf = out[:, 4]

        persons, hands = [], []
        for cid, c_thres in ((0, person_conf), (1, hand_conf)):
            confs = obj_conf * out[:, 5 + cid]
            mask = confs >= c_thres
            if not np.any(mask):
                continue

            f_xy = xy[mask]
            f_wh = wh[mask]
            filt_conf = confs[mask]

            x1 = np.clip(f_xy[:, 0] - f_wh[:, 0] * 0.5, 0.0, self.input_w)
            y1 = np.clip(f_xy[:, 1] - f_wh[:, 1] * 0.5, 0.0, self.input_h)
            x2 = np.clip(f_xy[:, 0] + f_wh[:, 0] * 0.5, 0.0, self.input_w)
            y2 = np.clip(f_xy[:, 1] + f_wh[:, 1] * 0.5, 0.0, self.input_h)

            boxes_xywh = np.stack((x1, y1, x2 - x1, y2 - y1), axis=1).tolist()
            keep = cv2.dnn.NMSBoxes(boxes_xywh, filt_conf.tolist(), c_thres, iou_thres)
            if len(keep) == 0:
                continue

            target = persons if cid == 0 else hands
            for i in np.asarray(keep).reshape(-1):
                ox1 = float(np.clip((x1[i] - pad_left) * inv_sw, 0.0, 1.0))
                oy1 = float(np.clip((y1[i] - pad_top) * inv_sh, 0.0, 1.0))
                ox2 = float(np.clip((x2[i] - pad_left) * inv_sw, 0.0, 1.0))
                oy2 = float(np.clip((y2[i] - pad_top) * inv_sh, 0.0, 1.0))
                if self._box_ok(cid, ox1, oy1, ox2, oy2):
                    target.append((ox1, oy1, ox2, oy2))
        return persons, hands


class Wave1DCNNNumpy:
    """Pure NumPy, zero-matmul inference for Wave1DCNN"""

    def __init__(self, npz_path):
        w = np.load(str(npz_path))
        self.w1 = w["conv1.weight"].astype(np.float32)  # (16, 5, 3)
        self.b1 = w["conv1.bias"].astype(np.float32)    # (16,)
        self.w2 = w["conv2.weight"].astype(np.float32)  # (16, 16, 3)
        self.b2 = w["conv2.bias"].astype(np.float32)    # (16,)
        self.fc_w = w["fc.weight"].reshape(-1).astype(np.float32)  # (32,)
        self.fc_b = float(w["fc.bias"].reshape(-1)[0])

        # Reusable tiny buffers (no per-frame heap churn)
        self._x_pad = np.zeros((5, 14), dtype=np.float32)
        self._h1 = np.zeros((16, 12), dtype=np.float32)
        self._h1_pad = np.zeros((16, 16), dtype=np.float32)
        self._h2 = np.zeros((16, 12), dtype=np.float32)
        self._feat = np.zeros(32, dtype=np.float32)

    def predict_proba(self, x_12x5):
        self._x_pad.fill(0.0)
        self._x_pad[:, 1:13] = x_12x5.T

        # Conv1 (k=3, pad=1, dilation=1) via shifted slices
        self._h1[:] = self.b1[:, None]
        for k in range(3):
            self._h1 += np.sum(self.w1[:, :, k : k + 1] * self._x_pad[None, :, k : k + 12], axis=1)
        np.maximum(self._h1, 0.0, out=self._h1)

        # Conv2 (k=3, pad=2, dilation=2)
        self._h1_pad.fill(0.0)
        self._h1_pad[:, 2:14] = self._h1
        self._h2[:] = self.b2[:, None]
        for k, s in ((0, 0), (1, 2), (2, 4)):
            self._h2 += np.sum(self.w2[:, :, k : k + 1] * self._h1_pad[None, :, s : s + 12], axis=1)
        np.maximum(self._h2, 0.0, out=self._h2)

        # Global mean + max pool -> scalar logit
        self._feat[:16] = self._h2.mean(axis=1)
        self._feat[16:] = self._h2.max(axis=1)
        logit = float(np.sum(self.fc_w * self._feat)) + self.fc_b
        logit = -20.0 if logit < -20.0 else (20.0 if logit > 20.0 else logit)
        return 1.0 / (1.0 + float(np.exp(-logit)))


def box_iou(a, b):
    ix1 = a[0] if a[0] > b[0] else b[0]
    iy1 = a[1] if a[1] > b[1] else b[1]
    ix2 = a[2] if a[2] < b[2] else b[2]
    iy2 = a[3] if a[3] < b[3] else b[3]
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def smooth_1d(v):
    """Khử jitter nhẹ bằng kernel [0.25, 0.5, 0.25] để hợp phân phối sóng trơn của mock 1D-CNN."""
    out = v.copy()
    out[1:-1] = 0.25 * v[:-2] + 0.5 * v[1:-1] + 0.25 * v[2:]
    return out


def kinematic_metrics(feat_12x5, eps=0.008):
    xr = feat_12x5[:, 0]
    yr = feat_12x5[:, 1]
    dx = feat_12x5[:, 2]
    dy = feat_12x5[:, 3]

    med_yr = float(np.median(yr))
    ptp_x = float(np.ptp(xr))
    ptp_y = float(np.ptp(yr))
    amp = max(ptp_x, ptp_y)

    def reversals(v):
        sig = np.sign(v[np.abs(v) > eps])
        return int(np.sum(sig[1:] != sig[:-1])) if len(sig) >= 2 else 0

    rev = max(reversals(dx), reversals(dy))
    return med_yr, amp, rev


def new_hand_slot():
    return {
        "hist": deque(maxlen=12),
        "abs_xy": None,
        "abs_vel": (0.0, 0.0),
        "last_sc": 0.16,
        "missed": 99,
        "prob": 0.0,
        "prob_ema": 0.0,
        "waving": False,
        "stage": 0,
        "hit_streak": 0,
        "miss_streak": 0,
    }


class CrowdPersonWaveTracker:
    """Crowd-safe person tracker with 2-slot 3-pass hand ownership and 2-stage MVP wave logic."""

    def __init__(
        self,
        wave_clf,
        wave_high=0.70,
        wave_low=0.35,
        wave_hold=0.30,
        confirm_frames=2,
        max_person_missed=8,
    ):
        self.wave_clf = wave_clf
        self.wave_high = wave_high
        self.wave_low = wave_low
        self.wave_hold = wave_hold
        self.confirm_frames = confirm_frames
        self.max_person_missed = max_person_missed
        self.next_id = 0
        self.tracks = {}
        self._feat_buf = np.zeros((12, 5), dtype=np.float32)

    @staticmethod
    def _predict_person_box(tr):
        x1, y1, x2, y2 = tr["raw_box"]
        vx, vy = tr["vel"]
        return (x1 + vx, y1 + vy, x2 + vx, y2 + vy)

    @staticmethod
    def _smooth_person_box(prev_box, curr_box, alpha_pos=0.45, alpha_size=0.20):
        px1, py1, px2, py2 = prev_box
        cx1, cy1, cx2, cy2 = curr_box
        p_cx, p_cy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
        p_w, p_h = max(px2 - px1, 1e-4), max(py2 - py1, 1e-4)
        c_cx, c_cy = 0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2)
        c_w, c_h = max(cx2 - cx1, 1e-4), max(cy2 - cy1, 1e-4)

        s_cx = alpha_pos * c_cx + (1.0 - alpha_pos) * p_cx
        s_cy = alpha_pos * c_cy + (1.0 - alpha_pos) * p_cy
        s_w = alpha_size * c_w + (1.0 - alpha_size) * p_w
        s_h = alpha_size * c_h + (1.0 - alpha_size) * p_h
        return (s_cx - 0.5 * s_w, s_cy - 0.5 * s_h, s_cx + 0.5 * s_w, s_cy + 0.5 * s_h)

    @staticmethod
    def _in_reach_and_scale(p_box, h_box):
        pw = max(p_box[2] - p_box[0], 1e-4)
        ph = max(p_box[3] - p_box[1], 1e-4)
        hcx = 0.5 * (h_box[0] + h_box[2])
        hcy = 0.5 * (h_box[1] + h_box[3])
        if not (
            (p_box[0] - 0.35 * pw <= hcx <= p_box[2] + 0.35 * pw)
            and (p_box[1] - 0.32 * ph <= hcy <= p_box[3] + 0.15 * ph)
        ):
            return False, 0.0, 0.0

        hw = max(h_box[2] - h_box[0], 1e-4)
        hh = max(h_box[3] - h_box[1], 1e-4)
        sc = float(np.sqrt((hw * hh) / (pw * ph)))
        if not (0.04 <= sc <= 0.55):  # area ratio ~[0.0016, 0.30]
            return False, 0.0, 0.0

        pcx = 0.5 * (p_box[0] + p_box[2])
        pcy = 0.5 * (p_box[1] + p_box[3])
        torso_d = float(np.sqrt(((hcx - pcx) / pw) ** 2 + ((hcy - pcy) / ph) ** 2))
        return True, sc, torso_d

    def _match_persons(self, persons):
        # Greedy best-first match using velocity-predicted IoU + center proximity fallback
        pairs = []
        for p_idx, p_box in enumerate(persons):
            pcx = 0.5 * (p_box[0] + p_box[2])
            pcy = 0.5 * (p_box[1] + p_box[3])
            for tid, tr in self.tracks.items():
                pred = self._predict_person_box(tr)
                iou = box_iou(p_box, pred)
                if iou >= 0.22:
                    pairs.append((iou + 1.0, p_idx, tid))
                else:
                    pw = max(pred[2] - pred[0], 1e-4)
                    ph = max(pred[3] - pred[1], 1e-4)
                    tcx = 0.5 * (pred[0] + pred[2])
                    tcy = 0.5 * (pred[1] + pred[3])
                    cd = float(np.sqrt(((pcx - tcx) / pw) ** 2 + ((pcy - tcy) / ph) ** 2))
                    if cd <= 0.45:
                        pairs.append((1.0 - cd, p_idx, tid))
        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_p, matched_tids = set(), set()
        for _, p_idx, tid in pairs:
            if p_idx in matched_p or tid in matched_tids:
                continue
            matched_p.add(p_idx)
            matched_tids.add(tid)
            tr = self.tracks[tid]
            old_b = tr["raw_box"]
            new_b = persons[p_idx]
            dvx = 0.5 * ((new_b[0] + new_b[2]) - (old_b[0] + old_b[2]))
            dvy = 0.5 * ((new_b[1] + new_b[3]) - (old_b[1] + old_b[3]))
            # Damped velocity estimate for short occlusion resilience
            tr["vel"] = (0.4 * dvx + 0.4 * tr["vel"][0], 0.4 * dvy + 0.4 * tr["vel"][1])
            tr["raw_box"] = new_b
            tr["box"] = self._smooth_person_box(tr["box"], new_b)
            tr["missed"] = 0

        for p_idx, p_box in enumerate(persons):
            if p_idx in matched_p:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {
                "raw_box": p_box,
                "box": p_box,
                "vel": (0.0, 0.0),
                "missed": 0,
                "slots": [new_hand_slot(), new_hand_slot()],
            }
            matched_tids.add(tid)
        return matched_tids

    def _assign_hands_to_slots(self, matched_tids, hands):
        """
        3-pass global 1-to-1 hand ownership:
          Pass 1: Temporal lock to active hand slots (prevents crowd stealing)
          Pass 2: Primary slot (1 hand per person with 0 hands) + scale consistency
          Pass 3: Secondary slot (2nd hand for people raising both hands)
        """
        assignments = {}  # (tid, slot_idx) -> h_idx
        used_hands = set()
        used_slots = set()
        person_hand_count = {tid: 0 for tid in matched_tids}

        # Pass 1: Temporal continuity lock
        p1_cands = []
        for tid in matched_tids:
            tr = self.tracks[tid]
            p_box = tr["box"]
            pw = max(p_box[2] - p_box[0], 1e-4)
            ph = max(p_box[3] - p_box[1], 1e-4)
            for s_idx, slot in enumerate(tr["slots"]):
                if slot["abs_xy"] is None or slot["missed"] > 2:
                    continue
                pred_x = slot["abs_xy"][0] + 0.5 * slot["abs_vel"][0]
                pred_y = slot["abs_xy"][1] + 0.5 * slot["abs_vel"][1]
                for h_idx, h_box in enumerate(hands):
                    ok, sc, _ = self._in_reach_and_scale(p_box, h_box)
                    if not ok:
                        continue
                    hcx = 0.5 * (h_box[0] + h_box[2])
                    hcy = 0.5 * (h_box[1] + h_box[3])
                    rel_d = float(np.sqrt(((hcx - pred_x) / pw) ** 2 + ((hcy - pred_y) / ph) ** 2))
                    if rel_d <= 0.45:
                        cost = rel_d + 1.5 * abs(sc - slot["last_sc"])
                        p1_cands.append((cost, h_idx, tid, s_idx))
        p1_cands.sort(key=lambda x: x[0])

        for _, h_idx, tid, s_idx in p1_cands:
            if h_idx in used_hands or (tid, s_idx) in used_slots:
                continue
            used_hands.add(h_idx)
            used_slots.add((tid, s_idx))
            assignments[(tid, s_idx)] = h_idx
            person_hand_count[tid] += 1

        # Pass 2 (0->1 hand per person) then Pass 3 (1->2 hands per person)
        for target_count in (0, 1):
            cands = []
            for tid in matched_tids:
                if person_hand_count[tid] != target_count:
                    continue
                free_s = next((i for i in (0, 1) if (tid, i) not in used_slots), None)
                if free_s is None:
                    continue
                p_box = self.tracks[tid]["box"]
                for h_idx, h_box in enumerate(hands):
                    if h_idx in used_hands:
                        continue
                    ok, sc, torso_d = self._in_reach_and_scale(p_box, h_box)
                    if not ok:
                        continue
                    cost = torso_d + 2.0 * abs(sc - 0.16)
                    cands.append((cost, h_idx, tid, free_s))
            cands.sort(key=lambda x: x[0])

            for _, h_idx, tid, s_idx in cands:
                if h_idx in used_hands or person_hand_count[tid] != target_count:
                    continue
                used_hands.add(h_idx)
                used_slots.add((tid, s_idx))
                assignments[(tid, s_idx)] = h_idx
                person_hand_count[tid] += 1

        valid_hands = [(hands[h_idx], tid) for (tid, _), h_idx in assignments.items()]
        rejected_hands = [hands[i] for i in range(len(hands)) if i not in used_hands]
        return assignments, valid_hands, rejected_hands

    def _update_slot(self, slot, p_box, h_box):
        pw = max(p_box[2] - p_box[0], 1e-4)
        ph = max(p_box[3] - p_box[1], 1e-4)
        pcx = 0.5 * (p_box[0] + p_box[2])
        pcy = 0.5 * (p_box[1] + p_box[3])

        if h_box is not None:
            hcx = 0.5 * (h_box[0] + h_box[2])
            hcy = 0.5 * (h_box[1] + h_box[3])
            hw = max(h_box[2] - h_box[0], 1e-4)
            hh = max(h_box[3] - h_box[1], 1e-4)
            xr = (hcx - pcx) / pw
            yr = (hcy - pcy) / ph
            sc = float(np.sqrt((hw * hh) / (pw * ph)))

            if slot["abs_xy"] is not None and slot["missed"] <= 2:
                slot["abs_vel"] = (hcx - slot["abs_xy"][0], hcy - slot["abs_xy"][1])
            else:
                slot["abs_vel"] = (0.0, 0.0)
            slot["abs_xy"] = (hcx, hcy)
            slot["last_sc"] = sc
            slot["missed"] = 0
            slot["hist"].append((xr, yr, sc))
        else:
            slot["missed"] += 1
            if slot["missed"] <= 2 and len(slot["hist"]) >= 2:
                x1, y1, sc1 = slot["hist"][-1]
                x0, y0, _ = slot["hist"][-2]
                slot["hist"].append((x1 + 0.5 * (x1 - x0), y1 + 0.5 * (y1 - y0), sc1))
            elif slot["missed"] > 3:
                slot["hist"].clear()
                slot["abs_xy"] = None
                slot["abs_vel"] = (0.0, 0.0)

        if len(slot["hist"]) == 12:
            arr = np.asarray(slot["hist"], dtype=np.float32)
            xr = smooth_1d(arr[:, 0])
            yr = smooth_1d(arr[:, 1])
            sc = arr[:, 2]

            self._feat_buf[:, 0] = xr
            self._feat_buf[:, 1] = yr
            self._feat_buf[0, 2] = 0.0
            self._feat_buf[1:, 2] = xr[1:] - xr[:-1]
            self._feat_buf[0, 3] = 0.0
            self._feat_buf[1:, 3] = yr[1:] - yr[:-1]
            self._feat_buf[:, 4] = sc

            raw_prob = self.wave_clf.predict_proba(self._feat_buf)
            prob = 0.55 * raw_prob + 0.45 * slot["prob_ema"]
            slot["prob_ema"] = prob
            slot["prob"] = prob

            med_yr, amp, rev = kinematic_metrics(self._feat_buf, eps=0.008)

            # 3 tầng quyết định: S1 (CNN), S2 (Hybrid), S3 (Kinematic mạnh cho demo)
            s1 = (prob >= self.wave_high) and (amp >= 0.04)
            s2 = (
                (prob >= self.wave_low)
                and (med_yr <= 0.25)
                and ((amp >= 0.11 and rev >= 1) or (amp >= 0.05 and rev >= 2))
            )
            s3 = (med_yr <= 0.22) and (amp >= 0.09) and (rev >= 2)

            if s1 or s2 or s3:
                slot["hit_streak"] = min(4, slot["hit_streak"] + 1)
                slot["miss_streak"] = 0
                if slot["hit_streak"] >= self.confirm_frames or prob >= 0.70:
                    slot["waving"] = True
                    slot["stage"] = 1 if s1 else (2 if s2 else 3)
            elif slot["waving"] and (prob >= self.wave_hold or amp >= 0.035) and slot["miss_streak"] < 4:
                slot["miss_streak"] += 1
            else:
                # Suy hao dần thay vì đập thẳng về 0 ngay khi rớt 1 frame
                slot["hit_streak"] = max(0, slot["hit_streak"] - 1)
                slot["miss_streak"] = 0
                if slot["hit_streak"] == 0:
                    slot["waving"] = False
                    slot["stage"] = 0
        else:
            slot["prob"] = 0.0
            slot["prob_ema"] = 0.0
            slot["waving"] = False
            slot["stage"] = 0
            slot["hit_streak"] = 0

    def update(self, persons, hands):
        matched_tids = self._match_persons(persons)
        assignments, valid_hands, rejected_hands = self._assign_hands_to_slots(matched_tids, hands)

        results = []
        for tid in matched_tids:
            tr = self.tracks[tid]
            p_box = tr["box"]
            for s_idx in (0, 1):
                h_idx = assignments.get((tid, s_idx))
                h_box = hands[h_idx] if h_idx is not None else None
                self._update_slot(tr["slots"][s_idx], p_box, h_box)

            # Aggregate 2 hand slots -> 1 person decision (raising both hands = 1 waving person)
            best_slot = max(tr["slots"], key=lambda s: (int(s["waving"]), s["prob"]))
            results.append(
                {
                    "tid": tid,
                    "box": p_box,
                    "prob": best_slot["prob"],
                    "waving": best_slot["waving"],
                    "stage": best_slot["stage"],
                }
            )

        # Prune stale person tracks
        stale = []
        for tid, tr in self.tracks.items():
            if tid not in matched_tids:
                tr["missed"] += 1
                tr["vel"] = (tr["vel"][0] * 0.5, tr["vel"][1] * 0.5)
                if tr["missed"] > self.max_person_missed:
                    stale.append(tid)
        for tid in stale:
            del self.tracks[tid]

        return results, valid_hands, rejected_hands


def main():
    parser = argparse.ArgumentParser(description="Edge Wave Detector")
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--param", default="model.ncnn.param")
    parser.add_argument("--bin", default="model.ncnn.bin")
    parser.add_argument("--wave-npz", default="wave_1dcnn.npz", help="Converted NumPy weights")
    parser.add_argument("--person-conf", type=float, default=0.45)
    parser.add_argument("--hand-conf", type=float, default=0.22)
    parser.add_argument("--wave-high", type=float, default=0.70)
    parser.add_argument("--wave-low", type=float, default=0.35)
    parser.add_argument("--wave-hold", type=float, default=0.30)
    parser.add_argument("--confirm-frames", type=int, default=2)
    parser.add_argument("--out", default="", help="Optional output MP4 path")
    parser.add_argument("--no-gui", action="store_true", help="Headless mode for robot runtime")
    parser.add_argument("--stream-port", type=int, default=0, help="MJPEG HTTP stream port (0=off)")
    parser.add_argument("--stream-max-width", type=int, default=640, help="Max HUD stream width (0=original)")
    parser.add_argument("--cpu-core", type=int, default=0, help="CPU core index to pin process")
    parser.add_argument("--max-ram-mb", type=int, default=500, help="Soft/heap RAM limit in MB")
    args = parser.parse_args()

    _apply_hardware_limits(args.cpu_core, args.max_ram_mb)

    use_gui = (not args.no_gui) and bool(os.environ.get("DISPLAY"))
    if not args.no_gui and not use_gui:
        print("[WARN] No DISPLAY detected; disabling cv2.imshow GUI.")

    det = NCNNYOLODetector(args.param, args.bin, input_w=320, input_h=192, threads=1)
    wave_clf = Wave1DCNNNumpy(args.wave_npz)
    tracker = CrowdPersonWaveTracker(
        wave_clf,
        wave_high=args.wave_high,
        wave_low=args.wave_low,
        wave_hold=args.wave_hold,
        confirm_frames=args.confirm_frames,
    )

    is_cam = args.source.isdigit()
    is_net = args.source.startswith(("http://", "https://", "rtsp://", "rtmp://"))
    is_live = is_cam or is_net

    if is_live:
        cap, src_fps = _create_live_reader(args.source, is_cam)
    else:
        cap = cv2.VideoCapture(args.source)
        assert cap.isOpened(), f"Could not open source: {args.source}"
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    sample_stride = max(1, round(src_fps / 10.0))

    writer = None
    stream_srv = (
        _MJPEGStreamServer(args.stream_port, jpeg_quality=70, max_width=args.stream_max_width)
        if args.stream_port > 0
        else None
    )
    need_draw = bool(args.out) or use_gui or (stream_srv is not None)

    frame_idx = 0
    infer_frames = 0
    last_sample_t = 0.0
    last_tracks, valid_hands, rejected_hands = [], [], []
    ram_sum_mb = 0.0
    ram_samples = 0
    ram_peak_obs_mb = 0.0
    ram_warned = False
    read_fail_streak = 0
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if is_live and read_fail_streak < 5:
                    read_fail_streak += 1
                    continue
                if frame_idx == 0:
                    print(f"[WARN] Failed to read frame from source: {args.source}")
                break
            read_fail_streak = 0
            frame_idx += 1
            height, width = frame.shape[:2]
            if args.out and writer is None:
                writer = cv2.VideoWriter(
                    args.out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (width, height)
                )

            now = time.perf_counter()
            should_sample = (now - last_sample_t >= 0.095) if is_live else (frame_idx % sample_stride == 0)

            if should_sample:
                last_sample_t = now
                infer_frames += 1
                persons, hands = det.predict(
                    frame, person_conf=args.person_conf, hand_conf=args.hand_conf
                )
                last_tracks, valid_hands, rejected_hands = tracker.update(persons, hands)

                if not use_gui:
                    wavers = [t for t in last_tracks if t["waving"]]
                    if wavers:
                        summary = ", ".join(
                            f"ID={t['tid']}(S{t['stage']},{t['prob']:.2f},cx={(t['box'][0]+t['box'][2])*0.5:.2f})"
                            for t in wavers
                        )
                        print(f"[WAVE x{len(wavers)}] {summary}")

            rss_mb = _get_rss_mb()
            ram_sum_mb += rss_mb
            ram_samples += 1
            if rss_mb > ram_peak_obs_mb:
                ram_peak_obs_mb = rss_mb
            if rss_mb >= args.max_ram_mb:
                _trim_memory()
                rss_after = _get_rss_mb()
                if rss_after >= args.max_ram_mb and not ram_warned:
                    print(f"[WARN] RAM RSS ({rss_after:.1f} MB) reached limit ({args.max_ram_mb} MB); stopping.")
                    ram_warned = True
                    break

            if need_draw:
                for x1, y1, x2, y2 in rejected_hands:
                    cv2.rectangle(
                        frame,
                        (int(x1 * width), int(y1 * height)),
                        (int(x2 * width), int(y2 * height)),
                        (120, 120, 120), 1,
                    )
                for (x1, y1, x2, y2), owner_tid in valid_hands:
                    cv2.rectangle(
                        frame,
                        (int(x1 * width), int(y1 * height)),
                        (int(x2 * width), int(y2 * height)),
                        (0, 255, 120), 2,
                    )
                    cv2.putText(
                        frame, f"H->P{owner_tid}",
                        (int(x1 * width), max(16, int(y1 * height) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 120), 1,
                    )

                waving_count = 0
                for tr in last_tracks:
                    x1, y1, x2, y2 = tr["box"]
                    waving = tr["waving"]
                    if waving:
                        waving_count += 1
                    color = (0, 255, 0) if waving else (255, 180, 0)
                    label = (
                        f"ID {tr['tid']} WAVE[S{tr['stage']}] ({tr['prob']:.2f})"
                        if waving
                        else f"ID {tr['tid']} ({tr['prob']:.2f})"
                    )
                    cv2.rectangle(
                        frame,
                        (int(x1 * width), int(y1 * height)),
                        (int(x2 * width), int(y2 * height)),
                        color, 3 if waving else 2,
                    )
                    cv2.putText(
                        frame, label,
                        (int(x1 * width), max(24, int(y1 * height) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                    )

                cv2.putText(
                    frame, f"Waving Persons: {waving_count}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                )

                if writer is not None:
                    writer.write(frame)
                if stream_srv is not None:
                    stream_srv.update_frame(frame)
                if use_gui:
                    cv2.imshow("Edge Wave Detector (Q: quit)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = max(time.perf_counter() - t_start, 1e-6)
        loop_fps = frame_idx / elapsed
        infer_fps = infer_frames / elapsed
        ram_avg_mb = (ram_sum_mb / ram_samples) if ram_samples > 0 else _get_rss_mb()
        ram_peak_mb = max(ram_avg_mb, ram_peak_obs_mb, _get_peak_rss_mb())

        cap.release()
        if writer is not None:
            writer.release()
        if stream_srv is not None:
            stream_srv.close()
        if use_gui:
            cv2.destroyAllWindows()

        print("\n=== Hardware Usage Summary ===")
        print(f"Limits   : 1 thread, CPU core {args.cpu_core}, RAM < {args.max_ram_mb} MB")
        print(f"Duration : {elapsed:.2f} s | Frames: {frame_idx} (inferred: {infer_frames})")
        print(f"FPS      : {loop_fps:.2f} (loop) | {infer_fps:.2f} (inference)")
        print(f"RAM avg  : {ram_avg_mb:.2f} MB")
        print(f"RAM peak : {ram_peak_mb:.2f} MB")
        print("==============================")


if __name__ == "__main__":
    main()
import os

# Lock threading
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"

import argparse
import ctypes
import gc
import resource
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import ncnn
import numpy as np

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
try:
    _LIBC = ctypes.CDLL("libc.so.6")
except OSError:
    _LIBC = None


def _get_rss_mb():
    """Return current process physical RAM (RSS) in MB."""
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            rss_pages = int(f.read().split()[1])
        return (rss_pages * _PAGE_SIZE) / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError):
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _get_peak_rss_mb():
    """Return kernel-tracked peak RSS (ru_maxrss) in MB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _trim_memory():
    """Run Python GC and ask glibc to release free heap pages."""
    gc.collect()
    if _LIBC is not None and hasattr(_LIBC, "malloc_trim"):
        _LIBC.malloc_trim(0)


def _apply_hardware_limits(cpu_core, max_ram_mb):
    """Pin process to 1 CPU core and cap heap data segment below max_ram_mb."""
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {cpu_core})
        except OSError as exc:
            print(f"[WARN] Could not pin to CPU core {cpu_core}: {exc}")

    limit_bytes = max_ram_mb * 1024 * 1024
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
        target = limit_bytes if hard == resource.RLIM_INFINITY else min(limit_bytes, hard)
        resource.setrlimit(resource.RLIMIT_DATA, (target, hard if hard != resource.RLIM_INFINITY else target))
    except (ValueError, resource.error) as exc:
        print(f"[WARN] Could not set RLIMIT_DATA={max_ram_mb}MB: {exc}")


class _MJPEGStreamServer:
    """Lightweight single-frame-buffer MJPEG HTTP server for headless HUD viewing."""

    def __init__(self, port, jpeg_quality=70, max_width=640):
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self._clients = 0
        self._running = True
        self._quality = jpeg_quality
        self._max_width = max_width
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    body = (
                        b"<html><body style='margin:0;background:#111;display:flex;"
                        b"justify-content:center;align-items:center;height:100vh'>"
                        b"<img src='/stream.mjpg' style='max-width:100%;max-height:100%'/>"
                        b"</body></html>"
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path != "/stream.mjpg":
                    self.send_error(404)
                    return

                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=FRAME")
                self.end_headers()

                with parent._cond:
                    parent._clients += 1
                last_seq = -1
                try:
                    while parent._running:
                        with parent._cond:
                            if not parent._cond.wait_for(
                                lambda: (not parent._running)
                                or (parent._seq != last_seq and parent._jpeg is not None),
                                timeout=1.0,
                            ):
                                continue
                            if not parent._running:
                                break
                            jpg = parent._jpeg
                            last_seq = parent._seq
                        hdr = (
                            f"--FRAME\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpg)}\r\n\r\n"
                        ).encode("ascii")
                        self.wfile.write(hdr)
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    with parent._cond:
                        parent._clients = max(0, parent._clients - 1)

            def log_message(self, format, *args):
                return

        self._server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        print(f"[STREAM] MJPEG HUD live at http://0.0.0.0:{port}/ (stream: /stream.mjpg)")

    def update_frame(self, frame_bgr):
        with self._cond:
            if self._clients <= 0:
                return
        h, w = frame_bgr.shape[:2]
        if self._max_width > 0 and w > self._max_width:
            nh = max(1, int(round(h * (self._max_width / float(w)))))
            out_frame = cv2.resize(frame_bgr, (self._max_width, nh), interpolation=cv2.INTER_LINEAR)
        else:
            out_frame = frame_bgr
        ok, buf = cv2.imencode(".jpg", out_frame, [int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
        if ok:
            with self._cond:
                self._jpeg = buf.tobytes()
                self._seq += 1
                self._cond.notify_all()

    def close(self):
        with self._cond:
            self._running = False
            self._cond.notify_all()
        self._server.shutdown()
        self._server.server_close()


class _HTTPMJPEGReader:
    """Low-latency direct HTTP/HTTPS MJPEG reader keeping only the newest raw JPEG."""

    def __init__(self, url, initial_resp=None, timeout=8.0):
        self._url = url
        self._timeout = timeout
        self._initial_resp = initial_resp
        self._cond = threading.Condition()
        self._jpeg = None
        self._seq = 0
        self._last_seq = -1
        self._running = True
        self._resp = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _open_stream(self):
        req = urllib.request.Request(
            self._url,
            headers={
                "User-Agent": "WaveDetector/1.0",
                "ngrok-skip-browser-warning": "true",
                "Connection": "keep-alive",
                "Cache-Control": "no-cache",
            },
        )
        return urllib.request.urlopen(req, timeout=self._timeout)

    def _loop(self):
        buf = bytearray()
        last_warn = 0.0
        while self._running:
            resp = None
            try:
                if self._initial_resp is not None:
                    resp = self._initial_resp
                    self._initial_resp = None
                else:
                    resp = self._open_stream()
                self._resp = resp
                buf.clear()

                while self._running:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)

                    # Extract all complete JPEGs in buffer and keep only the newest one
                    latest_jpg = None
                    while True:
                        soi = buf.find(b"\xff\xd8")
                        if soi < 0:
                            if len(buf) > 2:
                                del buf[:-2]
                            break
                        if soi > 0:
                            del buf[:soi]
                        eoi = buf.find(b"\xff\xd9", 2)
                        if eoi < 0:
                            if len(buf) > 4 * 1024 * 1024:
                                buf.clear()
                            break
                        latest_jpg = bytes(buf[: eoi + 2])
                        del buf[: eoi + 2]

                    if latest_jpg is not None:
                        with self._cond:
                            self._jpeg = latest_jpg
                            self._seq += 1
                            self._cond.notify_all()
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if self._running:
                    now = time.perf_counter()
                    if now - last_warn >= 3.0:
                        print(f"[WARN] MJPEG stream reconnect ({exc})")
                        last_warn = now
                    time.sleep(0.5)
            finally:
                if resp is not None:
                    try:
                        resp.close()
                    except Exception:
                        pass
                self._resp = None

    def read(self, timeout=5.0):
        deadline = time.perf_counter() + timeout
        while self._running:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                return False, None
            with self._cond:
                if not self._cond.wait_for(
                    lambda: (not self._running)
                    or (self._seq != self._last_seq and self._jpeg is not None),
                    timeout=min(rem, 0.5),
                ):
                    continue
                if not self._running:
                    return False, None
                jpg = self._jpeg
                self._last_seq = self._seq
            arr = np.frombuffer(jpg, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is not None:
                return True, frame
        return False, None

    def release(self):
        with self._cond:
            self._running = False
            self._cond.notify_all()
        resp = self._resp
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        self._thread.join(timeout=1.5)


class _OpenCVLatestFrameReader:
    """Background grabber for camera/RTSP sources that always exposes only the latest frame."""

    def __init__(self, cap):
        self._cap = cap
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._last_seq = -1
        self._running = True
        self._eof = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        fail_streak = 0
        while self._running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                fail_streak += 1
                if fail_streak >= 15:
                    with self._cond:
                        self._eof = True
                        self._cond.notify_all()
                    break
                time.sleep(0.02)
                continue
            fail_streak = 0
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def read(self, timeout=5.0):
        deadline = time.perf_counter() + timeout
        while self._running:
            rem = deadline - time.perf_counter()
            if rem <= 0.0:
                return False, None
            with self._cond:
                if not self._cond.wait_for(
                    lambda: (not self._running)
                    or self._eof
                    or (self._seq != self._last_seq and self._frame is not None),
                    timeout=min(rem, 0.5),
                ):
                    continue
                if (not self._running) or (self._eof and self._seq == self._last_seq):
                    return False, None
                frame = self._frame
                self._last_seq = self._seq
            return True, frame
        return False, None

    def release(self):
        with self._cond:
            self._running = False
            self._cond.notify_all()
        self._thread.join(timeout=1.5)
        self._cap.release()


def _create_live_reader(source, is_cam):
    """Create the lowest-latency latest-frame reader for cameras and network streams."""
    if is_cam:
        cap = cv2.VideoCapture(int(source), cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(int(source))
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 15)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        assert cap.isOpened(), f"Could not open camera: {source}"
        return _OpenCVLatestFrameReader(cap), float(cap.get(cv2.CAP_PROP_FPS) or 15.0)

    if source.startswith(("http://", "https://")):
        try:
            req = urllib.request.Request(
                source,
                headers={
                    "User-Agent": "WaveDetector/1.0",
                    "ngrok-skip-browser-warning": "true",
                    "Connection": "keep-alive",
                    "Cache-Control": "no-cache",
                },
            )
            resp = urllib.request.urlopen(req, timeout=8.0)
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "multipart" in ctype or "jpeg" in ctype or "mjpeg" in ctype:
                print(f"[INPUT] Direct low-latency HTTP MJPEG reader ({ctype or 'mjpeg'})")
                return _HTTPMJPEGReader(source, initial_resp=resp), 15.0
            resp.close()
        except Exception as exc:
            print(f"[WARN] Direct HTTP MJPEG probe failed ({exc}); falling back to OpenCV.")

    os.environ.setdefault(
        "OPENCV_FFMPEG_CAPTURE_OPTIONS",
        "fflags;nobuffer|flags;low_delay|probesize;32|analyzeduration;0",
    )
    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    assert cap.isOpened(), f"Could not open source: {source}"
    print("[INPUT] OpenCV background latest-frame reader")
    return _OpenCVLatestFrameReader(cap), float(cap.get(cv2.CAP_PROP_FPS) or 15.0)


class NCNNYOLODetector:
    """1-thread NCNN YOLOX-Nano with zero-alloc letterbox and per-class geometric filtering."""

    def __init__(self, param_path, bin_path, input_w=320, input_h=192, threads=1):
        self.input_w = input_w
        self.input_h = input_h
        self.strides = (8, 16, 32)
        self._canvas = np.full((input_h, input_w, 3), 114, dtype=np.uint8)
        self._grids, self._expanded_strides = self._generate_grids()

        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_packed = True
        self.net.opt.lightmode = True
        self.net.opt.num_threads = threads
        assert self.net.load_param(str(param_path)) == 0, f"Failed to load {param_path}"
        assert self.net.load_model(str(bin_path)) == 0, f"Failed to load {bin_path}"
        self.in_name = self.net.input_names()[0]
        self.out_name = self.net.output_names()[0]

    def _generate_grids(self):
        grids, expanded_strides = [], []
        for stride in self.strides:
            hsize, wsize = self.input_h // stride, self.input_w // stride
            yv, xv = np.meshgrid(np.arange(hsize), np.arange(wsize), indexing="ij")
            grid = np.stack((xv, yv), axis=2).reshape(-1, 2).astype(np.float32)
            grids.append(grid)
            expanded_strides.append(np.full((grid.shape[0], 1), stride, dtype=np.float32))
        return np.concatenate(grids, axis=0), np.concatenate(expanded_strides, axis=0)

    def _letterbox(self, img_bgr):
        h, w = img_bgr.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        left = (self.input_w - nw) // 2
        top = (self.input_h - nh) // 2

        self._canvas.fill(114)
        cv2.resize(
            img_bgr,
            (nw, nh),
            dst=self._canvas[top : top + nh, left : left + nw],
            interpolation=cv2.INTER_LINEAR,
        )
        return self._canvas, scale, left, top

    @staticmethod
    def _box_ok(cid, x1, y1, x2, y2):
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 1e-4 or bh <= 1e-4:
            return False
        area = bw * bh
        ar = bh / bw
        if cid == 0:  # person
            return (bw >= 0.04) and (bh >= 0.08) and (area >= 0.004) and (0.35 <= ar <= 5.5)
        # hand
        return (bw >= 0.012) and (bh >= 0.012) and (area <= 0.30) and (0.25 <= ar <= 4.0)

    def predict(self, img_bgr, person_conf=0.45, hand_conf=0.22, iou_thres=0.45):
        h, w = img_bgr.shape[:2]
        canvas, scale, pad_left, pad_top = self._letterbox(img_bgr)
        inv_sw = 1.0 / (scale * w)
        inv_sh = 1.0 / (scale * h)

        # YOLOX expects raw BGR in [0, 255] (no RGB swap, no /255 normalization)
        mat_in = ncnn.Mat.from_pixels(
            canvas, ncnn.Mat.PixelType.PIXEL_BGR, self.input_w, self.input_h
        )

        ex = self.net.create_extractor()
        ex.input(self.in_name, mat_in)
        _, mat_out = ex.extract(self.out_name)
        out = np.asarray(mat_out, dtype=np.float32)

        if out.ndim == 3:
            out = out[0]
        if out.shape[0] == 7 and out.shape[1] != 7:
            out = out.T

        # Decode YOLOX anchor-free grid output: [dx, dy, dw, dh, obj, cls0, cls1]
        xy = (out[:, :2] + self._grids) * self._expanded_strides
        wh = np.exp(out[:, 2:4]) * self._expanded_strides
        obj_conf = out[:, 4]

        persons, hands = [], []
        for cid, c_thres in ((0, person_conf), (1, hand_conf)):
            confs = obj_conf * out[:, 5 + cid]
            mask = confs >= c_thres
            if not np.any(mask):
                continue

            f_xy = xy[mask]
            f_wh = wh[mask]
            filt_conf = confs[mask]

            x1 = np.clip(f_xy[:, 0] - f_wh[:, 0] * 0.5, 0.0, self.input_w)
            y1 = np.clip(f_xy[:, 1] - f_wh[:, 1] * 0.5, 0.0, self.input_h)
            x2 = np.clip(f_xy[:, 0] + f_wh[:, 0] * 0.5, 0.0, self.input_w)
            y2 = np.clip(f_xy[:, 1] + f_wh[:, 1] * 0.5, 0.0, self.input_h)

            boxes_xywh = np.stack((x1, y1, x2 - x1, y2 - y1), axis=1).tolist()
            keep = cv2.dnn.NMSBoxes(boxes_xywh, filt_conf.tolist(), c_thres, iou_thres)
            if len(keep) == 0:
                continue

            target = persons if cid == 0 else hands
            for i in np.asarray(keep).reshape(-1):
                ox1 = float(np.clip((x1[i] - pad_left) * inv_sw, 0.0, 1.0))
                oy1 = float(np.clip((y1[i] - pad_top) * inv_sh, 0.0, 1.0))
                ox2 = float(np.clip((x2[i] - pad_left) * inv_sw, 0.0, 1.0))
                oy2 = float(np.clip((y2[i] - pad_top) * inv_sh, 0.0, 1.0))
                if self._box_ok(cid, ox1, oy1, ox2, oy2):
                    target.append((ox1, oy1, ox2, oy2))
        return persons, hands


class Wave1DCNNNumpy:
    """Pure NumPy, zero-matmul inference for Wave1DCNN"""

    def __init__(self, npz_path):
        w = np.load(str(npz_path))
        self.w1 = w["conv1.weight"].astype(np.float32)  # (16, 5, 3)
        self.b1 = w["conv1.bias"].astype(np.float32)    # (16,)
        self.w2 = w["conv2.weight"].astype(np.float32)  # (16, 16, 3)
        self.b2 = w["conv2.bias"].astype(np.float32)    # (16,)
        self.fc_w = w["fc.weight"].reshape(-1).astype(np.float32)  # (32,)
        self.fc_b = float(w["fc.bias"].reshape(-1)[0])

        # Reusable tiny buffers (no per-frame heap churn)
        self._x_pad = np.zeros((5, 14), dtype=np.float32)
        self._h1 = np.zeros((16, 12), dtype=np.float32)
        self._h1_pad = np.zeros((16, 16), dtype=np.float32)
        self._h2 = np.zeros((16, 12), dtype=np.float32)
        self._feat = np.zeros(32, dtype=np.float32)

    def predict_proba(self, x_12x5):
        self._x_pad.fill(0.0)
        self._x_pad[:, 1:13] = x_12x5.T

        # Conv1 (k=3, pad=1, dilation=1) via shifted slices
        self._h1[:] = self.b1[:, None]
        for k in range(3):
            self._h1 += np.sum(self.w1[:, :, k : k + 1] * self._x_pad[None, :, k : k + 12], axis=1)
        np.maximum(self._h1, 0.0, out=self._h1)

        # Conv2 (k=3, pad=2, dilation=2)
        self._h1_pad.fill(0.0)
        self._h1_pad[:, 2:14] = self._h1
        self._h2[:] = self.b2[:, None]
        for k, s in ((0, 0), (1, 2), (2, 4)):
            self._h2 += np.sum(self.w2[:, :, k : k + 1] * self._h1_pad[None, :, s : s + 12], axis=1)
        np.maximum(self._h2, 0.0, out=self._h2)

        # Global mean + max pool -> scalar logit
        self._feat[:16] = self._h2.mean(axis=1)
        self._feat[16:] = self._h2.max(axis=1)
        logit = float(np.sum(self.fc_w * self._feat)) + self.fc_b
        logit = -20.0 if logit < -20.0 else (20.0 if logit > 20.0 else logit)
        return 1.0 / (1.0 + float(np.exp(-logit)))


def box_iou(a, b):
    ix1 = a[0] if a[0] > b[0] else b[0]
    iy1 = a[1] if a[1] > b[1] else b[1]
    ix2 = a[2] if a[2] < b[2] else b[2]
    iy2 = a[3] if a[3] < b[3] else b[3]
    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def smooth_1d(v):
    """Khử jitter nhẹ bằng kernel [0.25, 0.5, 0.25] để hợp phân phối sóng trơn của mock 1D-CNN."""
    out = v.copy()
    out[1:-1] = 0.25 * v[:-2] + 0.5 * v[1:-1] + 0.25 * v[2:]
    return out


def kinematic_metrics(feat_12x5, eps=0.008):
    xr = feat_12x5[:, 0]
    yr = feat_12x5[:, 1]
    dx = feat_12x5[:, 2]
    dy = feat_12x5[:, 3]

    med_yr = float(np.median(yr))
    ptp_x = float(np.ptp(xr))
    ptp_y = float(np.ptp(yr))
    amp = max(ptp_x, ptp_y)

    def reversals(v):
        sig = np.sign(v[np.abs(v) > eps])
        return int(np.sum(sig[1:] != sig[:-1])) if len(sig) >= 2 else 0

    rev = max(reversals(dx), reversals(dy))
    return med_yr, amp, rev


def new_hand_slot():
    return {
        "hist": deque(maxlen=12),
        "abs_xy": None,
        "abs_vel": (0.0, 0.0),
        "last_sc": 0.16,
        "missed": 99,
        "prob": 0.0,
        "prob_ema": 0.0,
        "waving": False,
        "stage": 0,
        "hit_streak": 0,
        "miss_streak": 0,
    }


class CrowdPersonWaveTracker:
    """Crowd-safe person tracker with 2-slot 3-pass hand ownership and 2-stage MVP wave logic."""

    def __init__(
        self,
        wave_clf,
        wave_high=0.70,
        wave_low=0.35,
        wave_hold=0.30,
        confirm_frames=2,
        max_person_missed=8,
    ):
        self.wave_clf = wave_clf
        self.wave_high = wave_high
        self.wave_low = wave_low
        self.wave_hold = wave_hold
        self.confirm_frames = confirm_frames
        self.max_person_missed = max_person_missed
        self.next_id = 0
        self.tracks = {}
        self._feat_buf = np.zeros((12, 5), dtype=np.float32)

    @staticmethod
    def _predict_person_box(tr):
        x1, y1, x2, y2 = tr["raw_box"]
        vx, vy = tr["vel"]
        return (x1 + vx, y1 + vy, x2 + vx, y2 + vy)

    @staticmethod
    def _smooth_person_box(prev_box, curr_box, alpha_pos=0.45, alpha_size=0.20):
        px1, py1, px2, py2 = prev_box
        cx1, cy1, cx2, cy2 = curr_box
        p_cx, p_cy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
        p_w, p_h = max(px2 - px1, 1e-4), max(py2 - py1, 1e-4)
        c_cx, c_cy = 0.5 * (cx1 + cx2), 0.5 * (cy1 + cy2)
        c_w, c_h = max(cx2 - cx1, 1e-4), max(cy2 - cy1, 1e-4)

        s_cx = alpha_pos * c_cx + (1.0 - alpha_pos) * p_cx
        s_cy = alpha_pos * c_cy + (1.0 - alpha_pos) * p_cy
        s_w = alpha_size * c_w + (1.0 - alpha_size) * p_w
        s_h = alpha_size * c_h + (1.0 - alpha_size) * p_h
        return (s_cx - 0.5 * s_w, s_cy - 0.5 * s_h, s_cx + 0.5 * s_w, s_cy + 0.5 * s_h)

    @staticmethod
    def _in_reach_and_scale(p_box, h_box):
        pw = max(p_box[2] - p_box[0], 1e-4)
        ph = max(p_box[3] - p_box[1], 1e-4)
        hcx = 0.5 * (h_box[0] + h_box[2])
        hcy = 0.5 * (h_box[1] + h_box[3])
        if not (
            (p_box[0] - 0.35 * pw <= hcx <= p_box[2] + 0.35 * pw)
            and (p_box[1] - 0.32 * ph <= hcy <= p_box[3] + 0.15 * ph)
        ):
            return False, 0.0, 0.0

        hw = max(h_box[2] - h_box[0], 1e-4)
        hh = max(h_box[3] - h_box[1], 1e-4)
        sc = float(np.sqrt((hw * hh) / (pw * ph)))
        if not (0.04 <= sc <= 0.55):  # area ratio ~[0.0016, 0.30]
            return False, 0.0, 0.0

        pcx = 0.5 * (p_box[0] + p_box[2])
        pcy = 0.5 * (p_box[1] + p_box[3])
        torso_d = float(np.sqrt(((hcx - pcx) / pw) ** 2 + ((hcy - pcy) / ph) ** 2))
        return True, sc, torso_d

    def _match_persons(self, persons):
        # Greedy best-first match using velocity-predicted IoU + center proximity fallback
        pairs = []
        for p_idx, p_box in enumerate(persons):
            pcx = 0.5 * (p_box[0] + p_box[2])
            pcy = 0.5 * (p_box[1] + p_box[3])
            for tid, tr in self.tracks.items():
                pred = self._predict_person_box(tr)
                iou = box_iou(p_box, pred)
                if iou >= 0.22:
                    pairs.append((iou + 1.0, p_idx, tid))
                else:
                    pw = max(pred[2] - pred[0], 1e-4)
                    ph = max(pred[3] - pred[1], 1e-4)
                    tcx = 0.5 * (pred[0] + pred[2])
                    tcy = 0.5 * (pred[1] + pred[3])
                    cd = float(np.sqrt(((pcx - tcx) / pw) ** 2 + ((pcy - tcy) / ph) ** 2))
                    if cd <= 0.45:
                        pairs.append((1.0 - cd, p_idx, tid))
        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_p, matched_tids = set(), set()
        for _, p_idx, tid in pairs:
            if p_idx in matched_p or tid in matched_tids:
                continue
            matched_p.add(p_idx)
            matched_tids.add(tid)
            tr = self.tracks[tid]
            old_b = tr["raw_box"]
            new_b = persons[p_idx]
            dvx = 0.5 * ((new_b[0] + new_b[2]) - (old_b[0] + old_b[2]))
            dvy = 0.5 * ((new_b[1] + new_b[3]) - (old_b[1] + old_b[3]))
            # Damped velocity estimate for short occlusion resilience
            tr["vel"] = (0.4 * dvx + 0.4 * tr["vel"][0], 0.4 * dvy + 0.4 * tr["vel"][1])
            tr["raw_box"] = new_b
            tr["box"] = self._smooth_person_box(tr["box"], new_b)
            tr["missed"] = 0

        for p_idx, p_box in enumerate(persons):
            if p_idx in matched_p:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = {
                "raw_box": p_box,
                "box": p_box,
                "vel": (0.0, 0.0),
                "missed": 0,
                "slots": [new_hand_slot(), new_hand_slot()],
            }
            matched_tids.add(tid)
        return matched_tids

    def _assign_hands_to_slots(self, matched_tids, hands):
        """
        3-pass global 1-to-1 hand ownership:
          Pass 1: Temporal lock to active hand slots (prevents crowd stealing)
          Pass 2: Primary slot (1 hand per person with 0 hands) + scale consistency
          Pass 3: Secondary slot (2nd hand for people raising both hands)
        """
        assignments = {}  # (tid, slot_idx) -> h_idx
        used_hands = set()
        used_slots = set()
        person_hand_count = {tid: 0 for tid in matched_tids}

        # Pass 1: Temporal continuity lock
        p1_cands = []
        for tid in matched_tids:
            tr = self.tracks[tid]
            p_box = tr["box"]
            pw = max(p_box[2] - p_box[0], 1e-4)
            ph = max(p_box[3] - p_box[1], 1e-4)
            for s_idx, slot in enumerate(tr["slots"]):
                if slot["abs_xy"] is None or slot["missed"] > 2:
                    continue
                pred_x = slot["abs_xy"][0] + 0.5 * slot["abs_vel"][0]
                pred_y = slot["abs_xy"][1] + 0.5 * slot["abs_vel"][1]
                for h_idx, h_box in enumerate(hands):
                    ok, sc, _ = self._in_reach_and_scale(p_box, h_box)
                    if not ok:
                        continue
                    hcx = 0.5 * (h_box[0] + h_box[2])
                    hcy = 0.5 * (h_box[1] + h_box[3])
                    rel_d = float(np.sqrt(((hcx - pred_x) / pw) ** 2 + ((hcy - pred_y) / ph) ** 2))
                    if rel_d <= 0.45:
                        cost = rel_d + 1.5 * abs(sc - slot["last_sc"])
                        p1_cands.append((cost, h_idx, tid, s_idx))
        p1_cands.sort(key=lambda x: x[0])

        for _, h_idx, tid, s_idx in p1_cands:
            if h_idx in used_hands or (tid, s_idx) in used_slots:
                continue
            used_hands.add(h_idx)
            used_slots.add((tid, s_idx))
            assignments[(tid, s_idx)] = h_idx
            person_hand_count[tid] += 1

        # Pass 2 (0->1 hand per person) then Pass 3 (1->2 hands per person)
        for target_count in (0, 1):
            cands = []
            for tid in matched_tids:
                if person_hand_count[tid] != target_count:
                    continue
                free_s = next((i for i in (0, 1) if (tid, i) not in used_slots), None)
                if free_s is None:
                    continue
                p_box = self.tracks[tid]["box"]
                for h_idx, h_box in enumerate(hands):
                    if h_idx in used_hands:
                        continue
                    ok, sc, torso_d = self._in_reach_and_scale(p_box, h_box)
                    if not ok:
                        continue
                    cost = torso_d + 2.0 * abs(sc - 0.16)
                    cands.append((cost, h_idx, tid, free_s))
            cands.sort(key=lambda x: x[0])

            for _, h_idx, tid, s_idx in cands:
                if h_idx in used_hands or person_hand_count[tid] != target_count:
                    continue
                used_hands.add(h_idx)
                used_slots.add((tid, s_idx))
                assignments[(tid, s_idx)] = h_idx
                person_hand_count[tid] += 1

        valid_hands = [(hands[h_idx], tid) for (tid, _), h_idx in assignments.items()]
        rejected_hands = [hands[i] for i in range(len(hands)) if i not in used_hands]
        return assignments, valid_hands, rejected_hands

    def _update_slot(self, slot, p_box, h_box):
        pw = max(p_box[2] - p_box[0], 1e-4)
        ph = max(p_box[3] - p_box[1], 1e-4)
        pcx = 0.5 * (p_box[0] + p_box[2])
        pcy = 0.5 * (p_box[1] + p_box[3])

        if h_box is not None:
            hcx = 0.5 * (h_box[0] + h_box[2])
            hcy = 0.5 * (h_box[1] + h_box[3])
            hw = max(h_box[2] - h_box[0], 1e-4)
            hh = max(h_box[3] - h_box[1], 1e-4)
            xr = (hcx - pcx) / pw
            yr = (hcy - pcy) / ph
            sc = float(np.sqrt((hw * hh) / (pw * ph)))

            if slot["abs_xy"] is not None and slot["missed"] <= 2:
                slot["abs_vel"] = (hcx - slot["abs_xy"][0], hcy - slot["abs_xy"][1])
            else:
                slot["abs_vel"] = (0.0, 0.0)
            slot["abs_xy"] = (hcx, hcy)
            slot["last_sc"] = sc
            slot["missed"] = 0
            slot["hist"].append((xr, yr, sc))
        else:
            slot["missed"] += 1
            if slot["missed"] <= 2 and len(slot["hist"]) >= 2:
                x1, y1, sc1 = slot["hist"][-1]
                x0, y0, _ = slot["hist"][-2]
                slot["hist"].append((x1 + 0.5 * (x1 - x0), y1 + 0.5 * (y1 - y0), sc1))
            elif slot["missed"] > 3:
                slot["hist"].clear()
                slot["abs_xy"] = None
                slot["abs_vel"] = (0.0, 0.0)

        if len(slot["hist"]) == 12:
            arr = np.asarray(slot["hist"], dtype=np.float32)
            xr = smooth_1d(arr[:, 0])
            yr = smooth_1d(arr[:, 1])
            sc = arr[:, 2]

            self._feat_buf[:, 0] = xr
            self._feat_buf[:, 1] = yr
            self._feat_buf[0, 2] = 0.0
            self._feat_buf[1:, 2] = xr[1:] - xr[:-1]
            self._feat_buf[0, 3] = 0.0
            self._feat_buf[1:, 3] = yr[1:] - yr[:-1]
            self._feat_buf[:, 4] = sc

            raw_prob = self.wave_clf.predict_proba(self._feat_buf)
            prob = 0.55 * raw_prob + 0.45 * slot["prob_ema"]
            slot["prob_ema"] = prob
            slot["prob"] = prob

            med_yr, amp, rev = kinematic_metrics(self._feat_buf, eps=0.008)

            # 3 tầng quyết định: S1 (CNN), S2 (Hybrid), S3 (Kinematic mạnh cho demo)
            s1 = (prob >= self.wave_high) and (amp >= 0.04)
            s2 = (
                (prob >= self.wave_low)
                and (med_yr <= 0.25)
                and ((amp >= 0.11 and rev >= 1) or (amp >= 0.05 and rev >= 2))
            )
            s3 = (med_yr <= 0.22) and (amp >= 0.09) and (rev >= 2)

            if s1 or s2 or s3:
                slot["hit_streak"] = min(4, slot["hit_streak"] + 1)
                slot["miss_streak"] = 0
                if slot["hit_streak"] >= self.confirm_frames or prob >= 0.70:
                    slot["waving"] = True
                    slot["stage"] = 1 if s1 else (2 if s2 else 3)
            elif slot["waving"] and (prob >= self.wave_hold or amp >= 0.035) and slot["miss_streak"] < 4:
                slot["miss_streak"] += 1
            else:
                # Suy hao dần thay vì đập thẳng về 0 ngay khi rớt 1 frame
                slot["hit_streak"] = max(0, slot["hit_streak"] - 1)
                slot["miss_streak"] = 0
                if slot["hit_streak"] == 0:
                    slot["waving"] = False
                    slot["stage"] = 0
        else:
            slot["prob"] = 0.0
            slot["prob_ema"] = 0.0
            slot["waving"] = False
            slot["stage"] = 0
            slot["hit_streak"] = 0

    def update(self, persons, hands):
        matched_tids = self._match_persons(persons)
        assignments, valid_hands, rejected_hands = self._assign_hands_to_slots(matched_tids, hands)

        results = []
        for tid in matched_tids:
            tr = self.tracks[tid]
            p_box = tr["box"]
            for s_idx in (0, 1):
                h_idx = assignments.get((tid, s_idx))
                h_box = hands[h_idx] if h_idx is not None else None
                self._update_slot(tr["slots"][s_idx], p_box, h_box)

            # Aggregate 2 hand slots -> 1 person decision (raising both hands = 1 waving person)
            best_slot = max(tr["slots"], key=lambda s: (int(s["waving"]), s["prob"]))
            results.append(
                {
                    "tid": tid,
                    "box": p_box,
                    "prob": best_slot["prob"],
                    "waving": best_slot["waving"],
                    "stage": best_slot["stage"],
                }
            )

        # Prune stale person tracks
        stale = []
        for tid, tr in self.tracks.items():
            if tid not in matched_tids:
                tr["missed"] += 1
                tr["vel"] = (tr["vel"][0] * 0.5, tr["vel"][1] * 0.5)
                if tr["missed"] > self.max_person_missed:
                    stale.append(tid)
        for tid in stale:
            del self.tracks[tid]

        return results, valid_hands, rejected_hands


def main():
    parser = argparse.ArgumentParser(description="Edge Wave Detector")
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--param", default="model.ncnn.param")
    parser.add_argument("--bin", default="model.ncnn.bin")
    parser.add_argument("--wave-npz", default="wave_1dcnn.npz", help="Converted NumPy weights")
    parser.add_argument("--person-conf", type=float, default=0.45)
    parser.add_argument("--hand-conf", type=float, default=0.22)
    parser.add_argument("--wave-high", type=float, default=0.70)
    parser.add_argument("--wave-low", type=float, default=0.35)
    parser.add_argument("--wave-hold", type=float, default=0.30)
    parser.add_argument("--confirm-frames", type=int, default=2)
    parser.add_argument("--out", default="", help="Optional output MP4 path")
    parser.add_argument("--no-gui", action="store_true", help="Headless mode for robot runtime")
    parser.add_argument("--stream-port", type=int, default=0, help="MJPEG HTTP stream port (0=off)")
    parser.add_argument("--stream-max-width", type=int, default=640, help="Max HUD stream width (0=original)")
    parser.add_argument("--cpu-core", type=int, default=0, help="CPU core index to pin process")
    parser.add_argument("--max-ram-mb", type=int, default=500, help="Soft/heap RAM limit in MB")
    args = parser.parse_args()

    _apply_hardware_limits(args.cpu_core, args.max_ram_mb)

    use_gui = (not args.no_gui) and bool(os.environ.get("DISPLAY"))
    if not args.no_gui and not use_gui:
        print("[WARN] No DISPLAY detected; disabling cv2.imshow GUI.")

    det = NCNNYOLODetector(args.param, args.bin, input_w=320, input_h=192, threads=1)
    wave_clf = Wave1DCNNNumpy(args.wave_npz)
    tracker = CrowdPersonWaveTracker(
        wave_clf,
        wave_high=args.wave_high,
        wave_low=args.wave_low,
        wave_hold=args.wave_hold,
        confirm_frames=args.confirm_frames,
    )

    is_cam = args.source.isdigit()
    is_net = args.source.startswith(("http://", "https://", "rtsp://", "rtmp://"))
    is_live = is_cam or is_net

    if is_live:
        cap, src_fps = _create_live_reader(args.source, is_cam)
    else:
        cap = cv2.VideoCapture(args.source)
        assert cap.isOpened(), f"Could not open source: {args.source}"
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    sample_stride = max(1, round(src_fps / 10.0))

    writer = None
    stream_srv = (
        _MJPEGStreamServer(args.stream_port, jpeg_quality=70, max_width=args.stream_max_width)
        if args.stream_port > 0
        else None
    )
    need_draw = bool(args.out) or use_gui or (stream_srv is not None)

    frame_idx = 0
    infer_frames = 0
    last_sample_t = 0.0
    last_tracks, valid_hands, rejected_hands = [], [], []
    ram_sum_mb = 0.0
    ram_samples = 0
    ram_peak_obs_mb = 0.0
    ram_warned = False
    read_fail_streak = 0
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if is_live and read_fail_streak < 5:
                    read_fail_streak += 1
                    continue
                if frame_idx == 0:
                    print(f"[WARN] Failed to read frame from source: {args.source}")
                break
            read_fail_streak = 0
            frame_idx += 1
            height, width = frame.shape[:2]
            if args.out and writer is None:
                writer = cv2.VideoWriter(
                    args.out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (width, height)
                )

            now = time.perf_counter()
            should_sample = (now - last_sample_t >= 0.095) if is_live else (frame_idx % sample_stride == 0)

            if should_sample:
                last_sample_t = now
                infer_frames += 1
                persons, hands = det.predict(
                    frame, person_conf=args.person_conf, hand_conf=args.hand_conf
                )
                last_tracks, valid_hands, rejected_hands = tracker.update(persons, hands)

                if not use_gui:
                    wavers = [t for t in last_tracks if t["waving"]]
                    if wavers:
                        summary = ", ".join(
                            f"ID={t['tid']}(S{t['stage']},{t['prob']:.2f},cx={(t['box'][0]+t['box'][2])*0.5:.2f})"
                            for t in wavers
                        )
                        print(f"[WAVE x{len(wavers)}] {summary}")

            rss_mb = _get_rss_mb()
            ram_sum_mb += rss_mb
            ram_samples += 1
            if rss_mb > ram_peak_obs_mb:
                ram_peak_obs_mb = rss_mb
            if rss_mb >= args.max_ram_mb:
                _trim_memory()
                rss_after = _get_rss_mb()
                if rss_after >= args.max_ram_mb and not ram_warned:
                    print(f"[WARN] RAM RSS ({rss_after:.1f} MB) reached limit ({args.max_ram_mb} MB); stopping.")
                    ram_warned = True
                    break

            if need_draw:
                for x1, y1, x2, y2 in rejected_hands:
                    cv2.rectangle(
                        frame,
                        (int(x1 * width), int(y1 * height)),
                        (int(x2 * width), int(y2 * height)),
                        (120, 120, 120), 1,
                    )
                for (x1, y1, x2, y2), owner_tid in valid_hands:
                    cv2.rectangle(
                        frame,
                        (int(x1 * width), int(y1 * height)),
                        (int(x2 * width), int(y2 * height)),
                        (0, 255, 120), 2,
                    )
                    cv2.putText(
                        frame, f"H->P{owner_tid}",
                        (int(x1 * width), max(16, int(y1 * height) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 120), 1,
                    )

                waving_count = 0
                for tr in last_tracks:
                    x1, y1, x2, y2 = tr["box"]
                    waving = tr["waving"]
                    if waving:
                        waving_count += 1
                    color = (0, 255, 0) if waving else (255, 180, 0)
                    label = (
                        f"ID {tr['tid']} WAVE[S{tr['stage']}] ({tr['prob']:.2f})"
                        if waving
                        else f"ID {tr['tid']} ({tr['prob']:.2f})"
                    )
                    cv2.rectangle(
                        frame,
                        (int(x1 * width), int(y1 * height)),
                        (int(x2 * width), int(y2 * height)),
                        color, 3 if waving else 2,
                    )
                    cv2.putText(
                        frame, label,
                        (int(x1 * width), max(24, int(y1 * height) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
                    )

                cv2.putText(
                    frame, f"Waving Persons: {waving_count}",
                    (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2,
                )

                if writer is not None:
                    writer.write(frame)
                if stream_srv is not None:
                    stream_srv.update_frame(frame)
                if use_gui:
                    cv2.imshow("Edge Wave Detector (Q: quit)", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = max(time.perf_counter() - t_start, 1e-6)
        loop_fps = frame_idx / elapsed
        infer_fps = infer_frames / elapsed
        ram_avg_mb = (ram_sum_mb / ram_samples) if ram_samples > 0 else _get_rss_mb()
        ram_peak_mb = max(ram_avg_mb, ram_peak_obs_mb, _get_peak_rss_mb())

        cap.release()
        if writer is not None:
            writer.release()
        if stream_srv is not None:
            stream_srv.close()
        if use_gui:
            cv2.destroyAllWindows()

        print("\n=== Hardware Usage Summary ===")
        print(f"Limits   : 1 thread, CPU core {args.cpu_core}, RAM < {args.max_ram_mb} MB")
        print(f"Duration : {elapsed:.2f} s | Frames: {frame_idx} (inferred: {infer_frames})")
        print(f"FPS      : {loop_fps:.2f} (loop) | {infer_fps:.2f} (inference)")
        print(f"RAM avg  : {ram_avg_mb:.2f} MB")
        print(f"RAM peak : {ram_peak_mb:.2f} MB")
        print("==============================")


if __name__ == "__main__":
    main()