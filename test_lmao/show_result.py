from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
import cv2
import numpy as np
import onnxruntime as ort

MODEL_PATH = "yolo11n-pose.onnx"
CAM_ID = 0
IMG_SIZE = 640
PORT = 8081

SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9),
    (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13),
    (13, 15), (12, 14), (14, 16)
]

sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 6
session = ort.InferenceSession(MODEL_PATH, sess_options, providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name

latest_jpeg = None
lock = threading.Lock()

def draw_poses(frame, preds, conf_thres=0.5):
    h, w = frame.shape[:2]
    scale_x, scale_y = w / IMG_SIZE, h / IMG_SIZE
    valid = preds[preds[:, 4] > conf_thres]
    if len(valid) == 0:
        return frame

    boxes = valid[:, :4].copy()
    boxes[:, 0] = (valid[:, 0] - valid[:, 2] / 2) * scale_x
    boxes[:, 1] = (valid[:, 1] - valid[:, 3] / 2) * scale_y
    boxes[:, 2] = valid[:, 2] * scale_x
    boxes[:, 3] = valid[:, 3] * scale_y

    indices = cv2.dnn.NMSBoxes(boxes.tolist(), valid[:, 4].tolist(), conf_thres, 0.45)
    for i in np.array(indices).flatten():
        x, y, bw, bh = boxes[i].astype(int)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

        kpts = valid[i, 5:].reshape(17, 3)
        pts = {}
        for idx, (kx, ky, kc) in enumerate(kpts):
            if kc > 0.5:
                px, py = int(kx * scale_x), int(ky * scale_y)
                pts[idx] = (px, py)
                cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)

        for p1, p2 in SKELETON:
            if p1 in pts and p2 in pts:
                cv2.line(frame, pts[p1], pts[p2], (255, 200, 0), 2)
    return frame

def inference_loop():
    global latest_jpeg
    cap = cv2.VideoCapture(CAM_ID)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        t0 = time.perf_counter()
        img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))[np.newaxis, ...]

        outputs = session.run(None, {input_name: img})[0]
        preds = np.squeeze(outputs).T

        annotated = draw_poses(frame, preds)
        dt = (time.perf_counter() - t0) * 1000
        cv2.putText(annotated, f"BPI-CM4: {dt:.1f} ms ({1000/dt:.1f} FPS)", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        _, jpeg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        with lock:
            latest_jpeg = jpeg.tobytes()

class StreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/result":
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                with lock:
                    data = latest_jpeg
                if data is None:
                    time.sleep(0.05)
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
                time.sleep(0.03)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass

if __name__ == "__main__":
    threading.Thread(target=inference_loop, daemon=True).start()
    print(f"Streaming annotated frames on 127.0.0.1:{PORT}/result")
    ThreadingHTTPServer(("127.0.0.1", PORT), StreamHandler).serve_forever()