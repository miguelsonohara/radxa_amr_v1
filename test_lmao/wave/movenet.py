"""One-model variant: MoveNet MultiPose Lightning (boxes + 17 keypoints, at most 6 people)."""
import argparse, os, time
import cv2, numpy as np, onnxruntime as ort
import gestures
from gestures import classify, WAVE_WIN
from main import update

gestures.CONF = 0.2   

class MoveNet:
    def __init__(self, path, size=256, threads=4, thr=0.2):
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        inp = self.s.get_inputs()[0]
        self.name, self.size, self.thr = inp.name, size, thr
        self.dtype = {"tensor(int32)": np.int32, "tensor(uint8)": np.uint8}.get(inp.type, np.float32)

    def __call__(self, img):
        h, w = img.shape[:2]
        r = self.size / max(h, w)                      # long side = size, both sides multiple of 32
        nw, nh = round(w * r), round(h * r)
        pw, ph = -(-nw // 32) * 32, -(-nh // 32) * 32
        pad = np.zeros((ph, pw, 3), np.uint8)
        pad[:nh, :nw] = cv2.resize(img, (nw, nh))[:, :, ::-1]                  # RGB, 0-255
        out = self.s.run(None, {self.name: pad[None].astype(self.dtype)})[0][0]  # [6, 56]
        boxes, poses = [], []
        for p in out[out[:, 55] > self.thr]:
            kp = p[:51].reshape(17, 3)                 # y, x, score (normalized to padded input)
            y1, x1, y2, x2 = p[51:55]
            boxes.append(np.array([x1 * pw, y1 * ph, x2 * pw, y2 * ph]) / r)
            poses.append((kp[:, [1, 0]] * [pw, ph] / r, kp[:, 2].copy()))
        return boxes, poses

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/model.onnx")
    ap.add_argument("--source", default="0")
    ap.add_argument("--size", type=int, default=256, help="multiple of 32; larger sees small wrists better, slower")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--stride", type=int, default=0)
    ap.add_argument("--log")
    ap.add_argument("--headless", action="store_true", help="no window, for benchmarking")
    a = ap.parse_args()
    model = MoveNet(a.model, a.size, a.threads)
    live = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source), cv2.CAP_DSHOW if os.name == "nt" else 0) if live else cv2.VideoCapture(a.source)
    if not cap.isOpened(): raise SystemExit("Cannot open source")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    stride = 1 if live else a.stride or max(round(src_fps / 12), 1)
    tracks, next_id, raw, log, spent = [], 1, 0, [], []
    while True:
        ok, frame = cap.read()
        if not ok: break
        raw += 1
        if (raw - 1) % stride: continue
        t = time.perf_counter() if live else (raw - 1) / src_fps
        t0 = time.perf_counter()
        boxes, poses = model(frame)
        spent.append(time.perf_counter() - t0)
        next_id = update(tracks, boxes, t, next_id)
        found = {id(b): p for b, p in zip(boxes, poses)}
        for tr in tracks:
            if tr.miss or id(tr.det) not in found: continue
            kp, conf = found[id(tr.det)]
            tr.hist.append((t, kp, conf))
            if a.log: log.append((t, tr.id, kp, conf))
            while tr.hist[0][0] < t - WAVE_WIN - 0.2: tr.hist.popleft()
            label = classify(*[np.array(v) for v in zip(*tr.hist)])
            if label != tr.cand: tr.cand, tr.since = label, t
            if label and t - tr.since >= 0.3:
                if tr.label != label or t > tr.until:
                    print(f"{t:8.2f}s  ID {tr.id} (x={int(tr.det[0])}): {label}")
                tr.label, tr.until = label, t + 1.0
            x1, y1, x2, y2 = tr.det.astype(int)
            on = t < tr.until
            color = (0, 0, 255) if on else (0, 200, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID {tr.id} {tr.label if on else ''}", (x1, max(y1 - 8, 20)), 0, 0.7, color, 2)
            for i in (0, 5, 6, 7, 8, 9, 10):
                if conf[i] > 0.2: cv2.circle(frame, tuple(kp[i].astype(int)), 4, (0, 255, 255), -1)
        if not a.headless:
            cv2.putText(frame, f"model {1000 * np.mean(spent[-10:]):.0f} ms", (10, 30), 0, 0.8, (0, 255, 255), 2)
            cv2.imshow("movenet (q = quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"): break
    if spent: print(f"average model time: {1000 * np.mean(spent):.1f} ms")
    cap.release()
    cv2.destroyAllWindows()
    if a.log and log:
        ts, ids, kps, confs = map(np.array, zip(*log))
        np.savez_compressed(a.log, t=ts, id=ids, kp=kps, conf=confs)

if __name__ == "__main__":
    main()