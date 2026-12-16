"""YOLOX-Nano NCNN person/hand detector + pure-NumPy 1D-CNN crowd wave tracker."""

from collections import deque
import os
import cv2
import numpy as np

try:
    import ncnn
    HAS_NCNN = True
except ImportError:
    HAS_NCNN = False


class NCNNYOLODetector:
    """NCNN YOLOX-Nano with zero-alloc letterbox and per-class geometric filtering."""

    def __init__(self, param_path, bin_path, input_w=320, input_h=192, threads=2):
        if not HAS_NCNN:
            raise RuntimeError("ncnn Python package is required for NCNNYOLODetector")
        self.input_w = int(input_w)
        self.input_h = int(input_h)
        self.strides = (8, 16, 32)
        self._canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        self._grids, self._expanded_strides = self._generate_grids()

        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.use_fp16_storage = True
        self.net.opt.use_fp16_packed = True
        self.net.opt.use_fp16_arithmetic = True
        self.net.opt.lightmode = True
        self.net.opt.num_threads = int(threads)
        if self.net.load_param(str(param_path)) != 0:
            raise RuntimeError(f"Failed to load NCNN param: {param_path}")
        if self.net.load_model(str(bin_path)) != 0:
            raise RuntimeError(f"Failed to load NCNN bin: {bin_path}")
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
    """Pure NumPy, zero-matmul inference for Wave1DCNN."""

    def __init__(self, npz_path):
        w = np.load(str(npz_path))
        self.w1 = w["conv1.weight"].astype(np.float32)  # (16, 5, 3)
        self.b1 = w["conv1.bias"].astype(np.float32)    # (16,)
        self.w2 = w["conv2.weight"].astype(np.float32)  # (16, 16, 3)
        self.b2 = w["conv2.bias"].astype(np.float32)    # (16,)
        self.fc_w = w["fc.weight"].reshape(-1).astype(np.float32)  # (32,)
        self.fc_b = float(w["fc.bias"].reshape(-1)[0])

        self._x_pad = np.zeros((5, 14), dtype=np.float32)
        self._h1 = np.zeros((16, 12), dtype=np.float32)
        self._h1_pad = np.zeros((16, 16), dtype=np.float32)
        self._h2 = np.zeros((16, 12), dtype=np.float32)
        self._feat = np.zeros(32, dtype=np.float32)

    def predict_proba(self, x_12x5):
        self._x_pad.fill(0.0)
        self._x_pad[:, 1:13] = x_12x5.T

        self._h1[:] = self.b1[:, None]
        for k in range(3):
            self._h1 += np.sum(self.w1[:, :, k : k + 1] * self._x_pad[None, :, k : k + 12], axis=1)
        np.maximum(self._h1, 0.0, out=self._h1)

        self._h1_pad.fill(0.0)
        self._h1_pad[:, 2:14] = self._h1
        self._h2[:] = self.b2[:, None]
        for k, s in ((0, 0), (1, 2), (2, 4)):
            self._h2 += np.sum(self.w2[:, :, k : k + 1] * self._h1_pad[None, :, s : s + 12], axis=1)
        np.maximum(self._h2, 0.0, out=self._h2)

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
    """Smooth light jitter with [0.25, 0.5, 0.25] kernel matching Wave1DCNN training distribution."""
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
    """Crowd-safe person tracker with 2-slot 3-pass hand ownership and 3-stage wave logic."""

    def __init__(
        self,
        wave_clf,
        wave_high=0.50,
        wave_low=0.18,
        wave_hold=0.12,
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
        if not (0.04 <= sc <= 0.55):
            return False, 0.0, 0.0

        pcx = 0.5 * (p_box[0] + p_box[2])
        pcy = 0.5 * (p_box[1] + p_box[3])
        torso_d = float(np.sqrt(((hcx - pcx) / pw) ** 2 + ((hcy - pcy) / ph) ** 2))
        return True, sc, torso_d

    def _match_persons(self, persons):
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
        assignments = {}
        used_hands = set()
        used_slots = set()
        person_hand_count = {tid: 0 for tid in matched_tids}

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


def resolve_model_file(filename, workspace_dir="", extra_path=""):
    """Resolves model asset path across explicit override, package share, source models, and test_lmao/test_2."""
    candidates = []
    if extra_path:
        candidates.append(extra_path)
    try:
        from ament_index_python.packages import get_package_share_directory
        pkg_share = get_package_share_directory("yolov11_pose_detector")
        candidates.append(os.path.join(pkg_share, "models", filename))
    except Exception:
        pass
    local_models = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", filename))
    candidates.append(local_models)
    if workspace_dir:
        candidates.append(os.path.join(workspace_dir, "src", "yolov11_pose_detector", "models", filename))
        candidates.append(os.path.join(workspace_dir, "test_lmao", "test_2", filename))
        candidates.append(os.path.join(workspace_dir, filename))

    for path in candidates:
        if path and os.path.exists(path):
            return path
    return ""
