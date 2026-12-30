"""Pure-NumPy heuristic gesture classifier for COCO-17 keypoints (WaveNet/MoveNet).

Ported from reference gestures.py with CONF=0.2 (matching movenet.py).
All gesture and frame-rate thresholds are preserved verbatim.
"""

import numpy as np

ARMS = {"L": (5, 7, 9), "R": (6, 8, 10)}  # shoulder, elbow, wrist
GESTURE_NAMES = ("WAVE", "BECKON", "SIDE_WAVE", "RAISE")
CONF = 0.2            # minimum keypoint score
WAVE_WIN = 3.0        # seconds of history (long enough for slow waves)
RAISE_HOLD = 2.0      # seconds a raise must be held
MAX_MEDIAN_DT = 0.13  # maximum allowed median frame gap (s) (~7.7+ FPS)


def swings(x, amp):
    """Count direction reversals larger than amp."""
    if len(x) == 0:
        return 0
    n, ref, d = 0, x[0], 0
    for v in x[1:]:
        if d >= 0 and v < ref - amp:
            n, d, ref = n + (d != 0), -1, v
        elif d <= 0 and v > ref + amp:
            n, d, ref = n + (d != 0), 1, v
        elif d == 1:
            ref = max(ref, v)
        elif d == -1:
            ref = min(ref, v)
    return n


def smooth(a):
    """Allocation-free exact 3-frame median filter to remove single-frame keypoint jumps."""
    if len(a) < 3:
        return a
    b = a.copy()
    a0, a1, a2 = a[:-2], a[1:-1], a[2:]
    b[1:-1] = np.clip(a0, np.minimum(a1, a2), np.maximum(a1, a2))
    return b


def select(t, kp, conf, ids, win):
    """Filter window history by keypoint confidence, span, and median frame gap."""
    if len(t) < 2:
        return None
    m = t >= t[-1] - win - 1e-6
    t, kp, conf = t[m], kp[m], conf[m]
    if len(t) < 2:
        return None
    ok = conf[:, ids].min(1) > CONF
    if ok.sum() < 8 or ok.mean() < 0.8:
        return None
    t, kp = t[ok], kp[ok]
    if len(t) < 2:
        return None
    if t[-1] - t[0] < 0.8 * win or np.median(np.diff(t)) > MAX_MEDIAN_DT:
        return None
    return t, smooth(kp)


def scale(kp, s, e):
    """Compute robust body scale from shoulder width and upper-arm length."""
    width = np.linalg.norm(kp[:, 5] - kp[:, 6], axis=1)
    upper = np.linalg.norm(kp[:, s] - kp[:, e], axis=1)
    return max(np.percentile(np.maximum(width, 1.3 * upper), 90), 1.0)


def facing(kp):
    """True when person's left shoulder is to the right of right shoulder (unmirrored)."""
    return np.median(kp[:, 5, 0] - kp[:, 6, 0]) > 0


def wave(t, kp, conf, s, e, w):
    """Detect WAVE, BECKON, or SIDE_WAVE for a single arm."""
    data = select(t, kp, conf, [5, 6, e, w], WAVE_WIN)
    if data is None:
        return None
    t, kp = data
    S = scale(kp, s, e)
    if not facing(kp) or np.mean((kp[:, w, 1] - kp[:, s, 1]) / S < 0.8) < 0.8:
        return None
    elbow = (kp[:, e] - (kp[:, 5] + kp[:, 6]) / 2) / S
    overhead = np.median(kp[:, w, 1] - kp[:, 0, 1]) < 0
    if elbow.std(0).max() > (0.35 if overhead else 0.15):
        return None
    fore = (kp[:, w] - kp[:, e]) / S
    amp = np.percentile(fore, 95, axis=0) - np.percentile(fore, 5, axis=0)
    axis = int(amp[1] > amp[0])
    if amp[axis] < (0.12 if axis else 0.2):
        return None
    n = swings(fore[:, axis], 0.5 * amp[axis])
    if n < 3 or n / (2 * (t[-1] - t[0])) > 3.5:
        return None
    if amp[axis] < 1.3 * amp[1 - axis]:
        return "WAVE"
    return "BECKON" if axis == 1 else "SIDE_WAVE"


def raised(t, kp, conf, s, e, w):
    """Detect strict raised hand: above nose, upright forearm, held still."""
    data = select(t, kp, conf, [0, 5, 6, e, w], RAISE_HOLD)
    if data is None:
        return None
    t, kp = data
    S = scale(kp, s, e)
    if not facing(kp):
        return None
    fore = (kp[:, w] - kp[:, e]) / S
    high = (kp[:, w, 1] - kp[:, 0, 1]) / S < -0.1
    upright = (fore[:, 1] < -0.35) & (np.abs(fore[:, 0]) < np.abs(fore[:, 1]))
    still = ((kp[:, w] - kp[:, s]) / S).std(0).max() < 0.15
    return "RAISE" if np.mean(high & upright) > 0.9 and still else None


def classify(t, kp, conf):
    """Classify gesture from t:(N,) s, kp:(N,17,2) px, conf:(N,17). Waves outrank raise."""
    for fn in (wave, raised):
        for side, ids in ARMS.items():
            label = fn(t, kp, conf, *ids)
            if label:
                return f"{label} ({side})"
    return None
