import json
from pathlib import Path
import numpy as np
DELTA, WRONG, MAX_BASE, MIN_N, STEP_S, REACT_S = 0.20, 0.40, 0.25, 2, 4.0, 0.7
LATE_S, WRONG_FROM_S, CALIB_BASE_S = 1.0, 2.0, 1.5   # typical reaction time to a new prompt: 1.5-2.5 s
SIGN_FILE = Path(__file__).with_name("live_logs") / "turn_sign.json"


def yaw(kps):
    k = np.asarray(kps, float); le, re_, nose = k[0], k[1], k[2]
    ax = re_ - le; d = np.linalg.norm(ax)
    return float(np.dot(nose - (le + re_) / 2, ax / d) / d) if d > 1 else None


def left_sign():
    """+1 if a turn to the own LEFT makes yaw grow on this camera, -1 if it makes it fall."""
    try:
        return int(json.loads(SIGN_FILE.read_text())["left_sign"])
    except Exception:
        return 1


def calibrate(samples, t0):
    """samples during 'turn to your LEFT and hold' (starting at t0) -> left_sign or None if no clear turn."""
    s = [(t - t0, y) for t, y in samples if y is not None and t >= t0]
    base = [y for t, y in s if t < CALIB_BASE_S]; late = [y for t, y in s if t >= CALIB_BASE_S + 1.5]
    if not base or len(late) < 3:
        return None
    m = float(np.median(late)) - float(np.median(base))
    return None if abs(m) < DELTA else (1 if m > 0 else -1)


def window_s():
    return REACT_S + 2 * STEP_S + LATE_S


def check2(samples, t0, dirs, lsign=None):
    """-> (passed, baseline, [extreme in the requested direction per step], [extreme in the opposite direction per step])"""
    lsign = left_sign() if lsign is None else lsign
    s = [(t - t0, y) for t, y in samples if y is not None and t >= t0]
    base = [y for t, y in s if t < REACT_S]
    if not base:
        return False, None, [0.0, 0.0], [0.0, 0.0]
    b = float(np.median(base)); ok = abs(b) < MAX_BASE; ext, wrong = [], []
    for k, d in enumerate(dirs):
        sign = lsign if d == "LEFT" else -lsign
        lo, hi = REACT_S + k * STEP_S, REACT_S + (k + 1) * STEP_S
        mv = [sign * (y - b) for t, y in s if lo <= t < hi + LATE_S]
        mw = [sign * (y - b) for t, y in s if lo + WRONG_FROM_S <= t < hi]
        ext.append(max(mv) if mv else 0.0); wrong.append(-min(mw) if mw else 0.0)
        ok = ok and sum(m > DELTA for m in mv) >= MIN_N and not any(m < -WRONG for m in mw)
    return bool(ok), b, ext, wrong
