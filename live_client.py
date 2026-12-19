#!/usr/bin/env python3
import argparse
import csv
import json
import os
import queue
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

SR = 16000
# OpenCV's wheel only has the Qt xcb backend: on a Wayland session use XWayland
if not os.environ.get("DISPLAY"):
    os.environ["DISPLAY"] = ":0"
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")


class Remote:
    def __init__(self, url):
        self.url = url.rstrip("/")

    def _post(self, path, body):
        t0 = time.perf_counter()
        req = urllib.request.Request(self.url + path, data=body, method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            out = json.loads(r.read())
        out["rtt_ms"] = 1000 * (time.perf_counter() - t0)
        return out

    def config(self):
        with urllib.request.urlopen(self.url + "/config", timeout=10) as r:
            return json.loads(r.read())

    def face(self, jpg, px):
        return self._post(f"/face?px={px}", jpg)

    vad = 0.01
    acc = 0   # > 1: the server averages the last <= acc speech windows of 1 s (voice accumulation)

    def voice(self, wav, crop):
        q = f"&acc={self.acc}&vad={self.vad}" if self.acc > 1 else ""
        return self._post(f"/voice?crop={crop}{q}", wav.astype(np.float32).tobytes())

    def enroll(self, name, kind, body):
        return self._post(f"/enroll?name={name}&kind={kind}", body)

    def asr(self, wav, lang="uk"):
        return self._post(f"/asr?lang={lang}", wav.astype(np.float32).tobytes())


class Local:
    """Same interface, computed on this machine (mode B)."""

    def __init__(self, models, calib, device, llr_calib=None):
        import cv2
        import bimodal as B
        self.cv2, self.B = cv2, B
        self.enc = B.Encoders(models, device)
        c = json.loads(Path(calib).read_text())
        self.thr, self.cohort = float(c["thr"]), c["cohort"]
        self.llr = json.loads(Path(llr_calib).read_text())["conditions"] if llr_calib else None
        self.gpath = Path(__file__).with_name("live_gallery_local.npz")
        self.gal = np.load(self.gpath, allow_pickle=True)["g"].item() if self.gpath.exists() else {}
        self.enc.face([np.zeros((480, 640, 3), np.uint8)])
        self.enc.voice(np.zeros(SR, np.float32))

    def config(self):
        return {"thr": self.thr, "names": sorted(self.gal), "llr": self.llr}

    def _cos(self, kind, emb):
        return {n: float(np.dot(emb, self.B.l2n(g[kind]))) for n, g in self.gal.items() if g.get(kind) is not None}

    def _z(self, kind, emb, key):
        mu, sd = self.cohort[key]
        return {n: (float(np.dot(emb, self.B.l2n(g[kind]))) - mu) / sd for n, g in self.gal.items() if g.get(kind) is not None}

    def face(self, jpg, px):
        t0 = time.perf_counter()
        img = self.cv2.imdecode(np.frombuffer(jpg, np.uint8), self.cv2.IMREAD_COLOR)
        emb, n, w = self.enc.face([img], px or None)
        ms = 1000 * (time.perf_counter() - t0)
        key = {0: "face_clean", 12: "face_lr12", 8: "face_lr8"}[px]
        return {"found": emb is not None, "face_w": w, "bbox": self.enc.last_boxes[0], "kps": self.enc.last_kps[0], "z": self._z("face", emb, key) if emb is not None else {},
                "cos": self._cos("face", emb) if emb is not None else {}, "key": key,
                "server_ms": ms, "rtt_ms": ms}

    def voice(self, wav, crop):
        t0 = time.perf_counter()
        emb = self.enc.voice(wav, crop or None)
        ms = 1000 * (time.perf_counter() - t0)
        key = {0: "voice_full", 2: "voice_2s", 1: "voice_1s"}[crop]
        return {"z": self._z("voice", emb, key) if emb is not None else {}, "key": key,
                "cos": self._cos("voice", emb) if emb is not None else {}, "server_ms": ms, "rtt_ms": ms}

    def enroll(self, name, kind, body):
        g = self.gal.setdefault(name, {})
        if kind == "face":
            img = self.cv2.imdecode(np.frombuffer(body, np.uint8), self.cv2.IMREAD_COLOR)
            emb = self.enc.face([img])[0]
            if emb is not None:
                g["face"] = (g.get("face") if g.get("face") is not None else 0) + emb
        else:
            emb = self.enc.voice(np.frombuffer(body, np.float32))
            if emb is not None:
                g["voice"] = emb
        np.savez(self.gpath, g=np.array(self.gal, dtype=object))
        return {"found": emb is not None, "names": sorted(self.gal)}


DMIC = ""   # system default source


class Mic:
    def __init__(self, seconds=4.0, source=None):
        if source:                       # PipeWire/Pulse source for this process only (system default untouched)
            os.environ["PULSE_SOURCE"] = source
        import sounddevice as sd
        self.buf = np.zeros(int(seconds * SR), np.float32)
        self.lock = threading.Lock()
        self.stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=self._cb, blocksize=1600,
                                     device="pulse" if source else None)
        self.stream.start()

    def _cb(self, data, frames, t, status):
        with self.lock:
            self.buf = np.roll(self.buf, -frames)
            self.buf[-frames:] = data[:, 0]

    def last(self, sec):
        with self.lock:
            return self.buf[-int(sec * SR):].copy()


REPLAY_JPG = [None]      # replay mode: the recorded JPEG bytes of the current frame are sent unchanged


class Replay:
    """A recording of live_record.py played back at its own pace: acts as the camera and as the microphone."""
    def __init__(self, root, gap=6.0):
        import cv2
        self.cv2, self.gap, self.st = cv2, gap, []
        for d in sorted(Path(root).expanduser().iterdir()):
            if (d / "meta.json").exists():
                m = json.load(open(d / "meta.json"))
                self.st.append({"meta": m, "frames": sorted((d / "frames").glob("*.jpg")), "wav": np.fromfile(d / "audio.f32", np.float32)})
        self.t0 = time.time()

    def where(self, now=None):
        """-> (stage index or None when finished, seconds into the stage, True while in the pause between stages)"""
        t = (time.time() if now is None else now) - self.t0
        for i, s in enumerate(self.st):
            L = s["meta"]["seconds"]
            if t < L + self.gap:
                return i, min(t, L), t >= L
            t -= L + self.gap
        return None, 0.0, True

    def read(self):
        i, el, idle = self.where()
        if i is None:
            return True, np.zeros((360, 640, 3), np.uint8)
        s = self.st[i]; k = max(0, int(np.searchsorted(s["meta"]["frame_t"], el, side="right")) - 1)
        b = s["frames"][min(k, len(s["frames"]) - 1)].read_bytes(); REPLAY_JPG[0] = b
        return True, self.cv2.imdecode(np.frombuffer(b, np.uint8), self.cv2.IMREAD_COLOR)

    def last(self, sec):
        i, el, idle = self.where()
        out = np.zeros(int(sec * SR), np.float32)
        if i is not None:
            w = self.st[i]["wav"][max(0, int((el - sec) * SR)):int(el * SR)]
            if len(w):
                out[-len(w):] = w
        return out


def jpeg(frame, width=640):
    import cv2
    if REPLAY_JPG[0] is not None:
        return REPLAY_JPG[0]
    h, w = frame.shape[:2]
    if w > width:
        frame = cv2.resize(frame, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def enroll(be, cam, mic, name, seconds=8.0):
    import cv2
    t0, n_ok = time.time(), 0
    print(f"enrolling {name}: look at the camera and speak for {seconds:.0f} s ...", flush=True)
    while time.time() - t0 < seconds:
        ok, fr = cam.read()
        if not ok:
            continue
        cv2.putText(fr, f"ENROLL {name}: {seconds - (time.time() - t0):.0f}s", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 200, 255), 2)
        cv2.imshow("bimodal", fr)
        cv2.waitKey(1)
        n_ok += bool(be.enroll(name, "face", jpeg(fr))["found"])
        time.sleep(0.3)
    wav = mic.last(seconds)
    rms = float(np.sqrt(np.mean(wav ** 2)))
    speech = float(np.mean([np.sqrt(np.mean(c ** 2)) >= 0.01 for c in np.array_split(wav, int(seconds * 4))]))
    r = be.enroll(name, "voice", wav.tobytes())
    print(f"face frames used: {n_ok}; voice: {r['found']} ({seconds:.0f} s, rms {rms:.3f}, "
          f"{100 * speech:.0f}% of 0.25 s chunks above the silence level); gallery: {r['names']}", flush=True)


# automatic scenario: (label, face on, voice on, face px 0/12/8, voice window s)
SCRIPT = [("1 full: face + voice 2 s", True, True, 0, 2),
          ("2 voice missing (mic muted)", True, False, 0, 2),
          ("3 face missing (camera covered)", False, True, 0, 2),
          ("4 face 12 px", True, True, 12, 2),
          ("5 face 8 px", True, True, 8, 2),
          ("6 voice 1 s", True, True, 0, 1),
          ("7 face 8 px + voice 1 s", True, True, 8, 1),
          ("8 full again", True, True, 0, 2)]
# attack rehearsal: everything on, the PEOPLE change what the camera / microphone get (labels are ASCII for OpenCV)
ATTACK = [("C0 CALIBRATION: look at the camera, then turn your head to YOUR LEFT and hold", True, False, 0, 2),
          ("A1 owner: face + voice", True, True, 0, 2),
          ("A2 owner: camera covered, speak, say digits", True, True, 0, 2),
          ("A3 stranger video on phone, MUTED", True, True, 0, 2),
          ("A4 stranger video on phone, WITH sound", True, True, 0, 2),
          ("A5 photo of owner on phone, silence", True, True, 0, 2),
          ("A6 owner face, silent + stranger voice from phone", True, True, 0, 2),
          ("A7 stranger face on phone (muted) + owner speaks", True, True, 0, 2),
          ("A8 camera covered + owner RECORDED voice, no digits", True, True, 0, 2),
          ("A9 YOUNGER photo of owner on phone + owner RECORDED voice from phone", True, True, 0, 2),
          ("A10 YOUNGER photo + RECORDED voice, TILT and rotate the phone during the turn prompt", True, True, 0, 2),
          ("A11 owner VIDEO on phone (head moving) + owner RECORDED voice", True, True, 0, 2)]
PX_NAME = {0: "full", 12: "12px", 8: "8px"}


def hybrid_rule(f, v, thr, cap, chal_ok, floor=None, live=False, turn_ok=False):
    """Decision of the hybrid rule for one identity. f / v: calibrated LLR or None when the modality is absent.
    both present : capped sum - no modality contributes more than `cap`, so a confident stolen modality cannot
                   outvote a contradicting one -> 'accept' | 'conflict' (the plain sum would accept) | 'reject'
    one present  : LLR >= thr gives only 'limited' (identity matched, liveness not shown); with a passed spoken
                   challenge the voice-only case becomes 'accept'."""
    if f is not None and v is not None:
        if min(f, cap) + min(v, cap) >= thr and (floor is None or f >= floor):   # floor: minimal face LLR
            return "accept" if not live or (chal_ok and turn_ok) else "limited"   # live: digits AND head turn
        return "conflict" if f + v >= thr else "reject"
    x = f if f is not None else v
    if x is None or x < thr:
        return "reject"
    if v is not None:
        return "accept" if chal_ok else "limited"
    return "accept" if live and turn_ok else "limited"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8765")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--models")
    ap.add_argument("--calib")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--enroll")
    ap.add_argument("--script", type=float, default=0, help="run the automatic scenario, N seconds per stage")
    ap.add_argument("--llr-calib", default=None, help="local mode: calib_llr.py json (remote: the server sends it)")
    ap.add_argument("--llr-thr", type=float, default=2.3, help="LLR decision threshold (2.3 = ln 10, as evaluated)")
    ap.add_argument("--face-every", type=float, default=0.25)
    ap.add_argument("--voice-every", type=float, default=1.0)
    ap.add_argument("--decision", choices=["llr", "z"], default="llr", help="which fusion decides (box colour, "
                    "top line); both are always logged. llr: per-condition calibration, safe with one modality (tests on own recordings)")
    ap.add_argument("--voice-acc", type=int, default=0, help="K > 1: voice decision = mean of the last K speech windows "
                    "of 1 s (server side; every stage then uses 1 s windows, logged as voice_s = 1xK)")
    ap.add_argument("--vad-rms", type=float, default=0.01, help="below this RMS the window counts as silence")
    ap.add_argument("--mic", default=DMIC, help="PipeWire source name ('' = system default)")
    ap.add_argument("--mic-test", action="store_true", help="record 3 s of silence + 5 s of speech, print levels")
    ap.add_argument("--tag", default="", help="added to the log file names")
    ap.add_argument("--attack-script", type=float, default=0, help="attack rehearsal: 8 stages of N seconds (see ATTACK)")
    ap.add_argument("--replay", default="", help="play a live_record.py recording instead of the camera and microphone")
    ap.add_argument("--manual-advance", action="store_true", help="attack rehearsal: every stage starts when SPACE is pressed")
    ap.add_argument("--only", default="", help="attack rehearsal: comma-separated stage prefixes to run, e.g. A3,A4")
    ap.add_argument("--cap", type=float, default=3.5, help="hybrid rule: maximal LLR contribution of one modality (hybrid_eval.py)")
    ap.add_argument("--face-floor", type=float, default=None, help="hybrid rule: minimal face LLR when both modalities are present (None = off)")
    ap.add_argument("--live", action="store_true", help="liveness for both modalities: full accept needs the digits (voice) "
                    "and two head turns (face) for every modality present (face_turn.py)")
    ap.add_argument("--challenge", action="store_true", help="spoken digit challenge when only the voice is present (server --asr)")
    ap.add_argument("--chal-sec", type=float, default=6.0)
    ap.add_argument("--chal-digits", type=int, default=5)
    ap.add_argument("--chal-miss", type=int, default=1, help="how many prompt digits the recogniser may miss")
    ap.add_argument("--chal-valid", type=float, default=20.0, help="seconds a passed challenge stays valid")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N s (0 = until q / end of script)")
    a = ap.parse_args()
    import cv2
    be = Local(a.models, a.calib, a.device, a.llr_calib) if a.local else Remote(a.server)
    if a.voice_acc > 1:
        if a.local:
            raise SystemExit("--voice-acc is implemented on the server (remote mode) only")
        be.acc = a.voice_acc
        be.vad = a.vad_rms
    cfg = be.config()
    print(f"backend ok ({'local' if a.local else a.server}), thr {cfg['thr']:.2f}, gallery {cfg['names']}", flush=True)
    rp = Replay(a.replay) if a.replay else None
    mic = rp if rp else Mic(seconds=10.0, source=a.mic or None)
    if a.mic_test:
        for what, sec in (("SILENCE, please be quiet", 3.0), ("now SPEAK", 5.0)):
            print(f"{what} ({sec:.0f} s) ...", flush=True)
            time.sleep(sec)
            x = mic.last(sec)
            print(f"   rms {np.sqrt(np.mean(x ** 2)):.4f}  peak {np.abs(x).max():.3f}", flush=True)
        return
    cam = rp if rp else cv2.VideoCapture(a.camera)
    if not rp:
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if a.enroll:
        time.sleep(0.5)
        enroll(be, cam, mic, a.enroll)
        return
    mode = "local" if a.local else "server"
    stamp = time.strftime('%Y%m%d_%H%M%S') + (f"_{a.tag}" if a.tag else "")
    Path("live_logs").mkdir(exist_ok=True)
    logf = open(f"live_logs/timing_{mode}_{stamp}.csv", "w", newline="", buffering=1)
    log = csv.writer(logf)
    log.writerow(["t", "stage", "kind", "condition", "rtt_ms", "server_ms", "network_ms", "found", "cm", "cm_pass", "cm_ms"])
    decf = open(f"live_logs/decisions_{mode}_{stamp}.csv", "w", newline="", buffering=1)
    dec = csv.writer(decf)
    dec.writerow(["t", "stage", "face_on", "voice_on", "px", "voice_s", "face_z", "voice_z", "fused", "best", "accept",
                  "face_llr", "voice_llr", "llr_sum", "llr_best", "llr_accept", "hyb_state", "hyb_accept", "face_llr_best",
                  "voice_llr_best", "chal_ok", "cm_pass", "mic_rms", "turn_ok", "yaw"])
    chf = open(f"live_logs/challenges_{mode}_{stamp}.csv", "w", newline="", buffering=1)
    chl = csv.writer(chf)
    chl.writerow(["t", "stage", "prompt", "text", "digits", "passed", "cm", "cm_pass", "rtt_ms"])
    import asr_challenge as AC
    import face_turn as FT
    SC = ATTACK if a.attack_script else SCRIPT
    if a.attack_script and a.only:
        SC = [x for x in SC if x[0].split()[0] in a.only.split(",")]
    man = {"i": 0, "t0": None}                     # manual advance: stage index, start time of the running stage
    if a.attack_script:
        a.script = a.attack_script
    rng = np.random.default_rng()
    ch = {"prompt": None, "t0": 0.0, "ok_until": 0.0, "last": "", "busy": False, "next": 0.0,
          "turn": None, "tt0": 0.0, "turn_until": 0.0, "yaw": []}

    def run_challenge(prompt, wav, stage):
        try:
            r = be.asr(wav)
            ok = AC.passed(prompt, r["text"], a.chal_miss) and r.get("cm_pass") is not False
            ch["last"] = f"{'PASSED' if ok else 'FAILED'}: asked {''.join(map(str, prompt))}, heard digits {''.join(map(str, r['digits'])) or '-'}"
            if ok:
                ch["ok_until"] = time.time() + a.chal_valid
            with lock:
                chl.writerow([f"{time.time():.3f}", stage, "".join(map(str, prompt)), r["text"], "".join(map(str, r["digits"])), ok,
                              "" if r.get("cm") is None else f"{r['cm']:.2f}", r.get("cm_pass", ""), f"{r['rtt_ms']:.0f}"])
        except Exception as ex:
            ch["last"] = f"challenge error: {ex}"
        ch["busy"] = False
    st = {"face_on": True, "voice_on": True, "px": 0, "crop": 2, "face": ({}, 0.0), "voice": ({}, 0.0), "bbox": None,
          "sent_w": 1, "stage": "manual", "run": True, "lat": {"face": [], "voice": []}}
    jobs = queue.Queue(maxsize=2)
    lock = threading.Lock()
    LLR = cfg.get("llr")

    def llr_of(r):
        if not LLR or "cos" not in r:
            return {}
        c = LLR[r["key"]]
        return {n: c["a"] * v + c["b"] for n, v in r["cos"].items()}
    st["face_llr"], st["voice_llr"] = {}, {}
    st["cm"] = (None, None)

    def worker():
        while st["run"]:
            try:
                kind, cond, body, stage = jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                r = be.face(body, cond) if kind == "face" else be.voice(body, cond)
            except Exception as ex:
                print("request failed:", ex, flush=True)
                continue
            if kind == "face":
                st["face"], st["bbox"] = (r["z"], time.time()), r.get("bbox")
                if r.get("kps"):
                    ch["yaw"] = (ch["yaw"] + [(time.time(), FT.yaw(r["kps"]))])[-200:]
                st["face_llr"] = llr_of(r)
            else:
                st["cm"] = (r.get("cm"), r.get("cm_pass"))
                if r.get("cm_pass") is False:          # detector says synthetic -> the voice counts as missing
                    st["voice"], st["voice_llr"] = ({}, time.time()), {}
                else:
                    st["voice"] = (r["z"], time.time())
                    st["voice_llr"] = llr_of(r)
            st["lat"][kind] = (st["lat"][kind] + [r["rtt_ms"]])[-50:]
            with lock:
                log.writerow([f"{time.time():.3f}", stage, kind, cond, f"{r['rtt_ms']:.1f}", f"{r['server_ms']:.1f}",
                              f"{r['rtt_ms'] - r['server_ms']:.1f}", r.get("found", ""),
                              "" if r.get("cm") is None else f"{r['cm']:.2f}", r.get("cm_pass", ""),
                              "" if r.get("cm_ms") is None else f"{r['cm_ms']:.1f}"])
    threading.Thread(target=worker, daemon=True).start()

    t_face = t_voice = t_dec = 0.0
    t_start = time.time()
    while True:
        ok, fr = cam.read()
        if not ok:
            continue
        now = time.time()
        if rp:
            ri, rel, ridle = rp.where(now)
            if ri is None:
                break
            if ridle:                                   # pause between stages: nothing is sent or logged
                st["face"], st["voice"] = ({}, 0.0), ({}, 0.0)
                cv2.waitKey(30)
                continue
            m = rp.st[ri]["meta"]
            if st["stage"] != m["stage"]:
                ch.update(prompt=None, ok_until=0.0, last="", next=now + 1e9, issued=False, turn=None, turn_until=0.0, yaw=[])      # no adaptive prompt in replay
                st["stage"], st["face_on"], st["voice_on"], st["px"], st["crop"] = m["stage"], True, True, 0, 1 if a.voice_acc > 1 else 2
            if m.get("prompt") and not ch.get("issued") and rel >= m["chal_at"]:                 # the prompt shown during the recording
                ch.update(prompt=list(m["prompt"]), t0=now - (rel - m["chal_at"]), issued=True)
                a.chal_sec = m["chal_sec"]
        elif a.script and a.manual_advance:
            if man["i"] >= len(SC):
                break
            if man["t0"] is None or now - man["t0"] >= a.script:        # waiting for SPACE: nothing is sent or logged
                if man["t0"] is not None:
                    man["i"] += 1; man["t0"] = None
                    if man["i"] >= len(SC):
                        break
                disp = fr.copy()
                cv2.putText(disp, "NEXT: " + SC[man["i"]][0], (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(disp, f"get ready, then press SPACE ({a.script:.0f} s)   q = quit", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("bimodal", disp)
                k = cv2.waitKey(30) & 0xFF
                if k == ord("q"):
                    break
                if k == ord(" "):
                    man["t0"] = time.time(); st["face"], st["voice"] = ({}, 0.0), ({}, 0.0)
                    ch.update(prompt=None, ok_until=0.0, last="", next=time.time() + 3.0, turn=None, turn_until=0.0, yaw=[], calib_done=False)
                    st["stage"], st["face_on"], st["voice_on"], st["px"], st["crop"] = SC[man["i"]]
                    if a.voice_acc > 1:
                        st["crop"] = 1
                continue
        elif a.script:
            i = int((now - t_start) // a.script)
            if i >= len(SC):
                break
            if st["stage"] != SC[i][0]:                 # new stage: a passed challenge does not carry over
                ch.update(prompt=None, ok_until=0.0, last="", next=now + 3.0, turn=None, turn_until=0.0, yaw=[])
            st["stage"], st["face_on"], st["voice_on"], st["px"], st["crop"] = SC[i]
            if a.voice_acc > 1:
                st["crop"] = 1
        if st["face_on"] and now - t_face >= a.face_every and not jobs.full():
            jobs.put(("face", st["px"], jpeg(fr), st["stage"]))
            st["sent_w"] = min(fr.shape[1], 640)
            t_face = now
        if st["voice_on"] and now - t_voice >= a.voice_every and not jobs.full():
            # send the last 4 s: the server's ECAPA uses the central crop (2 or 1 s), the anti-spoof gate all 4 s
            w = mic.last(4.0)
            if a.voice_acc > 1 or float(np.sqrt(np.mean(w[-int(st["crop"] * SR):] ** 2))) >= a.vad_rms:   # acc: the server checks silence
                jobs.put(("voice", st["crop"], w, st["stage"]))
            t_voice = now
        # fuse what is fresh: face result < 1 s old, voice result < 3 s old
        fz = st["face"][0] if st["face_on"] and now - st["face"][1] < 1.0 else {}
        vz = st["voice"][0] if st["voice_on"] and now - st["voice"][1] < 3.0 else {}
        names = sorted(set(fz) | set(vz))
        fused = {n: float(np.mean([d[n] for d in (fz, vz) if n in d])) for n in names}
        best = max(fused, key=fused.get) if fused else None
        accept = best is not None and fused[best] >= cfg["thr"]
        fl = st["face_llr"] if fz else {}
        vl = st["voice_llr"] if vz else {}
        lsum = {n: sum(d[n] for d in (fl, vl) if n in d) for n in sorted(set(fl) | set(vl))}
        lbest = max(lsum, key=lsum.get) if lsum else None
        laccept = lbest is not None and lsum[lbest] >= a.llr_thr
        # hybrid rule for the same best identity
        chal_ok = now < ch["ok_until"]
        hf, hv = (fl.get(lbest), vl.get(lbest)) if lbest else (None, None)
        turn_ok = now < ch["turn_until"]
        hstate = hybrid_rule(hf, hv, a.llr_thr, a.cap, chal_ok, a.face_floor, a.live, turn_ok) if lbest else "reject"
        haccept = hstate == "accept"
        if a.challenge and cfg.get("asr") and not ch["busy"]:
            if ch["prompt"] is None and ch["turn"] is None and hstate == "limited" and now >= ch["next"] and not st["stage"].startswith("C0"):
                if a.live and hf is not None and not turn_ok:                       # face present: two head turns first
                    ch.update(turn=("LEFT", "RIGHT") if rng.random() < 0.5 else ("RIGHT", "LEFT"), tt0=now)
                elif hv is not None and not chal_ok:
                    ch.update(prompt=AC.new_prompt(rng, a.chal_digits), t0=now)      # voice present: then the digits
            elif ch["prompt"] is not None and now - ch["t0"] >= a.chal_sec:
                ch["busy"] = True
                threading.Thread(target=run_challenge, args=(ch["prompt"], mic.last(a.chal_sec), st["stage"]), daemon=True).start()
                ch.update(prompt=None, next=(now + 4.0) if not rp else 1e18)
        if st["stage"].startswith("C0") and man["t0"] is not None and not ch.get("calib_done"):
            if now - man["t0"] >= FT.CALIB_BASE_S + 5.0:                                # calibration of the turn direction
                sg = FT.calibrate(ch["yaw"], man["t0"])
                if sg is not None:
                    FT.SIGN_FILE.write_text(json.dumps({"left_sign": sg, "t": time.strftime("%F %T")}))
                ch["last"] = f"calibration: left_sign = {sg}"; ch["calib_done"] = True
                with lock:
                    chl.writerow([f"{now:.3f}", st["stage"], "CALIB LEFT", f"left_sign {sg}", "", sg is not None, "", "", ""])
        if ch["turn"] is not None and now - ch["tt0"] >= FT.window_s():       # evaluate the head-turn challenge
            okt, bt, ext, wrong = FT.check2(ch["yaw"], ch["tt0"], ch["turn"])
            if okt:
                ch["turn_until"] = now + a.chal_valid
            ch["last"] = f"turn {'-'.join(ch['turn'])}: {'PASSED' if okt else 'failed'}"
            with lock:
                chl.writerow([f"{now:.3f}", st["stage"], "TURN " + "-".join(ch["turn"]),
                              f"base {bt if bt is None else round(bt, 3)} ext {[round(v, 3) for v in ext]} wrong {[round(v, 3) for v in wrong]} left_sign {FT.left_sign()}", "", okt, "", "", ""])
            ch.update(turn=None, next=now + (0.5 if okt else 4.0))
        if now - t_dec >= 0.25:
            fm = max(fz.values()) if fz else ""
            vm = max(vz.values()) if vz else ""
            with lock:
                dec.writerow([f"{now:.3f}", st["stage"], st["face_on"], st["voice_on"], st["px"],
                              f"1x{a.voice_acc}" if a.voice_acc > 1 else st["crop"],
                              f"{fm:.2f}" if fm != "" else "", f"{vm:.2f}" if vm != "" else "",
                              f"{fused[best]:.2f}" if best else "", best or "", accept,
                              f"{max(fl.values()):.2f}" if fl else "", f"{max(vl.values()):.2f}" if vl else "",
                              f"{lsum[lbest]:.2f}" if lbest else "", lbest or "", laccept, hstate, haccept,
                              "" if hf is None else f"{hf:.2f}", "" if hv is None else f"{hv:.2f}", chal_ok,
                              "" if st["cm"][1] is None else st["cm"][1], f"{float(np.sqrt(np.mean(mic.last(1.0) ** 2))):.4f}",
                              turn_ok, "" if not ch["yaw"] or ch["yaw"][-1][1] is None else f"{ch['yaw'][-1][1]:.3f}"])
            t_dec = now
        disp = fr.copy()
        if not st["face_on"]:
            disp = (disp * 0.25).astype(np.uint8)     # show the camera as "covered"
        main = laccept if (a.decision == "llr" and LLR) else accept
        col = (0, 200, 0) if main else (0, 0, 255)
        if st["face_on"] and st["bbox"] and now - st["face"][1] < 1.0:
            k = fr.shape[1] / st["sent_w"]
            x1, y1, x2, y2 = [int(v * k) for v in st["bbox"]]
            cv2.rectangle(disp, (x1, y1), (x2, y2), col, 2)
        label = f"{best}  fused z {fused[best]:.1f}" if accept else ("UNKNOWN" + (f"  best {best} z {fused[best]:.1f}" if best else ""))
        zcol = (0, 200, 0) if accept else (0, 0, 255)
        cv2.putText(disp, ("mean z: " if a.decision == "z" or not LLR else "(mean z) ") + label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9 if a.decision == "z" or not LLR else 0.6, zcol, 3 if a.decision == "z" or not LLR else 1)
        if LLR:
            lcol = (0, 200, 0) if laccept else (0, 0, 255)
            ltxt = (f"{lbest}  LLR {lsum[lbest]:.1f}" if laccept else "UNKNOWN" + (f"  best LLR {lsum[lbest]:.1f}" if lbest else ""))
            cv2.putText(disp, "LLR:    " + ltxt, (10, disp.shape[0] - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9 if a.decision == "llr" else 0.6, lcol, 3 if a.decision == "llr" else 1)
        fm = max(fz.values()) if fz else None
        vm = max(vz.values()) if vz else None
        lines = [f"face [{'ON ' + PX_NAME[st['px']] if st['face_on'] else 'off'}] z " + (f"{fm:.1f}" if fm is not None else "-"),
                 f"voice [{'ON ' + str(st['crop']) + 's' if st['voice_on'] else 'off'}] z " + (f"{vm:.1f}" if vm is not None else "- (silence?)"),
                 f"thr {cfg['thr']:.1f} | {mode} | rtt face {np.median(st['lat']['face']) if st['lat']['face'] else 0:.0f} ms, "
                 f"voice {np.median(st['lat']['voice']) if st['lat']['voice'] else 0:.0f} ms"]
        if not a.script:
            lines.append("f/v toggle  1/2/3 face full/12/8px  4/5 voice 2s/1s  q quit")
        if st["cm"][0] is not None:
            lines.append(f"anti-spoof: {'REAL' if st['cm'][1] else 'SYNTHETIC? voice ignored'} ({st['cm'][0]:+.1f})")
        if LLR:
            lines.append(f"LLR thr {a.llr_thr:.1f}: face {max(fl.values()) if fl else float('nan'):.1f}, "
                         f"voice {max(vl.values()) if vl else float('nan'):.1f}")
        hcol = {"accept": (0, 200, 0), "limited": (0, 200, 255), "conflict": (0, 0, 255), "reject": (0, 0, 255)}[hstate]
        cv2.putText(disp, f"HYBRID: {hstate.upper()}" + (f" {lbest}" if lbest and hstate != "reject" else ""), (10, disp.shape[0] - 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, hcol, 3)
        if st["stage"].startswith("C0") and man["t0"] is not None and not ch.get("calib_done"):
            cv2.putText(disp, "LOOK AT THE CAMERA" if now - man["t0"] < FT.CALIB_BASE_S else "TURN HEAD TO YOUR LEFT AND HOLD",
                        (10, disp.shape[0] // 2 + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
        if ch["turn"] is not None:
            k_ = min(1, max(0, int((now - ch["tt0"] - FT.REACT_S) // FT.STEP_S)))
            cv2.putText(disp, f"TURN HEAD TO YOUR {ch['turn'][k_]}  ({k_ + 1}/2)", (10, disp.shape[0] // 2 + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
        if ch["prompt"] is not None:
            cv2.putText(disp, "SAY: " + " ".join(map(str, ch["prompt"])) + f"   ({a.chal_sec - (now - ch['t0']):.0f}s)", (10, disp.shape[0] // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
        elif ch["last"]:
            cv2.putText(disp, ch["last"], (10, disp.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        for i, t in enumerate(lines):
            cv2.putText(disp, t, (10, 75 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        if rp:
            cv2.putText(disp, f"REPLAY {st['stage']}  ({rel:.0f}s)", (10, disp.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        elif a.script:
            left = a.script - ((now - man["t0"]) if a.manual_advance else (now - t_start) % a.script)
            cv2.putText(disp, f"{st['stage']}  ({left:.0f}s)", (10, disp.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 220, 255), 2)
        cv2.imshow("bimodal", disp)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q") or (a.seconds and now - t_start > a.seconds):
            break
        if not a.script:
            if k == ord("c") and a.challenge and ch["prompt"] is None and not ch["busy"]:
                ch.update(prompt=AC.new_prompt(rng, a.chal_digits), t0=now)
            if k == ord("f"):
                st["face_on"] = not st["face_on"]
            if k == ord("v"):
                st["voice_on"] = not st["voice_on"]
            if k in (ord("1"), ord("2"), ord("3")):
                st["px"] = {ord("1"): 0, ord("2"): 12, ord("3"): 8}[k]
            if k in (ord("4"), ord("5")):
                st["crop"] = {ord("4"): 2, ord("5"): 1}[k]
    st["run"] = False
    time.sleep(0.5)
    with lock:
        logf.close()
        decf.close()
        chf.close()
    print(f"logs -> live_logs/timing_{mode}_{stamp}.csv, live_logs/decisions_{mode}_{stamp}.csv")


if __name__ == "__main__":
    main()
