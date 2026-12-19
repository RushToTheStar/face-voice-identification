#!/usr/bin/env python3
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

import bimodal as B


class State:
    def __init__(self, a):
        self.enc = B.Encoders(a.models, a.device, voice_enc=a.voice_enc)
        # scores are only comparable within one voice encoder: its own calibration, LLR calibration and gallery
        if a.voice_enc != "ecapa":
            for p in (a.calib, a.llr_calib):
                if p and a.voice_enc not in Path(p).name:
                    raise SystemExit(f"{p} is not a {a.voice_enc} calibration (expected e.g. results/calib_{a.voice_enc}_thr.json)")
        elif any(m in Path(p).name for p in (a.calib, a.llr_calib or "") for m in ("-LM",)):
            raise SystemExit("ECAPA voice encoder with a WeSpeaker calibration file")
        calib = json.loads(Path(a.calib).read_text())
        self.thr = float(calib["thr"]) if a.thr is None else a.thr
        self.cohort = calib["cohort"]
        self.llr = json.loads(Path(a.llr_calib).read_text())["conditions"] if a.llr_calib else None
        self.cm = None
        if a.cm:
            from cm_model import CM
            self.cm = CM(a.cm, a.device)
            self.cm.score(np.zeros(32000, np.float32))
        self.path = Path(a.gallery)
        self.gal = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=True)
            enc = str(z["voice_enc"]) if "voice_enc" in z.files else "ecapa"
            if enc != a.voice_enc:
                raise SystemExit(f"{self.path} was enrolled with {enc}, server runs {a.voice_enc}: use another --gallery and re-enrol")
            self.gal = z["g"].item()
        self.voice_enc = a.voice_enc
        self.vbuf = []
        self.asr = None
        if a.asr:                       # liveness challenge (asr_challenge.py): Whisper, loaded once
            from asr_challenge import ASR
            self.asr = ASR(a.asr, a.device, cache=str(Path(a.models) / "hf"))
            self.asr.text(np.zeros(32000, np.float32))
        # warm-up so the first timed request does not include CUDA initialisation
        dummy = np.zeros((480, 640, 3), np.uint8)
        self.enc.face([dummy])
        self.enc.voice(np.zeros(16000, np.float32))

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, g=np.array(self.gal, dtype=object), voice_enc=self.voice_enc)

    def cos(self, kind, emb):
        return {n: float(np.dot(emb, B.l2n(g[kind]))) for n, g in self.gal.items() if g.get(kind) is not None}

    def z(self, kind, emb, key):
        mu, sd = self.cohort[key]
        out = {}
        for n, g in self.gal.items():
            e = g.get(kind)
            if e is not None:
                out[n] = (float(np.dot(emb, B.l2n(e))) - mu) / sd
        return out


def make_handler(S):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, obj, code=200):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if urlparse(self.path).path == "/config":
                return self.reply({"thr": S.thr, "names": sorted(S.gal), "llr": S.llr, "asr": S.asr is not None})
            self.reply({"error": "unknown"}, 404)

        def do_POST(self):
            import cv2
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            t0 = time.perf_counter()
            if u.path in ("/face", "/enroll") and (u.path == "/face" or q.get("kind") == "face"):
                img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
                t1 = time.perf_counter()
                px = int(q.get("px", 0)) or None
                emb, n, w = S.enc.face([img], px)
                t2 = time.perf_counter()
                if u.path == "/enroll":
                    if emb is not None:
                        g = S.gal.setdefault(q["name"], {})
                        g["face"] = (g.get("face") if g.get("face") is not None else 0) + emb
                        S.save()
                    return self.reply({"found": emb is not None, "names": sorted(S.gal)})
                key = {None: "face_clean", 12: "face_lr12", 8: "face_lr8"}[px]
                return self.reply({"found": emb is not None, "face_w": w, "bbox": S.enc.last_boxes[0], "kps": S.enc.last_kps[0],
                                   "z": S.z("face", emb, key) if emb is not None else {},
                                   "cos": S.cos("face", emb) if emb is not None else {}, "key": key,
                                   "decode_ms": 1000 * (t1 - t0), "embed_ms": 1000 * (t2 - t1),
                                   "server_ms": 1000 * (time.perf_counter() - t0)})
            if u.path in ("/voice", "/enroll"):
                wav = np.frombuffer(body, np.float32)
                crop = float(q.get("crop", 0)) or None
                emb = S.enc.voice(wav, crop)
                t_cm = time.perf_counter()
                cm = S.cm.score(wav) if (S.cm is not None and u.path == "/voice") else None
                cm_ms = 1000 * (time.perf_counter() - t_cm)
                if u.path == "/enroll":
                    if emb is not None:
                        S.gal.setdefault(q["name"], {})["voice"] = emb
                        S.save()
                    return self.reply({"found": emb is not None, "names": sorted(S.gal)})
                key = {None: "voice_full", 2.0: "voice_2s", 1.0: "voice_1s"}.get(crop, "voice_full")
                n_acc = 0
                acc = int(q.get("acc", 0))
                if acc > 1 and crop:
                    # accumulation: mean of the last <= acc speech windows (embeddings), silent windows skipped.
                    # The window is the central crop of what the client sent (same as the encoder uses).
                    c0 = max(0, (len(wav) - int(crop * 16000)) // 2); seg = wav[c0:c0 + int(crop * 16000)]
                    now = time.time()
                    S.vbuf = [(t, e) for t, e in S.vbuf if now - t < acc * 1.0 + 1.5]
                    if emb is not None and float(np.sqrt(np.mean(seg ** 2))) >= float(q.get("vad", 0.01)):
                        S.vbuf.append((now, B.l2n(emb)))
                    S.vbuf = S.vbuf[-acc:]
                    n_acc = len(S.vbuf)
                    if n_acc:
                        emb = B.l2n(np.mean([e for _, e in S.vbuf], axis=0))
                        # >= 2 windows: scored with the 2 s calibration (conservative: the mean of k x 1 s is
                        # at least as reliable as one 2 s window, see voice_short.py)
                        key = "voice_2s" if n_acc >= 2 else "voice_1s"
                    else:
                        emb = None
                return self.reply({"z": S.z("voice", emb, key) if emb is not None else {}, "key": key, "n_acc": n_acc,
                                   "cos": S.cos("voice", emb) if emb is not None else {},
                                   "cm": cm, "cm_pass": None if cm is None else bool(cm >= S.cm.thr), "cm_ms": cm_ms,
                                   "embed_ms": 1000 * (time.perf_counter() - t0), "server_ms": 1000 * (time.perf_counter() - t0)})
            if u.path == "/asr":
                if S.asr is None:
                    return self.reply({"error": "server started without --asr"}, 400)
                import asr_challenge as AC
                wav = np.frombuffer(body, np.float32)
                txt = S.asr.text(wav, q.get("lang", "uk"))
                cm = S.cm.score(wav) if S.cm is not None else None
                return self.reply({"text": txt, "digits": AC.digits(txt), "cm": cm, "cm_pass": None if cm is None else bool(cm >= S.cm.thr),
                                   "server_ms": 1000 * (time.perf_counter() - t0)})
            if u.path == "/reset":
                S.gal = {}
                S.save()
                return self.reply({"names": []})
            self.reply({"error": "unknown"}, 404)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--voice-enc", default="ecapa", help="ecapa | WeSpeaker model dir under <models>/wespeaker (calibrate per encoder)")
    ap.add_argument("--calib", required=True, help="json with thr + cohort (own_eval.py <out>_thr.json)")
    ap.add_argument("--gallery", default="live/gallery.npz")
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--cm", default=None, help="cm_model.py npz: spoofing detector applied to every /voice request")
    ap.add_argument("--llr-calib", default=None, help="calib_llr.py json: the client also shows the LLR fusion")
    ap.add_argument("--asr", default=None, help="Whisper model for the liveness challenge, e.g. openai/whisper-small")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 to accept connections from other machines")
    a = ap.parse_args()
    S = State(a)
    print(f"ready on {a.host}:{a.port}; gallery: {sorted(S.gal)}; thr {S.thr:.2f}", flush=True)
    HTTPServer((a.host, a.port), make_handler(S)).serve_forever()


if __name__ == "__main__":
    main()
