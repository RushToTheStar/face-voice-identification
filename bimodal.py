#!/usr/bin/env python3
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def l2n(x):
    x = np.asarray(x, np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


# ------------------------------------------------------------------ media
def read_frames(path, fps=2.0, max_frames=60):
    """Frames at `fps` as BGR arrays (ffmpeg applies the rotation tag of phone videos by default)."""
    import cv2
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vf", f"fps={fps}",
                        "-frames:v", str(max_frames), "-q:v", "2", f"{td}/%04d.jpg"], check=True,
                       stdin=subprocess.DEVNULL)
        return [cv2.imread(str(p)) for p in sorted(Path(td).glob("*.jpg"))]


def read_audio(path, sr=16000):
    out = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr),
                          "-f", "f32le", "-"], check=True, capture_output=True, stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(out, np.float32).copy()


def center_crop(x, sec, sr=16000):
    n = int(sec * sr)
    if len(x) <= n:
        return x
    s = (len(x) - n) // 2
    return x[s:s + n]


# ------------------------------------------------------------------ encoders
class Encoders:
    def __init__(self, models_root, device="cuda", threads=4, voice_enc="ecapa"):
        """voice_enc: "ecapa" (speechbrain, the baseline) or a WeSpeaker model dir name under
        <models_root>/wespeaker (e.g. resnet293-LM; voice_embed_ws.py). Cohort/LLR calibration is per encoder."""
        import face_embed as FE
        self.FE = FE
        self.device = device
        self.voice_enc = voice_enc
        self.app = FE.load_app("antelopev2", str(Path(models_root) / "insightface"), 640, threads, device)
        self.rec = self.app.models["recognition"]
        if voice_enc == "ecapa":
            from voice_stage import load_encoder
            self.enc = load_encoder(Path(models_root) / "ecapa", device)
        else:
            from voice_embed_ws import WeSpeaker
            self.enc = WeSpeaker(str(Path(models_root) / "wespeaker" / voice_enc), device)

    def _faces(self, frames):
        """Per frame: insightface Face objects; pick the dominant identity like face_embed.choose()."""
        objs = [self.app.get(f) if f is not None else [] for f in frames]
        cands = []
        for fs in objs:
            fs = sorted(fs, key=lambda f: -(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            cands.append([{"emb": l2n(f.embedding), "obj": f} for f in fs])
        chosen = self.FE.choose([[{"emb": c["emb"]} for c in cs] for cs in cands])
        out = []
        for cs, ch in zip(cands, chosen):
            if ch is None:
                out.append(None)
                continue
            out.append(next(c["obj"] for c in cs if c["emb"] is ch["emb"] or np.allclose(c["emb"], ch["emb"])))
        return out

    def face(self, frames, px=None):
        """-> (mean embedding or None, number of frames with the face, median face width in px)."""
        import face_degrade as FD
        sel = self._faces(frames)
        self.last_boxes = [None if f is None else [float(v) for v in f.bbox] for f in sel]   # for the live overlay
        self.last_kps = [None if f is None else [[float(v) for v in p] for p in f.kps] for f in sel]   # head-turn liveness
        embs, widths = [], []
        for img, f in zip(frames, sel):
            if f is None:
                continue
            w = float(f.bbox[2] - f.bbox[0])
            widths.append(w)
            if px:
                d = FD.degrade(img, w, px)
                self.rec.get(d, f)          # recompute the embedding on the degraded frame, same keypoints
                embs.append(l2n(f.embedding))
            else:
                embs.append(l2n(f.embedding))
        if not embs:
            return None, 0, 0.0
        return l2n(np.mean(embs, 0)), len(embs), float(np.median(widths))

    def voice(self, wav, crop_sec=None):
        import torch
        x = center_crop(wav, crop_sec) if crop_sec else wav
        if len(x) < 1600:   # < 0.1 s of audio
            return None
        if self.voice_enc != "ecapa":
            return l2n(np.asarray(self.enc(np.asarray(x, np.float32)), np.float32))
        with torch.no_grad():
            e = self.enc.encode_batch(torch.from_numpy(x)[None].to(self.device)).squeeze().cpu().numpy()
        return l2n(e)


# ------------------------------------------------------------------ scoring
class Scorer:
    """gallery: {name: {"face": emb or None, "voice": emb or None}}; cohort: {modality: (mu_imp, sd_imp)}."""

    def __init__(self, gallery, cohort, llr=None):
        self.names = sorted(gallery)
        self.G = {m: [gallery[n].get(m) for n in self.names] for m in ("face", "voice")}
        self.cohort = cohort
        self.llr = llr          # {condition key: {"a":, "b":}} from calib_llr.py (None = only the mean-z fusion)

    def modality_z(self, m, emb, cohort_key=None):
        if emb is None:
            return None
        mu, sd = self.cohort[cohort_key or m]
        return np.array([(float(np.dot(emb, g)) - mu) / sd if g is not None else np.nan for g in self.G[m]])

    def score(self, face=None, voice=None, face_key=None, voice_key=None):
        """-> (fused z per gallery identity, {modality: z}) ; NaN where nothing is available."""
        zs = {"face": self.modality_z("face", face, face_key), "voice": self.modality_z("voice", voice, voice_key)}
        avail = [z for z in zs.values() if z is not None]
        if not avail:
            return np.full(len(self.names), np.nan), zs
        return np.nanmean(np.stack(avail), 0), zs

    def score_llr(self, face=None, voice=None, face_key="face_clean", voice_key="voice_full"):
        """LLR fusion (calib_llr.py): sum of a*cos+b over the PRESENT modalities; a missing one adds 0."""
        parts = []
        for m, emb, key in (("face", face, face_key), ("voice", voice, voice_key)):
            if emb is None:
                continue
            c = self.llr[key]
            parts.append(np.array([c["a"] * float(np.dot(emb, g)) + c["b"] if g is not None else np.nan for g in self.G[m]]))
        if not parts:
            return np.full(len(self.names), np.nan)
        return np.nansum(np.stack(parts), 0) if len(parts) > 1 else parts[0]

    def decide(self, fused, thr):
        if np.all(np.isnan(fused)):
            return None, float("nan")
        i = int(np.nanargmax(fused))
        return (self.names[i] if fused[i] >= thr else None), float(fused[i])


def cohort_stats(embs_by_person):
    """Impostor mean/std of cosine over all pairs of DIFFERENT people: {person: [emb, ...]} -> (mu, sd)."""
    keys = sorted(embs_by_person)
    sims = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            for ea in embs_by_person[a]:
                for eb in embs_by_person[b]:
                    if ea is not None and eb is not None:
                        sims.append(float(np.dot(ea, eb)))
    return (float(np.mean(sims)), float(np.std(sims) + 1e-6)) if sims else (0.0, 1.0)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def selftest():
    rng = np.random.default_rng(0)
    people = {n: l2n(rng.normal(size=8)) for n in "ABCD"}
    gal = {n: {"face": l2n(e + 0.1 * rng.normal(size=8)), "voice": l2n(e[::-1] + 0.1 * rng.normal(size=8))}
           for n, e in people.items() if n != "D"}
    cohort = {"face": (0.0, 0.35), "voice": (0.0, 0.35)}
    s = Scorer(gal, cohort)
    f, _ = s.score(face=l2n(people["B"] + 0.1 * rng.normal(size=8)), voice=l2n(people["B"][::-1]))
    assert s.decide(f, 1.5)[0] == "B", f
    f2, _ = s.score(voice=l2n(people["C"][::-1]))                       # face missing -> voice alone
    assert s.decide(f2, 1.5)[0] == "C", f2
    f3, _ = s.score(face=l2n(people["D"]), voice=l2n(people["D"][::-1]))  # not enrolled -> rejected
    assert s.decide(f3, 1.5)[0] is None, f3
    mu, sd = cohort_stats({"x": [l2n([1, 0])], "y": [l2n([0, 1])], "z": [l2n([1, 1])]})
    assert abs(mu - (0 + 0.7071 + 0.7071) / 3) < 1e-3, mu
    assert abs(center_crop(np.arange(10), 4 / 16000 * 1).size - 4) == 0
    print("selftest ok: fusion, missing modality, rejection of non-enrolled, cohort stats")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
