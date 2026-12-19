#!/usr/bin/env python3
import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png"}


def pick_files(files, max_per_utt):
    """Evenly spaced subset of at most max_per_utt frames per (yt, utt); files named <yt>__<utt>__NNN.jpg."""
    g = defaultdict(list)
    for f in sorted(files):
        p = Path(f).stem.split("__")
        g[(p[0], p[1]) if len(p) >= 3 else (Path(f).stem, "")].append(f)
    out = []
    for k in sorted(g):
        v = g[k]
        if max_per_utt and len(v) > max_per_utt:
            idx = np.round(np.linspace(0, len(v) - 1, max_per_utt)).astype(int)
            v = [v[i] for i in idx]
        out += v
    return out


def dominant_identity(E, ok, iters=3):
    """Robust centroid: start from the mean, keep the half most similar to it, repeat. -> cosine of every row."""
    sims = np.full(len(E), np.nan, np.float32)
    if ok.sum() == 0:
        return sims
    X = E[ok]
    c = X.mean(0)
    for _ in range(iters):
        c = c / (np.linalg.norm(c) + 1e-12)
        s = X @ c
        keep = s >= np.median(s)
        c = X[keep].mean(0)
    c = c / (np.linalg.norm(c) + 1e-12)
    sims[ok] = X @ c
    return sims


def limit_ort_threads(n):
    """insightface creates onnxruntime sessions without options -> inject a thread limit (other jobs may share the machine)."""
    import onnxruntime as ort
    orig = ort.InferenceSession

    class Limited(orig):
        def __init__(self, path, sess_options=None, *a, **kw):
            so = sess_options or ort.SessionOptions()
            so.intra_op_num_threads = n
            so.inter_op_num_threads = 1
            super().__init__(path, so, *a, **kw)
    ort.InferenceSession = Limited


def load_app(pack, root, det_size, threads, device="cpu"):
    limit_ort_threads(threads)
    from insightface.app import FaceAnalysis
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]
    if device == "cuda":
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # CUDA/cuDNN from the nvidia-* pip wheels
    app = FaceAnalysis(name=pack, root=root, providers=prov,
                       allowed_modules=["detection", "recognition", "landmark_3d_68"])
    app.prepare(ctx_id=0 if device == "cuda" else -1, det_size=(det_size, det_size))
    return app


def analyse(faces):
    """insightface faces -> list of dicts, largest face first ([] if none)."""
    if not faces:
        return []
    size = [np.sqrt(max((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), 0)) for f in faces]
    out = []
    for j in np.argsort(size)[::-1]:
        f = faces[j]
        pose = getattr(f, "pose", None)
        pitch, yaw, roll = (float(v) for v in pose) if pose is not None else (np.nan,) * 3
        e = np.asarray(f.embedding, np.float32)
        out.append({"emb": e / (np.linalg.norm(e) + 1e-12), "det_score": float(f.det_score),
                    "bbox": f.bbox.astype(np.float32), "face_px": size[j], "n_faces": len(faces),
                    "size_ratio": size[j] / max(size), "pitch": pitch, "yaw": yaw, "roll": roll})
    return out


EMPTY = {"emb": np.zeros(512, np.float32), "det_score": 0.0, "bbox": np.zeros(4, np.float32), "face_px": 0.0,
         "n_faces": 0, "size_ratio": 0.0, "pitch": np.nan, "yaw": np.nan, "roll": np.nan}


def choose(cands):
    """Per frame, pick the face of the speaker: the candidate closest to the speaker's dominant identity.
    The identity is estimated from frames with exactly one face (fallback: largest faces of all frames)."""
    single = [c[0]["emb"] for c in cands if len(c) == 1]
    base = single if len(single) >= 3 else [c[0]["emb"] for c in cands if c]
    if not base:
        return [None] * len(cands)
    B = np.stack(base)
    s = dominant_identity(B, np.ones(len(B), bool))
    cen = B[s >= np.nanmedian(s)].mean(0)
    cen /= np.linalg.norm(cen) + 1e-12
    return [max(c, key=lambda d: float(d["emb"] @ cen)) if c else None for c in cands]


def process_speaker(files, detect, read):
    rec = defaultdict(list)
    cands = []
    for f in files:
        img = read(f)
        cands.append(analyse(detect(img)) if img is not None else [])
        p = Path(f).stem.split("__")
        rec["frame_file"].append(Path(f).name)
        rec["yt"].append(p[0])
        rec["utt"].append(p[1] if len(p) > 1 else "")
        rec["img_wh"].append(img.shape[1::-1] if img is not None else (0, 0))
    for c, r in zip(cands, choose(cands)):
        rec["ok"].append(r is not None)
        rec["not_largest"].append(r is not None and r is not c[0])
        for k, v in (r or EMPTY).items():
            rec[k].append(v)
    out = {k: np.array(v) for k, v in rec.items()}
    out["emb"] = out["emb"].astype(np.float32)
    out["id_sim"] = dominant_identity(out["emb"], out["ok"])
    return out


def run(a):
    import cv2
    app = load_app(a.pack, a.root, a.det_size, a.threads, a.device)
    spk_dirs = sorted(d for d in Path(a.frames).iterdir() if d.is_dir())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    t0, n_img = time.time(), 0
    for i, d in enumerate(spk_dirs, 1):
        dst = Path(a.out) / f"{d.name}.npz"
        if dst.exists():
            continue
        files = pick_files([str(f) for f in d.iterdir() if f.suffix.lower() in IMG_EXT], a.max_per_utt)
        if not files:  # e.g. every video of this speaker was unavailable -> no frames; skip, no npz written
            print(f"[{i}/{len(spk_dirs)}] {d.name}: no frames, skipped", flush=True)
            continue
        res = process_speaker(files, app.get, cv2.imread)
        np.savez(str(dst) + ".tmp.npz", **res)
        Path(str(dst) + ".tmp.npz").replace(dst)
        n_img += len(files)
        ok = res["ok"]
        sim = res["id_sim"][ok]
        print(f"[{i}/{len(spk_dirs)}] {d.name}: {len(files)} frames, face {ok.mean():.0%}, "
              f"id_sim median {np.median(sim) if len(sim) else float('nan'):.2f}, "
              f"<0.3: {(sim < 0.3).mean() if len(sim) else 0:.0%}, |yaw| median "
              f"{np.nanmedian(np.abs(res['yaw'])) if ok.any() else float('nan'):.0f}; "
              f"{(time.time() - t0) / max(n_img, 1):.2f} s/img", flush=True)
    print(f"done -> {a.out}")


def selftest():
    files = [f"/x/a__{u:05d}__{k:03d}.jpg" for u in range(3) for k in range(1, 8)] + ["/x/b__00001__001.jpg"]
    p = pick_files(files, 3)
    assert len(p) == 3 * 3 + 1 and "/x/a__00000__001.jpg" in p and "/x/a__00000__007.jpg" in p
    assert len(pick_files(files, 0)) == len(files)
    rng = np.random.default_rng(0)
    me, other = rng.normal(size=512), rng.normal(size=512)
    E = np.stack([me + 0.5 * rng.normal(size=512) for _ in range(30)] +
                 [other + 0.5 * rng.normal(size=512) for _ in range(10)]).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    ok = np.ones(len(E), bool)
    ok[5] = False
    s = dominant_identity(E, ok)
    assert np.isnan(s[5]) and np.nanmin(s[:30]) > 0.5 and np.nanmax(s[30:]) < 0.3, (np.nanmin(s[:30]), s[30:].max())

    class F:  # fake insightface face
        def __init__(self, box, yaw, who=None):
            self.bbox = np.array(box, np.float32)
            self.det_score = 0.9
            self.pose = np.array([1.0, yaw, 2.0])
            self.embedding = (who if who is not None else rng.normal(size=512)) + 0.3 * rng.normal(size=512)
    r = analyse([F([0, 0, 10, 10], 50), F([0, 0, 100, 100], -20)])
    assert r[0]["yaw"] == -20 and r[0]["n_faces"] == 2 and abs(r[1]["size_ratio"] - 0.1) < 1e-6
    assert abs(np.linalg.norm(r[0]["emb"]) - 1) < 1e-5 and analyse([]) == []
    img = np.zeros((48, 64, 3), np.uint8)
    # 5 frames with only the speaker; frame 6 has a LARGER other person next to a small speaker; frame 7 unreadable
    det = {k: [F([0, 0, 30, 30], 10, me)] for k in range(1, 6)}
    det[6] = [F([0, 0, 60, 60], 0, other), F([0, 0, 20, 20], 33, me)]
    files = [f"/x/a__00001__{k:03d}.jpg" for k in range(1, 8)]
    order = iter(range(1, 7))
    res = process_speaker(files, lambda im: det[next(order)], lambda f: None if f.endswith("7.jpg") else img)
    assert list(res["ok"]) == [True] * 6 + [False] and np.isnan(res["yaw"][6])
    assert tuple(res["img_wh"][0]) == (64, 48)
    assert res["yaw"][5] == 33 and res["not_largest"][5] and res["id_sim"][5] > 0.5, (res["yaw"][5], res["id_sim"])
    print("selftest ok: frame subsampling, dominant identity, speaker's face chosen over a larger other face, pose")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--frames")
    ap.add_argument("--out", default="emb_face")
    ap.add_argument("--root", default="~/.insightface", help="insightface model root (models/<pack>/*.onnx)")
    ap.add_argument("--pack", default="antelopev2")
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="cuda needs onnxruntime-gpu")
    ap.add_argument("--max-per-utt", type=int, default=3, help="0 = every frame")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    a.root = str(Path(a.root).expanduser())
    run(a)


if __name__ == "__main__":
    main()
