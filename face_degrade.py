#!/usr/bin/env python3
import argparse
import time
from pathlib import Path

import numpy as np


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def degrade(img, face_w, px):
    import cv2
    f = px / max(face_w, 1e-6)
    if f >= 1:
        return img
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def run(a):
    import cv2
    from insightface.app.common import Face

    import face_embed as FE
    app = FE.load_app("antelopev2", a.root, 640, 4, a.device)
    rec = app.models["recognition"]
    outs = {px: Path(f"{a.emb.rstrip('/')}_lr{px}") for px in a.px}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.emb).glob("*.npz"))
    t0, n = time.time(), 0
    for i, f in enumerate(files, 1):
        if all((outs[px] / f.name).exists() for px in a.px):
            continue
        z = dict(np.load(f))
        emb = {px: np.zeros_like(z["emb"]) for px in a.px}
        ok = {px: np.zeros(len(z["ok"]), bool) for px in a.px}
        for j in np.flatnonzero(z["ok"]):
            img = cv2.imread(str(Path(a.frames) / f.stem / str(z["frame_file"][j])))
            if img is None:
                continue
            boxes, kpss = app.det_model.detect(img, max_num=0, metric="default")
            if boxes is None or len(boxes) == 0:
                continue
            k = int(np.argmax([iou(b[:4], z["bbox"][j]) for b in boxes]))
            if iou(boxes[k][:4], z["bbox"][j]) < 0.5:
                continue
            fw = float(z["bbox"][j][2] - z["bbox"][j][0])
            for px in a.px:
                face = Face(bbox=boxes[k][:4], kps=kpss[k], det_score=float(boxes[k][4]))
                rec.get(degrade(img, fw, px), face)
                e = np.asarray(face.embedding, np.float32)
                emb[px][j] = e / (np.linalg.norm(e) + 1e-12)
                ok[px][j] = True
            n += 1
        for px in a.px:
            zz = dict(z)
            zz["emb"], zz["ok"] = emb[px], ok[px]
            tmp = str(outs[px] / f.name) + ".tmp.npz"
            np.savez(tmp, **zz)
            Path(tmp).replace(outs[px] / f.name)
        sims = {px: float(np.median((emb[px][ok[px]] * z["emb"][ok[px]]).sum(1))) if ok[px].any() else float("nan")
                for px in a.px}
        print(f"[{i}/{len(files)}] {f.stem}: re-located {ok[a.px[0]].sum()}/{int(z['ok'].sum())}; median cos(clean, LR) "
              + " ".join(f"{px}px {s:.2f}" for px, s in sims.items()) + f"; {(time.time() - t0) / max(n, 1):.3f} s/img",
              flush=True)
    print("done -> " + ", ".join(str(o) for o in outs.values()))


def selftest():
    assert abs(iou([0, 0, 10, 10], [0, 0, 10, 10]) - 1) < 1e-9 and iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0
    img = (np.random.default_rng(0).random((200, 300, 3)) * 255).astype(np.uint8)
    d = degrade(img, 100, 20)
    assert d.shape == img.shape and np.abs(d.astype(float) - img).mean() > 10  # detail lost
    assert degrade(img, 10, 20) is img  # face already smaller than target: unchanged
    print("selftest ok: IoU, degradation keeps the frame size and removes detail")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--emb")
    ap.add_argument("--frames")
    ap.add_argument("--root")
    ap.add_argument("--px", type=int, nargs="+", default=[24, 16])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    run(a)


if __name__ == "__main__":
    main()
