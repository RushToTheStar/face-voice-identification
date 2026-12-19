#!/usr/bin/env python3
import argparse, csv, json
from pathlib import Path
import numpy as np

V = "data/VoxCeleb"


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x1 - x0) * max(0, y1 - y0)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--sets", default="dev,extra,extra2,extra3,test"); a = ap.parse_args()
    import cv2
    from insightface.app import FaceAnalysis
    ga = FaceAnalysis(name="antelopev2", root=f"{V}/models/insightface", providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                      allowed_modules=["detection", "genderage"])
    ga.prepare(ctx_id=0, det_size=(640, 640))
    out = json.load(open(a.out)) if Path(a.out).exists() else {}
    votes = {}
    for st in a.sets.split(","):
        for f in sorted(Path(f"{V}/emb/face_{st}").glob("*.npz")):
            z = np.load(f); keep = np.flatnonzero(z["ok"] & (np.nan_to_num(z["id_sim"], nan=-1) >= 0.3))
            votes.setdefault(f.stem, [])
            if f.stem in out or not len(keep):
                continue
            for i in np.random.default_rng(0).permutation(keep)[:a.k]:
                img = cv2.imread(f"{V}/vox1_frames/{st}/{f.stem}/{z['frame_file'][i]}")
                if img is None:
                    continue
                faces = ga.get(img)
                if faces:
                    votes[f.stem].append(int(max(faces, key=lambda d: iou(d.bbox, z["bbox"][i])).gender) == 1)
        print(st, len(votes), flush=True)
    for s, v in votes.items():
        if s not in out and v:
            out[s] = [float(np.mean(v)), len(v)]
    json.dump(out, open(a.out, "w"))
    meta = {r[0]: r[2] for r in csv.reader(open(f"{V}/vox1_meta.csv", encoding="utf-8"), delimiter="\t") if r and r[0].startswith("id")}
    test = {p.stem for p in Path(f"{V}/emb/face_test").glob("*.npz")}
    for nm, ids in (("all", set(out)), ("test", set(out) & test), ("train", set(out) - test)):
        ok = [(out[s][0] > 0.5) == (meta[s] == "m") for s in ids]
        print(f"genderage per identity, {nm}: accuracy {np.mean(ok):.4f} (n {len(ok)})")
    print("FG_DONE")


if __name__ == "__main__":
    main()
