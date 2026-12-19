#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import numpy as np

import metrics as M
import vox_data as V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--face", required=True)
    ap.add_argument("--runs", required=True, help="comma-separated: a run dir with img/, or a dir of s<seed> run dirs")
    ap.add_argument("--models", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge", choices=["arcface_lr", "genderage"], default="arcface_lr")
    ap.add_argument("--validate-frames")
    ap.add_argument("--n-validate", type=int, default=1500)
    a = ap.parse_args()
    import cv2
    from sklearn.linear_model import LogisticRegression

    import face_embed as FE
    meta = {}
    with open(a.meta, newline="", encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t"):
            if r and r[0].startswith("id"):
                meta[r[0]] = r[2]
    pad = lambda img: cv2.copyMakeBorder(img, img.shape[0] // 2, img.shape[0] // 2, img.shape[0] // 2, img.shape[0] // 2,
                                         cv2.BORDER_CONSTANT, value=(127, 127, 127))
    if a.judge == "genderage":
        from insightface.app import FaceAnalysis
        ga = FaceAnalysis(name="antelopev2", root=str(Path(a.models) / "insightface"),
                          providers=["CUDAExecutionProvider", "CPUExecutionProvider"], allowed_modules=["detection", "genderage"])
        ga.prepare(ctx_id=0, det_size=(640, 640))

        def judge(img):
            faces = ga.get(img)
            if not faces:
                return None
            f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            return "m" if int(f.gender) == 1 else "f"
    else:
        face = V.load_face(a.face, 0.3)
        clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(face["emb"], np.array([meta[s] for s in face["spk"]]))
        app = FE.load_app("antelopev2", str(Path(a.models) / "insightface"), 640, 4, "cuda")

        def judge(img):
            faces = FE.analyse(app.get(img))
            return clf.predict(faces[0]["emb"][None])[0] if faces else None
    vrow = None
    if a.validate_frames:
        frames = sorted(p for d in Path(a.validate_frames).iterdir() if d.is_dir() for p in d.glob("*.jpg"))
        pick = [frames[i] for i in np.random.default_rng(0).choice(len(frames), min(a.n_validate, len(frames)), replace=False)]
        ok = {"m": [], "f": []}
        for p in pick:
            spk = p.parent.name
            j = judge(cv2.imread(str(p)))
            if j is not None:
                ok[meta[spk]].append(j == meta[spk])
        vrow = {"run": "REAL frames (judge check)", "n_seeds": 1, "n_images": len(ok["m"]) + len(ok["f"]),
                "correct_gender": f"{np.mean(ok['m'] + ok['f']):.3f}", "men": f"{np.mean(ok['m']):.3f}", "women": f"{np.mean(ok['f']):.3f}"}
        print("judge on real frames:", vrow, flush=True)
    rows = []
    for run in a.runs.split(","):
        run = Path(run)
        seeds = sorted(p for p in run.glob("s*") if (p / "img").is_dir()) or [run]
        per = []
        for sd in seeds:
            ok = {"m": [], "f": []}
            for p in sorted((sd / "img").glob("*__from_voice__*.png")):
                spk = p.name.split("__")[0]
                j = judge(pad(cv2.imread(str(p))))
                if j is not None:
                    ok[meta[spk]].append(j == meta[spk])
            per.append({k: float(np.mean(v)) if v else float("nan") for k, v in ok.items()} |
                       {"all": float(np.mean(ok["m"] + ok["f"])), "n": len(ok["m"]) + len(ok["f"])})
            print(f"{sd}: correct gender {per[-1]['all']:.3f} (m {per[-1]['m']:.3f}, f {per[-1]['f']:.3f}, n {per[-1]['n']})", flush=True)
        rows.append({"run": run.name if run.name not in ("open", "closed") else str(run), "n_seeds": len(per),
                     "n_images": sum(x["n"] for x in per), "correct_gender": M.mean_std([x["all"] for x in per]),
                     "men": M.mean_std([x["m"] for x in per]), "women": M.mean_std([x["f"] for x in per])})
    rows = ([vrow] if vrow else []) + rows
    with open(f"{a.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
