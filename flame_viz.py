#!/usr/bin/env python3
import argparse, csv, json, subprocess, sys
from pathlib import Path
import numpy as np

V = "data/VoxCeleb"; OUT = f"{V}/flame"; FL = "data/flame"; D = Path("figures/flame_viz")


def pick(n_per_gender=2):
    meta = {r[0]: r[2] for r in csv.reader(open(f"{V}/vox1_meta.csv", encoding="utf-8"), delimiter="\t") if r and r[0].startswith("id")}
    test = sorted(p.stem for p in Path(f"{V}/emb/face_test").glob("*.npz"))
    out = []
    for gch in ("m", "f"):
        k = 0
        for s in test:
            f = Path(OUT) / "lmk" / f"{s}.npz"
            if meta.get(s) == gch and f.exists() and len(set(np.load(f)["yt"])) >= 2 and k < n_per_gender:
                out.append((s, gch)); k += 1
    return out


def cmd_frames(a):
    import cv2
    import face_stage as FS
    emb = np.load(f"{FL}/flame_data/embedding/mediapipe_landmark_embedding.npz", allow_pickle=True)
    key = [k for k in emb.files if "landmark" in k.lower() and "ind" in k.lower()][0]; used = set(int(i) for i in emb[key].reshape(-1))
    lmk = FS.make_landmarker(f"{FL}/face_landmarker.task"); D.mkdir(parents=True, exist_ok=True)
    for s, _ in pick():
        z = np.load(f"{V}/emb/face_test/{s}.npz")
        ok = np.flatnonzero(z["ok"] & (np.nan_to_num(z["id_sim"], nan=-1) >= 0.5) & (z["face_px"] >= 90))
        for i in ok[np.argsort(np.abs(z["yaw"][ok]))][:10]:
            img = cv2.imread(f"{V}/vox1_frames/test/{s}/{z['frame_file'][i]}")
            faces = FS.detect_all(lmk, img) if img is not None else []
            if not faces:
                continue
            bb = z["bbox"][i]; lm = min(faces, key=lambda f: abs(f[:, 0].mean() - (bb[0] + bb[2]) / 2) + abs(f[:, 1].mean() - (bb[1] + bb[3]) / 2))
            c = (lm[:, :2].min(0) + lm[:, :2].max(0)) / 2; h = FS.face_size(lm) * 0.85
            x0, y0, x1, y1 = [int(v) for v in (c[0] - h, c[1] - h * 1.05, c[0] + h, c[1] + h * 0.95)]
            pad = int(h) + 4; p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(40, 40, 40))
            crop = p[y0 + pad:y1 + pad, x0 + pad:x1 + pad].copy(); k = 480 / crop.shape[0]; crop = cv2.resize(crop, (int(crop.shape[1] * k), 480))
            cv2.imwrite(str(D / f"{s}_raw.png"), crop)
            for j, pt in enumerate(lm):
                q = (int((pt[0] - x0) * k), int((pt[1] - y0) * k))
                cv2.circle(crop, q, 3 if j in used else 1, (0, 230, 255) if j in used else (190, 190, 190), -1)
            cv2.imwrite(str(D / f"{s}_frame.png"), crop); print(s, "frame ok", flush=True)
            break
    print("FRAMES_DONE")


def render(ax, verts, faces, yaw, colors=None, base=(0.78, 0.74, 0.70)):
    """Orthographic, flat-shaded render of a triangle mesh turned by yaw (degrees) around the vertical axis."""
    from matplotlib.collections import PolyCollection
    t = np.radians(yaw); R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    v = verts @ R.T; tri = v[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    vis = n[:, 2] > 0; order = np.argsort(tri[vis][:, :, 2].mean(1))
    light = np.clip(n[vis] @ np.array([0.25, 0.35, 0.9]), 0, 1)[order] * 0.75 + 0.25
    fc = (np.asarray(base)[None] if colors is None else colors[faces].mean(1)[vis][order]) * light[:, None]
    ax.add_collection(PolyCollection(tri[vis][order][:, :, :2], facecolors=np.clip(fc, 0, 1), edgecolors="none", antialiaseds=False))
    ax.set_xlim(-0.115, 0.115); ax.set_ylim(-0.17, 0.115); ax.set_aspect("equal"); ax.axis("off")


def cmd_video(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from sklearn.linear_model import RidgeCV
    import flame_ams as FA, vox_data as VD
    flame = FA.Flame(FA.load_flame_pkl(f"{FL}/flame_data/FLAME2020/generic_model.pkl"), FA.load_embedding(f"{FL}/flame_data/embedding/mediapipe_landmark_embedding.npz"))
    meta = {r[0]: r[2] for r in csv.reader(open(f"{V}/vox1_meta.csv", encoding="utf-8"), delimiter="\t") if r and r[0].startswith("id")}
    test = {p.stem for p in Path(f"{V}/emb/face_test").glob("*.npz")}
    W = f"{V}/emb/ws_resnet293-LM"; vo = VD.load_voice(",".join(f"{W}/voice_{s}.npz" for s in ("dev", "extra", "extra2", "extra3", "rest", "test")))
    idx = {}
    for i, s in enumerate(vo["spk"]):
        idx.setdefault(s, []).append(i)
    S, X, B = [], [], []
    for f in sorted((Path(OUT) / "fit").glob("*.npz")):
        z = np.load(f)
        if f.stem in idx and f.stem in meta and float(z["rms"]) <= 0.035:
            S.append(f.stem); X.append(VD._l2n(vo["emb"][idx[f.stem]].mean(0))); B.append(z["beta"])
    S, X, B = np.array(S), np.stack(X), np.stack(B); g = np.array([meta[s] == "m" for s in S]); tr = np.array([s not in test for s in S])
    mx, sx = X[tr].mean(0), X[tr].std(0) + 1e-9
    m = RidgeCV(alphas=(10, 100, 1000, 10000)).fit((X[tr] - mx) / sx, B[tr][:, :30])
    faces = flame.faces; ids = [(s, gch) for s, gch in pick() if s in set(S)]
    rows = []
    for s, gch in ids:
        i = int(np.flatnonzero(S == s)[0]); bp = np.zeros(flame.ns, np.float32); bp[:30] = m.predict(((X[i] - mx) / sx)[None])[0]
        bg = B[tr & (g == (gch == "m"))].mean(0); bm = B[tr].mean(0)
        vt, vp = flame.mesh(B[i]), flame.mesh(bp); d = 1000 * np.linalg.norm(vp - vt, axis=1)
        rows.append({"spk": s, "g": gch, "vt": vt, "vp": vp, "d": d, "e_voice": float(d.mean()),
                     "e_gender": float(1000 * np.linalg.norm(flame.mesh(bg) - vt, axis=1).mean()), "e_mean": float(1000 * np.linalg.norm(flame.mesh(bm) - vt, axis=1).mean())})
        print(s, gch, {k: round(v, 2) for k, v in rows[-1].items() if k.startswith("e_")}, flush=True)
    vmax = 4.0; cmap = matplotlib.colormaps["inferno"]
    def frame(yaw, path, dpi=110):
        fig, axs = plt.subplots(len(rows), 4, figsize=(11.5, 3.0 * len(rows)), facecolor="white")
        for r, row in enumerate(rows):
            ax = axs[r, 0]; ax.imshow(plt.imread(D / f"{row['spk']}_frame.png")[:, :, :3]); ax.axis("off")
            render(axs[r, 1], row["vt"], faces, yaw); render(axs[r, 2], row["vp"], faces, yaw, base=(0.62, 0.72, 0.86))
            render(axs[r, 3], row["vt"], faces, yaw, colors=cmap(np.clip(row["d"] / vmax, 0, 1))[:, :3])
            axs[r, 2].text(0.5, -0.02, f"похибка {row['e_voice']:.2f} мм", transform=axs[r, 2].transAxes, ha="center", va="top", fontsize=9)
            axs[r, 3].text(0.5, -0.02, f"середнє за статтю {row['e_gender']:.2f} мм; середнє обличчя {row['e_mean']:.2f} мм", transform=axs[r, 3].transAxes, ha="center", va="top", fontsize=8)
            axs[r, 0].set_ylabel("чоловік" if row["g"] == "m" else "жінка")
            if r == 0:
                for c, t in enumerate(["кадр і ключові точки\n(жовті — використані для підгонки)", "форма FLAME,\nоцінена за відео", "форма FLAME,\nпередбачена з голосу", f"відстань між ними\n(чорне 0 мм — жовте ≥ {vmax:.0f} мм)"]):
                    axs[0, c].set_title(t, fontsize=10)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.04, wspace=0.02, hspace=0.12)
        fig.savefig(path, dpi=dpi); plt.close(fig)
    Path("figures/thesis").mkdir(parents=True, exist_ok=True)
    frame(-25, "figures/thesis/13_voice_to_flame.png", dpi=200)
    tmp = D / "seq"; tmp.mkdir(parents=True, exist_ok=True)
    yaws = np.concatenate([np.zeros(12), np.linspace(0, 55, 18), np.linspace(55, -55, 36), np.linspace(-55, 0, 18)])
    for k, y in enumerate(yaws):
        frame(float(y), tmp / f"{k:03d}.png")
        if k % 20 == 0:
            print("frame", k, flush=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", "12", "-i", str(tmp / "%03d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(D / "voice_to_flame.mp4")], check=True)
    json.dump([{k: v for k, v in r.items() if k in ("spk", "g", "e_voice", "e_gender", "e_mean")} for r in rows], open(D / "viz_errors.json", "w"), indent=1)
    print("VIDEO_DONE", D / "voice_to_flame.mp4")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["frames", "video"]); a = ap.parse_args()
    {"frames": cmd_frames, "video": cmd_video}[a.cmd](a)
