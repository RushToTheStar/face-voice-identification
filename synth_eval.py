#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import metrics as M


def l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def speaker_vectors(pred_key, pred_emb):
    g = defaultdict(list)
    for k, e in zip(pred_key, pred_emb):
        g[str(k).split("/")[0]].append(e)
    return {s: l2n(np.mean(v, 0)) for s, v in g.items()}


def real_info(face_dir, min_sim=0.3):
    cen, photo = {}, {}
    for f in sorted(Path(face_dir).glob("*.npz")):
        z = np.load(f)
        ok = z["ok"] & (np.nan_to_num(z["id_sim"], nan=-1) >= min_sim)
        if not ok.any():
            continue
        cen[f.stem] = l2n(z["emb"][ok].mean(0))
        good = ok & (np.nan_to_num(z["id_sim"], nan=-1) >= 0.5)
        good = good if good.any() else ok
        i = np.flatnonzero(good)[np.argmin(np.abs(np.nan_to_num(z["yaw"][good], nan=99)))]
        photo[f.stem] = str(z["frame_file"][i])
    return cen, photo


def score_rows(emb_by, spks, cen_mat, rng):
    """emb_by: list of (spk, kind, j, emb or None). -> per-image rows with rank and 1:2 stats."""
    rows = []
    idx = {s: i for i, s in enumerate(spks)}
    for s, kind, j, e in emb_by:
        if e is None:
            rows.append({"spk": s, "kind": kind, "img": j, "face_found": 0})
            continue
        sim = cen_mat @ e
        t = idx[s]
        others = np.delete(sim, t)
        rank = int((sim > sim[t]).sum()) + 1
        rows.append({"spk": s, "kind": kind, "img": j, "face_found": 1, "cos_target": float(sim[t]),
                     "cos_other_mean": float(others.mean()), "cos_other_max": float(others.max()),
                     "rank": rank, "top1": int(rank == 1), "top5": int(rank <= 5),
                     "vf_1to2": float((sim[t] > others).mean())})
    return rows


def summarise(rows, n_spk):
    out = []
    for kind in dict.fromkeys(r["kind"] for r in rows):
        rs = [r for r in rows if r["kind"] == kind and r["face_found"]]
        allr = [r for r in rows if r["kind"] == kind]
        if not rs:
            out.append({"kind": kind, "n_images": len(allr), "face_found": 0.0})
            continue
        ge = [r["cos_target"] for r in rs]
        im = [r["cos_other_mean"] for r in rs]
        out.append({"kind": kind, "n_images": len(allr), "face_found": len(rs) / len(allr),
                    "top1": np.mean([r["top1"] for r in rs]), "top5": np.mean([r["top5"] for r in rs]),
                    "vf_1to2": np.mean([r["vf_1to2"] for r in rs]), "cos_target": M.mean_std(ge),
                    "cos_other_mean": M.mean_std(im), "chance_top1": 1 / n_spk, "chance_top5": min(5, n_spk) / n_spk})
    return out


def run(a):
    import cv2

    import arc2face_synth as A
    import face_embed as FE
    meta = {}
    with open(a.meta, newline="", encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t"):
            if r and r[0].startswith("id"):
                meta[r[0]] = {"name": r[1], "gender": r[2]}
    z = np.load(a.pred)
    voice_vec = speaker_vectors(z["key"], z["emb"])
    cen, photo = real_info(a.face)
    spks = sorted(set(voice_vec) & set(cen))
    cen_mat = np.stack([cen[s] for s in spks])
    out = Path(a.out)
    (out / "img").mkdir(parents=True, exist_ok=True)
    pipe = A.load_pipeline(a.models, "cuda")
    app = FE.load_app("antelopev2", str(Path(a.models) / "insightface"), 640, 4, "cuda")
    todo = []
    for s in spks:
        kinds = (("from_voice", voice_vec[s]),) if a.voice_only else (("from_voice", voice_vec[s]), ("from_real", cen[s]))
        for kind, e in kinds:
            files = [out / "img" / f"{s}__{kind}__{j}.png" for j in range(a.num)]
            if not all(p.exists() for p in files):
                for j, img in enumerate(A.render(pipe, e, a.num, a.steps, a.guidance, a.seed, "cuda")):
                    img.save(files[j])
            todo += [(s, kind, j, p) for j, p in enumerate(files)]
        print(f"{s} ({meta.get(s, {}).get('gender', '?')}): rendered", flush=True)
    emb_by = []
    for s, kind, j, p in todo:
        img = cv2.imread(str(p))
        # Arc2Face renders a tight crop (face fills the frame) -> the detector misses it; pad with a grey border
        b = img.shape[0] // 2
        img = cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=(127, 127, 127))
        faces = FE.analyse(app.get(img))
        emb_by.append((s, kind, j, faces[0]["emb"] if faces else None))
    rows = score_rows(emb_by, spks, cen_mat, np.random.default_rng(0))
    for r in rows:
        r["gender"] = meta.get(r["spk"], {}).get("gender", "")
    summ = summarise(rows, len(spks))
    for suf, rr in (("scores", rows), ("summary", summ)):
        fields = list(dict.fromkeys(k for r in rr for k in r))
        with open(out / f"{suf}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rr)
    for s in summ:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    if not a.voice_only:  # hist/grid compare against the from_real control
        plots(rows, out)
        grid(spks, meta, photo, rows, a, out)


def plots(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for kind in dict.fromkeys(r["kind"] for r in rows):
        rs = [r for r in rows if r["kind"] == kind and r["face_found"]]
        if not rs:
            continue
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist([r["cos_target"] for r in rs], bins=30, alpha=0.7, label="target person")
        ax.hist([r["cos_other_mean"] for r in rs], bins=30, alpha=0.7, label="other people (mean)")
        ax.set_xlabel("ArcFace cosine: synthesized face vs real face centroid")
        ax.set_ylabel("images")
        ax.set_title(kind)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / f"hist_{kind}.png", dpi=150)
        plt.close(fig)


def grid(spks, meta, photo, rows, a, out):
    from PIL import Image, ImageDraw
    sc = {(r["spk"], r["kind"], r["img"]): r for r in rows}
    pick = []
    for g in ("m", "f"):
        cand = [s for s in spks if meta.get(s, {}).get("gender") == g]
        pick += cand[:a.examples]
    S = 256
    cols = 4
    W, H = S * cols, (S + 36) * len(pick)
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    for i, s in enumerate(pick):
        y0 = i * (S + 36)
        cells = [(Path(a.frames) / s / photo[s], f"real: {meta.get(s, {}).get('name', s)} ({meta.get(s, {}).get('gender', '')})")]
        cells.append((out / "img" / f"{s}__from_real__0.png", "Arc2Face(real emb)"))
        for j in range(min(2, a.num)):
            cells.append((out / "img" / f"{s}__from_voice__{j}.png", f"from voice #{j}"))
        for c, (p, label) in enumerate(cells):
            try:
                im = Image.open(p).convert("RGB")
                w, h = im.size
                m = min(w, h)
                im = im.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2)).resize((S, S))
                canvas.paste(im, (c * S, y0))
            except Exception:
                pass
            kind = "from_real" if c == 1 else "from_voice" if c >= 2 else None
            r = sc.get((s, kind, 0 if c == 1 else c - 2)) if kind else None
            txt = label if not r or not r.get("face_found") else f"{label}  cos {r['cos_target']:.2f} rank {r['rank']}"
            d.text((c * S + 4, y0 + S + 4), txt, fill="black")
    canvas.save(out / "grid.png")
    print(f"grid of {len(pick)} speakers -> {out / 'grid.png'}")


def selftest():
    rng = np.random.default_rng(0)
    keys = np.array([f"id{s}/y/{u}" for s in range(3) for u in range(4)])
    emb = l2n(rng.normal(size=(12, 8)))
    v = speaker_vectors(keys, emb)
    assert set(v) == {"id0", "id1", "id2"} and abs(np.linalg.norm(v["id1"]) - 1) < 1e-6
    spks = ["a", "b", "c", "d"]
    cen = l2n(np.eye(4, 8) + 0.01)
    rows = score_rows([("a", "k", 0, cen[0]), ("b", "k", 0, cen[2]), ("c", "k", 0, None)], spks, cen, rng)
    assert rows[0]["rank"] == 1 and rows[0]["vf_1to2"] == 1.0 and rows[1]["rank"] > 1 and rows[2]["face_found"] == 0
    s = summarise(rows, 4)[0]
    assert s["top1"] == 0.5 and abs(s["face_found"] - 2 / 3) < 1e-9
    print("selftest ok: speaker vectors, ranks, 1:2, summary")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--pred")
    ap.add_argument("--face")
    ap.add_argument("--frames")
    ap.add_argument("--meta")
    ap.add_argument("--models")
    ap.add_argument("--out")
    ap.add_argument("--num", type=int, default=2)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--examples", type=int, default=3, help="per gender in grid.png")
    ap.add_argument("--voice-only", action="store_true", help="render only from_voice (from_real control is seed-independent)")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    run(a)


if __name__ == "__main__":
    main()
