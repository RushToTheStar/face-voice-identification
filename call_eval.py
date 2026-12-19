#!/usr/bin/env python3
import argparse, subprocess, json
import numpy as np
import bimodal as B


def audio48(path):
    return B.read_audio(path, 16000)


def frames_at(path, fps):
    import cv2
    cap = cv2.VideoCapture(path); out = []; t_next = 0.0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t + 1e-6 >= t_next:
            ok, fr = cap.retrieve()
            if ok:
                out.append((t, fr)); t_next += 1 / fps
    return out


def embed(a):
    E = B.Encoders(a.models, "cuda", voice_enc=a.voice_enc)
    faces = []
    for i, (t, fr) in enumerate(frames_at(a.video, a.fps)):
        for f in E.app.get(fr):
            w = float(f.bbox[2] - f.bbox[0])
            faces.append({"t": t, "bbox": [float(v) for v in f.bbox], "w": w, "det": float(f.det_score), "emb": B.l2n(f.embedding)})
        if i % 100 == 0:
            print("frame", i, "t", round(t), "faces so far", len(faces), flush=True)
    wav = audio48(a.video); sr = 16000
    W, H = int(a.win * sr), int(a.hop * sr)
    rms_all = np.array([np.sqrt(np.mean(wav[s:s + W] ** 2)) for s in range(0, len(wav) - W, H)])
    thr = max(0.005, float(np.percentile(rms_all, 30)))
    voices = []
    for k, s in enumerate(range(0, len(wav) - W, H)):
        if rms_all[k] < thr:
            continue
        e = E.voice(wav[s:s + W])
        if e is not None:
            voices.append({"t": s / sr, "rms": float(rms_all[k]), "emb": e})
    print(f"faces {len(faces)}, voice windows {len(voices)} of {len(rms_all)} (rms thr {thr:.4f})", flush=True)
    np.savez(a.out, faces=np.array(faces, dtype=object), voices=np.array(voices, dtype=object), meta=json.dumps(vars(a)))


def cluster(a):
    from sklearn.cluster import AgglomerativeClustering
    Z = np.load(a.out + ".npz" if not a.out.endswith(".npz") else a.out, allow_pickle=True)
    G = np.load(a.gallery, allow_pickle=True)["data"].item()
    ref = {}
    for (p, v), d in G.items():
        if p in a.people.split(","):
            ref.setdefault(p, {"face": [], "voice": []})
            if d.get("face_clean") is not None: ref[p]["face"].append(B.l2n(d["face_clean"]))
            if d.get("voice_full") is not None: ref[p]["voice"].append(B.l2n(d["voice_full"]))
    for kind, items, dthr in (("face", list(Z["faces"]), a.face_dist), ("voice", list(Z["voices"]), a.voice_dist)):
        if kind == "face":
            items = [x for x in items if x["det"] >= 0.6 and x["w"] >= a.min_face]
        if len(items) < 2:
            print(f"\n== {kind}: {len(items)} items, skipped"); continue
        X = np.array([x["emb"] for x in items])
        lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=dthr).fit_predict(X)
        print(f"\n== {kind}: {len(items)} items -> {lab.max() + 1} clusters (cosine distance < {dthr})")
        for c in sorted(set(lab), key=lambda c: -np.sum(lab == c)):
            idx = np.where(lab == c)[0]
            if len(idx) < a.min_size:
                continue
            cen = B.l2n(X[idx].mean(0))
            within = float(np.mean(X[idx] @ cen))
            ts = sorted(items[i]["t"] for i in idx)
            sims = {p: max(float(cen @ r) for r in ref[p][kind]) for p in ref if ref[p][kind]}
            extra = f" width med {np.median([items[i]['w'] for i in idx]):.0f}px" if kind == "face" else ""
            print(f"  c{c:<3d} n={len(idx):4d} within {within:.2f} t {ts[0]:.0f}-{ts[-1]:.0f}s{extra} | cos to "
                  + " ".join(f"{p}:{s:+.2f}" for p, s in sorted(sims.items())))
        np.save(a.out.replace(".npz", "") + f"_{kind}_labels.npy", lab)

def score(a):
    """Identification with the deployed setup: gallery = first phone video of each enrolled person (own recordings and
    the VoxCeleb rehearsal people), ResNet-293 calibration (cohort z, mean-z thr, LLR). Face probes = mean of the
    frames of one face track (cluster) inside a --span s window; voice probes = single windows. Ground truth: the face
    cluster matched to an enrolled participant of the call (cos > 0.5 to their phone video) is that person, the other
    face clusters are people NOT enrolled. Voice windows have no ground truth (who speaks is unknown): accepting an
    enrolled person who is not in the call is certainly false."""
    from sklearn.cluster import AgglomerativeClustering
    Z = np.load(a.out, allow_pickle=True)
    G = np.load(a.gallery, allow_pickle=True)["data"].item()
    c = json.load(open(a.calib)); thr, cohort = c["thr"], {k: tuple(v) for k, v in c["cohort"].items()}
    llr = json.load(open(a.llr_calib))["conditions"]
    people = sorted({p for p, _ in G}); first = {p: sorted(v for q, v in G if q == p)[0] for p in people}
    gal = {p: {"face": G[(p, first[p])].get("face_clean"), "voice": G[(p, first[p])].get("voice_full")} for p in people}
    S = B.Scorer(gal, cohort, llr)
    faces = [x for x in Z["faces"] if x["det"] >= 0.6 and x["w"] >= a.min_face]
    X = np.array([x["emb"] for x in faces])
    lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=a.face_dist).fit_predict(X)
    Aref = B.l2n(gal["A"]["face"])
    print(f"face probes: mean of one track's frames per {a.span:.0f} s; mean-z thr {thr:.2f}, LLR thr {a.llr_thr}")
    for cl in sorted(set(lab), key=lambda k: -np.sum(lab == k)):
        idx = np.where(lab == cl)[0]
        if len(idx) < 20:
            continue
        isA = float(B.l2n(X[idx].mean(0)) @ Aref) > 0.5
        res = {"z": [], "llr": []}
        bins = {}
        for i in idx:
            bins.setdefault((faces[i]["rec"], int(faces[i]["t"] // a.span)), []).append(X[i])
        for k, es in bins.items():
            e = B.l2n(np.mean(es, 0))
            fz, _ = S.score(e, None, "face_clean", None); nm, sz = S.decide(fz, thr)
            L = S.score_llr(e, None, "face_clean", "voice_full"); nl, sl = S.decide(L, a.llr_thr)
            res["z"].append(nm); res["llr"].append(nl)
        def summ(v):
            n = len(v); acc = sum(x == "A" for x in v); fa = sum(x not in (None, "A") for x in v) if isA else sum(x is not None for x in v)
            who = {} 
            for x in v:
                if x and (not isA or x != "A"): who[x] = who.get(x, 0) + 1
            return (f"accepted as A {acc}/{n}, wrong person {fa}/{n} {who}" if isA else f"false accepts {fa}/{n} {who}")
        print(f"  track c{cl} ({'A' if isA else 'not enrolled'}, {len(idx)} frames, width {np.median([faces[i]['w'] for i in idx]):.0f}px): "
              f"z: {summ(res['z'])} | LLR: {summ(res['llr'])}")
    V = list(Z["voices"])
    for key in ("voice_2s",):
        out = {"z": {}, "llr": {}}; tops = []
        for x in V:
            e = x["emb"]
            vz, _ = S.score(None, e, None, key); nm, sz = S.decide(vz, thr)
            L = S.score_llr(None, e, "face_clean", key); nl, sl = S.decide(L, a.llr_thr)
            out["z"][nm] = out["z"].get(nm, 0) + 1; out["llr"][nl] = out["llr"].get(nl, 0) + 1
            tops.append(float(e @ B.l2n(gal["A"]["voice"])))
        print(f"voice windows ({len(V)} x {key}): decisions mean z {out['z']} | LLR {out['llr']}  (None = rejected)")
        print(f"  cos to A's phone voice: median {np.median(tops):.2f}, 90th pct {np.percentile(tops, 90):.2f}, max {max(tops):.2f}"
              f" (A phone vs phone 0.73)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["embed", "cluster", "score"])
    ap.add_argument("--video"); ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="data/VoxCeleb/models"); ap.add_argument("--voice-enc", default="resnet293-LM")
    ap.add_argument("--fps", type=float, default=1.0); ap.add_argument("--win", type=float, default=2.0); ap.add_argument("--hop", type=float, default=1.0)
    ap.add_argument("--gallery", default="results/own_resnet293-LM_emb.npz"); ap.add_argument("--people", required=True, help="comma-separated names of the enrolled participants")
    ap.add_argument("--face-dist", type=float, default=0.6); ap.add_argument("--voice-dist", type=float, default=0.6)
    ap.add_argument("--min-face", type=float, default=20); ap.add_argument("--min-size", type=int, default=5)
    ap.add_argument("--calib", default="results/calib_resnet293-LM_thr.json"); ap.add_argument("--llr-calib", default="results/llr_calib_resnet293-LM.json")
    ap.add_argument("--llr-thr", type=float, default=2.3); ap.add_argument("--span", type=float, default=2.0)
    a = ap.parse_args()
    {"embed": embed, "cluster": cluster, "score": score}[a.stage](a)
