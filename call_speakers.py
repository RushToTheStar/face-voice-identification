#!/usr/bin/env python3
import argparse, json
import numpy as np, cv2
import bimodal as B
from sklearn.cluster import AgglomerativeClustering

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="data/calls")
ap.add_argument("--recs", required=True, help="comma-separated recording names")
ap.add_argument("--emb", default="emb_both.npz"); ap.add_argument("--step", type=float, default=0.25)
ap.add_argument("--gallery", default="results/own_resnet293-LM_emb.npz")
ap.add_argument("--calib", default="results/calib_resnet293-LM_thr.json"); ap.add_argument("--llr-calib", default="results/llr_calib_resnet293-LM.json")
ap.add_argument("--out", default="results/call_labelled.json")
a = ap.parse_args()


def green_rects(fr):
    hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (60, 70, 90), (85, 255, 255))           # Discord's green outline
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if w > 200 and h > 120 and area < 0.2 * w * h:              # a thin rectangle outline, not a filled blob
            out.append((x, y, x + w, y + h))
    return out


Z = np.load(f"{a.dir}/{a.emb}", allow_pickle=True)
faces = [x for x in Z["faces"] if x["det"] >= 0.6 and x["w"] >= 20]
X = np.array([x["emb"] for x in faces])
lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=0.6).fit_predict(X)
G = np.load(a.gallery, allow_pickle=True)["data"].item()
people = sorted({p for p, _ in G}); first = {p: sorted(v for q, v in G if q == p)[0] for p in people}
gal = {p: {"face": G[(p, first[p])].get("face_clean"), "voice": G[(p, first[p])].get("voice_full")} for p in people}
big = [c for c in sorted(set(lab), key=lambda k: -np.sum(lab == k)) if np.sum(lab == c) >= 20]
name = {}
others = iter("FGHIJ")
for c in big:
    cen = B.l2n(X[lab == c].mean(0))
    name[c] = "A" if cen @ B.l2n(gal["A"]["face"]) > 0.5 else next(others)
print("face tracks:", {f"c{c}": name[c] for c in big})

# speaking timeline
speak = []   # (rec, t, set of names outlined)
for ri, rec in enumerate(a.recs.split(",")):
    cap = cv2.VideoCapture(f"{a.dir}/{rec}.mp4"); fps = cap.get(cv2.CAP_PROP_FPS); k = 0; nxt = 0.0
    fr_faces = [(f, l) for f, l in zip(faces, lab) if f["rec"] == ri and l in name]
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = k / fps; k += 1
        if t < nxt:
            continue
        nxt += a.step
        ok, fr = cap.retrieve()
        rects = green_rects(fr)
        near = [(f, l) for f, l in fr_faces if abs((f["t"] - 1000 * ri) - t) <= 0.6]
        who = set()
        for (x0, y0, x1, y1) in rects:
            for f, l in near:
                cx, cy = (f["bbox"][0] + f["bbox"][2]) / 2, (f["bbox"][1] + f["bbox"][3]) / 2
                if x0 <= cx <= x1 and y0 <= cy <= y1:
                    who.add(name[l])
            if not any(x0 <= (f["bbox"][0] + f["bbox"][2]) / 2 <= x1 for f, _ in near):
                who.add("?")                                           # outlined tile without a camera face
        speak.append((ri, t, who))
print("samples", len(speak), "with an outline", sum(bool(w) for _, _, w in speak),
      "per person", {p: sum(p in w for _, _, w in speak) for p in sorted({x for _, _, w in speak for x in w})})

c = json.load(open(a.calib)); thr, cohort = c["thr"], {k: tuple(v) for k, v in c["cohort"].items()}
S = B.Scorer(gal, cohort, json.load(open(a.llr_calib))["conditions"])
res = {}
for v in Z["voices"]:
    ri = int(v["rec"]); t0 = v["t"] - 1000 * ri
    ss = [w for r, t, w in speak if r == ri and t0 <= t < t0 + 2.0]
    if not ss:
        continue
    cnt = {}
    for w in ss:
        if len(w) == 1:
            p = next(iter(w)); cnt[p] = cnt.get(p, 0) + 1
    lab_v = next((p for p, n in cnt.items() if n >= 0.75 * len(ss)), None)
    if lab_v is None:
        if all(not w for w in ss):
            lab_v = "no-camera"
        else:
            continue
    fc = [B.l2n(f["emb"]) for f, l in zip(faces, lab) if l in name and name[l] == lab_v and f["rec"] == ri and t0 <= f["t"] - 1000 * ri < t0 + 2.0]
    face = B.l2n(np.mean(fc, 0)) if fc else None
    for cond, fe, ve in (("voice", None, v["emb"]), ("face+voice", face, v["emb"])):
        if cond == "face+voice" and fe is None:
            continue
        fz, _ = S.score(fe, ve, "face_clean" if fe is not None else None, "voice_2s"); nz, sz = S.decide(fz, thr)
        L = S.score_llr(fe, ve, "face_clean", "voice_2s"); nl, sl = S.decide(L, 2.3)
        cosA = float(B.l2n(v["emb"]) @ B.l2n(gal["A"]["voice"]))
        d = res.setdefault(f"{lab_v}|{cond}", {"n": 0, "z": {}, "llr": {}, "cosA": []})
        d["n"] += 1; d["z"][str(nz)] = d["z"].get(str(nz), 0) + 1; d["llr"][str(nl)] = d["llr"].get(str(nl), 0) + 1
        if cond == "voice": d["cosA"].append(round(cosA, 3))
for k in sorted(res):
    d = res[k]; ca = d.pop("cosA")
    if ca: d["cos_to_A_voice_median"] = float(np.median(ca)); d["cos_to_A_voice_max"] = float(max(ca))
    print(k, json.dumps(d))
json.dump({"note": "Discord call, speaker labels from the green speaking outline; None = rejected; A enrolled from phone video; F, G not enrolled", "thr": thr, "llr_thr": 2.3, "results": res}, open(a.out, "w"), indent=1)
