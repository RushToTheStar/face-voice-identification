#!/usr/bin/env python3
import argparse, json
import numpy as np
import bimodal as B
from sklearn.cluster import AgglomerativeClustering

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="data/calls"); ap.add_argument("--rec", required=True)
ap.add_argument("--skip", type=float, default=17); ap.add_argument("--gallery", default="results/own_resnet293-LM_emb.npz")
ap.add_argument("--calib", default="results/calib_resnet293-LM_thr.json"); ap.add_argument("--llr-calib", default="results/llr_calib_resnet293-LM.json")
ap.add_argument("--out", default="results/call_single.json")
ap.add_argument("--test-rec", default=None, help="enrol on the whole --rec (after --skip), test on the whole --test-rec")
a = ap.parse_args()
N = np.load(f"{a.dir}/emb_{a.rec}.npz", allow_pickle=True); W = np.load(f"{a.dir}/emb_{a.rec}_w1.npz", allow_pickle=True)
faces = [x for x in N["faces"] if x["det"] >= 0.6 and x["t"] >= a.skip]
v2 = [x for x in N["voices"] if x["t"] >= a.skip]; v1 = [x for x in W["voices"] if x["t"] >= a.skip]
T = max(x["t"] for x in faces); mid = a.skip + (T - a.skip) / 2
G = np.load(a.gallery, allow_pickle=True)["data"].item()
people = sorted({p for p, _ in G}); first = {p: sorted(v for q, v in G if q == p)[0] for p in people}
gal = {p: {"face": G[(p, first[p])].get("face_clean"), "voice": G[(p, first[p])].get("voice_full")} for p in people}
c = json.load(open(a.calib)); thr, cohort = c["thr"], {k: tuple(v) for k, v in c["cohort"].items()}
llr = json.load(open(a.llr_calib))["conditions"]


def face_at(t0, t1):
    e = [x["emb"] for x in faces if t0 <= x["t"] < t1]
    return B.l2n(np.mean(e, 0)) if e else None


def probes(t0, t1):
    """list of (condition, face emb, voice emb, voice key) for windows in [t0, t1)"""
    out = []
    for x in v1:
        if t0 <= x["t"] < t1:
            out.append(("voice 1 s", None, x["emb"], "voice_1s"))
            acc = [y["emb"] for y in v1 if x["t"] - 3.5 <= y["t"] <= x["t"]][-4:]
            out.append(("voice 4 x 1 s", None, B.l2n(np.mean(acc, 0)), "voice_2s" if len(acc) > 1 else "voice_1s"))
            f = face_at(x["t"] - 1, x["t"] + 1)
            if f is not None:
                out.append(("face + voice 4 x 1 s", f, B.l2n(np.mean(acc, 0)), "voice_2s" if len(acc) > 1 else "voice_1s"))
    for x in v2:
        if t0 <= x["t"] < t1:
            out.append(("voice 2 s", None, x["emb"], "voice_2s"))
            f = face_at(x["t"], x["t"] + 2)
            if f is not None:
                out.append(("face + voice 2 s", f, x["emb"], "voice_2s"))
    for s in np.arange(t0, t1 - 2, 2.0):
        f = face_at(s, s + 2)
        if f is not None:
            out.append(("face (2 s)", f, None, None))
    return out


def run(gallery, ps, target):
    S = B.Scorer(gallery, cohort, llr); R = {}
    for cond, f, v, vk in ps:
        fz, _ = S.score(f, v, "face_clean" if f is not None else None, vk); nz, _ = S.decide(fz, thr)
        L = S.score_llr(f, v, "face_clean", vk or "voice_full"); nl, _ = S.decide(L, 2.3)
        d = R.setdefault(cond, {"n": 0, "z": {}, "llr": {}})
        d["n"] += 1
        for k, nm in (("z", nz), ("llr", nl)):
            lab = "rejected" if nm is None else ("accepted as " + nm if nm == target else "WRONG " + nm)
            d[k][lab] = d[k].get(lab, 0) + 1
    return R


if a.test_rec:
    f_en = face_at(a.skip, T + 1); v_en = B.l2n(np.mean([x["emb"] for x in v2], 0))
    N = np.load(f"{a.dir}/emb_{a.test_rec}.npz", allow_pickle=True); W = np.load(f"{a.dir}/emb_{a.test_rec}_w1.npz", allow_pickle=True)
    faces = [x for x in N["faces"] if x["det"] >= 0.6]; v2t = list(N["voices"]); v1 = list(W["voices"])
    v2_en = v2; v2 = v2t; T2 = max(x["t"] for x in faces)
    res = {"person not enrolled (impostor), test recording": run(gal, probes(0, T2 + 1), "person"),
           "person enrolled from the whole 1st recording, tested on the 2nd": run({**gal, "person": {"face": f_en, "voice": v_en}}, probes(0, T2 + 1), "person")}
    info = {"cos face rec1 vs rec2": round(float(f_en @ face_at(0, T2 + 1)), 3),
            "cos voice rec1 vs rec2 (means of 2 s windows)": round(float(v_en @ B.l2n(np.mean([x["emb"] for x in v2], 0))), 3),
            "test voice windows 1 s / 2 s": [len(v1), len(v2)]}
    print(json.dumps(info))
    for k, R in res.items():
        print("\n==", k)
        for cond in ("face (2 s)", "voice 1 s", "voice 2 s", "voice 4 x 1 s", "face + voice 2 s", "face + voice 4 x 1 s"):
            if cond in R:
                d = R[cond]; print(f"  {cond:22s} n={d['n']:4d}  z: {d['z']}  | LLR: {d['llr']}")
    json.dump({"info": info, "results": res, "thr": thr, "llr_thr": 2.3}, open(a.out, "w"), indent=1)
    raise SystemExit
res = {}
res["person not enrolled (impostor), whole call"] = run(gal, probes(a.skip, T + 1), target="person")
# in-call enrolment: first half
f_en = face_at(a.skip, mid); v_en = B.l2n(np.mean([x["emb"] for x in v2 if x["t"] < mid], 0))
res["person enrolled from the 1st half of this call, tested on the 2nd half"] = run({**gal, "person": {"face": f_en, "voice": v_en}}, probes(mid, T + 1), "person")
# cross-session face: enrol the person's face from another call (cluster of emb_both matched to this face)
E = np.load(f"{a.dir}/emb_both.npz", allow_pickle=True); ef = [x for x in E["faces"] if x["det"] >= 0.6 and x["w"] >= 20]
X = np.array([x["emb"] for x in ef]); lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=0.6).fit_predict(X)
here = face_at(a.skip, T + 1)
best = max((c_ for c_ in set(lab) if np.sum(lab == c_) >= 20), key=lambda c_: float(B.l2n(X[lab == c_].mean(0)) @ here))
f_old = B.l2n(X[lab == best].mean(0))
res["person's face enrolled from another call, voice enrolled from the 1st half here; tested on the 2nd half"] = run({**gal, "person": {"face": f_old, "voice": v_en}}, probes(mid, T + 1), "person")
info = {"cos face earlier-call vs this call": round(float(f_old @ here), 3),
        "cos voice 1st half vs 2nd half (means of 2 s windows)": round(float(v_en @ B.l2n(np.mean([x["emb"] for x in v2 if x["t"] >= mid], 0))), 3),
        "voice windows 1 s / 2 s": [len(v1), len(v2)], "split at s": round(float(mid), 1)}
print(json.dumps(info))
for k, R in res.items():
    print("\n==", k)
    for cond in ("face (2 s)", "voice 1 s", "voice 2 s", "voice 4 x 1 s", "face + voice 2 s", "face + voice 4 x 1 s"):
        if cond in R:
            d = R[cond]; print(f"  {cond:22s} n={d['n']:4d}  z: {d['z']}  | LLR: {d['llr']}")
json.dump({"info": info, "results": res, "thr": thr, "llr_thr": 2.3}, open(a.out, "w"), indent=1)
