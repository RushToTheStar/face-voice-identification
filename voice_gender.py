#!/usr/bin/env python3
import glob, json, numpy as np, cv2
from sklearn.linear_model import LogisticRegression
import bimodal as B

E = "data/VoxCeleb/emb"
encs = {"ecapa": f"{E}/voice_test.npz", "resnet293-LM": f"{E}/ws_resnet293-LM/voice_test.npz"}
people = {}
for enc, f in encs.items():
    z = np.load(f, allow_pickle=True); X = z["emb"]; spk = z["spk"]; y = (z["gender"] == "m").astype(int)
    acc = []
    for s in np.unique(spk):
        m = spk == s
        clf = LogisticRegression(C=1.0, max_iter=2000).fit(X[~m], y[~m]); acc.append(float(np.mean(clf.predict(X[m]) == y[m])))
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(X, y)
    print(f"{enc}: leave-one-speaker-out gender accuracy on 40 VoxCeleb test speakers {np.mean(acc):.3f}")
    G = np.load(f"results/own_{enc}_emb.npz", allow_pickle=True)["data"].item()
    for (p, v), d in sorted(G.items()):
        if not p.startswith("id") and d.get("voice_full") is not None:
            people.setdefault(p, {}).setdefault(enc, []).append(round(float(clf.predict_proba(d["voice_full"][None])[0, 1]), 2))
# face reference
import insightface
app = insightface.app.FaceAnalysis(name="antelopev2", root="data/VoxCeleb/models/insightface", providers=["CUDAExecutionProvider", "CPUExecutionProvider"], allowed_modules=["detection", "genderage"])
app.prepare(ctx_id=0, det_size=(640, 640))
roots = {p: sorted(glob.glob(f"data/own/{p}/*")) for p in people}
for p, fs in roots.items():
    g = []
    for f in fs:
        for fr in B.read_frames(f, fps=1.0, max_frames=20):
            if fr is None: continue
            fa = app.get(fr)
            if fa:
                g.append(int(max(fa, key=lambda x: (x.bbox[2]-x.bbox[0])).gender))
    people.setdefault(p, {})["face_genderage_P(male)"] = round(float(np.mean(g)), 2) if g else None
print("P(male) from the voice, per video (and face reference):")
for p in sorted(people): print(" ", p, json.dumps(people[p]))
