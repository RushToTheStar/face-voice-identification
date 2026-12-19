#!/usr/bin/env python3
import csv, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
import vox_data as V
import voice2face as VF

E = "data/VoxCeleb/emb"; OUT = Path("results/galign"); OUT.mkdir(parents=True, exist_ok=True)
meta = {r[0]: r[2] for r in csv.reader(open("data/VoxCeleb/vox1_meta.csv", encoding="utf-8"), delimiter="\t") if r and r[0].startswith("id")}
l2n = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)

vtr = V.load_voice(",".join(f"{E}/voice_{s}.npz" for s in ("dev", "extra", "extra2", "extra3")))
ftr = V.load_face(",".join(f"{E}/face_{s}" for s in ("dev", "extra", "extra2", "extra3")))
spk_tr = sorted(set(vtr["spk"]) & set(ftr["spk"]) & {s for s in meta if meta[s] in "mf"})
cen = VF.centroids(ftr, spk_tr); gm = np.array([meta[s] == "m" for s in spk_tr])
d = l2n(cen[gm].mean(0) - cen[~gm].mean(0)); pr = cen @ d
t_m, t_f = float(pr[gm].mean()), float(pr[~gm].mean())
mv = np.isin(vtr["spk"], spk_tr)
clf_v = LogisticRegression(max_iter=3000, class_weight="balanced").fit(vtr["emb"][mv], [meta[s] == "m" for s in vtr["spk"][mv]])
clf_f = LogisticRegression(max_iter=3000, class_weight="balanced").fit(cen, gm)
print(f"axis: t_m {t_m:.3f} t_f {t_f:.3f}; voice gender clf on {int(mv.sum())} utterances", flush=True)

vte = V.load_voice(f"{E}/voice_test.npz"); fte = V.load_face(f"{E}/face_test")
vkey = {f"{s}/{y}/{u}": e for s, y, u, e in zip(vte["spk"], vte["yt"], vte["utt"], vte["emb"])}
spk_te = sorted(set(fte["spk"])); cen_te = VF.centroids(fte, spk_te); g_te = np.array([meta[s] == "m" for s in spk_te])
check = {}
for seed in range(7):
    z = np.load(f"results/v2f7/n1194_pred_s{seed}.npz"); keys = z["key"]; spk = np.array([str(k).split("/")[0] for k in keys])
    pv_utt = clf_v.predict_proba(np.stack([vkey[str(k)] for k in keys]))[:, 1]
    S = [s for s in spk_te if s in set(spk)]
    P = l2n(np.stack([z["emb"][spk == s].mean(0) for s in S])); pv = np.array([pv_utt[spk == s].mean() for s in S])
    out = {"raw": P,
           "hard": l2n(P + (np.where(pv >= 0.5, t_m, t_f) - P @ d)[:, None] * d[None]),
           "soft": l2n(P + (pv * t_m + (1 - pv) * t_f - P @ d)[:, None] * d[None])}
    ci = [spk_te.index(s) for s in S]; C = cen_te[ci]; g = g_te[ci]
    for m, X in out.items():
        if m != "raw":
            np.savez(OUT / f"{m}_pred_s{seed}.npz", key=np.array([f"{s}/aligned/0" for s in S]), emb=X.astype(np.float32))
        sim = X @ C.T; n = len(S); win = sim[np.arange(n), np.arange(n)][:, None] > sim; off = ~np.eye(n, dtype=bool)
        same = off & (g[:, None] == g[None, :])
        check.setdefault(m, []).append(dict(vf=float(win[off].mean()), same=float(win[same].mean()),
                                            cos_target=float(np.diag(sim).mean()),
                                            pred_gender_ok=float(((clf_f.predict_proba(X)[:, 1] >= 0.5) == g).mean()),
                                            voice_gender_ok=float(((pv >= 0.5) == g).mean())))
summ = {m: {k: [round(float(np.mean([r[k] for r in rs])), 4), round(float(np.std([r[k] for r in rs], ddof=1)), 4)] for k in rs[0]} for m, rs in check.items()}
json.dump({"t_m": t_m, "t_f": t_f, "summary": summ, "per_seed": check}, open(OUT / "embedding_check.json", "w"), indent=1)
for m, s in summ.items():
    print(m, s, flush=True)
