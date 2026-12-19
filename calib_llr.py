#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
import numpy as np


def pairs(E, key):
    enrol = "face_clean" if key.startswith("face") else "voice_full"
    by = defaultdict(list)
    for (p, v), r in E.items():
        by[p].append((v, r))
    gen, imp = [], []
    for p in by:
        for v, r in by[p]:
            if r[key] is None: continue
            for q in by:
                for w, s in by[q]:
                    if s[enrol] is None or (p == q and v == w): continue
                    (gen if p == q else imp).append(float(np.dot(r[key], s[enrol])))
    return np.array(gen), np.array(imp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    E = np.load(a.emb, allow_pickle=True)["data"].item()
    out = {"note": "LLR = a*cos + b per probe condition (enrolment clean/full); fused = sum over present modalities",
           "source": a.emb, "conditions": {}}
    for key in ("face_clean", "face_lr12", "face_lr8", "voice_full", "voice_2s", "voice_1s"):
        g, i = pairs(E, key)
        X = np.concatenate([g, i])[:, None]; y = np.concatenate([np.ones(len(g)), np.zeros(len(i))])
        lr = LogisticRegression(class_weight="balanced", C=1e4, max_iter=5000).fit(X, y)
        aa, bb = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        llr = lambda c: aa * c + bb
        # Cllr (calibration quality, bits): 0 = perfect, 1 = uninformative
        cllr = 0.5 * (np.mean(np.log2(1 + np.exp(-llr(g)))) + np.mean(np.log2(1 + np.exp(llr(i)))))
        out["conditions"][key] = {"a": aa, "b": bb, "n_genuine": len(g), "n_impostor": len(i),
                                  "genuine_llr_median": float(np.median(llr(g))), "impostor_llr_median": float(np.median(llr(i))),
                                  "impostor_llr_max": float(np.max(llr(i))), "cllr": float(cllr)}
        print(f"{key:11s} a {aa:7.2f} b {bb:7.2f}  gen {len(g)} imp {len(i)}  LLR med gen {np.median(llr(g)):6.2f} "
              f"imp {np.median(llr(i)):6.2f} (max {np.max(llr(i)):5.2f})  Cllr {cllr:.3f}")
    json.dump(out, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
