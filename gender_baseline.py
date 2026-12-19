#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import numpy as np

import vox_data as V
import voice2face as VF


def run(a):
    from sklearn.linear_model import LogisticRegression
    voice, face = V.load_voice(a.voice), V.load_face(a.face, 0.3)
    voice_t, face_t = V.load_voice(a.voice_test), V.load_face(a.face_test, 0.3)
    g_face = dict(zip(voice["spk"], voice["gender"]))
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(voice["emb"], voice["gender"])
    acc = float((clf.predict(voice_t["emb"]) == voice_t["gender"]).mean())
    mean_face = {g: V._l2n(face["emb"][np.array([g_face.get(s) == g for s in face["spk"]])].mean(0)) for g in ("m", "f")}
    spk_te = sorted(set(voice_t["spk"]) & set(face_t["spk"]))
    gal = VF.centroids(face_t, spk_te)
    m = np.isin(voice_t["spk"], spk_te)
    pred = np.stack([mean_face[g] for g in clf.predict(voice_t["emb"][m])])
    # tiny jitter: all probes of one gender share one vector -> break exact ties between identities randomly
    pred = V._l2n(pred + 1e-6 * np.random.default_rng(0).normal(size=pred.shape))
    gmap = dict(zip(voice_t["spk"], voice_t["gender"]))
    r = VF.score(pred, np.array([spk_te.index(s) for s in voice_t["spk"][m]]), gal, [gmap[s] for s in spk_te])
    r = {"mode": "gender_only_open", "voice_gender_acc": acc, **r}
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(f"{a.out}_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r))
            w.writeheader()
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voice")
    ap.add_argument("--face")
    ap.add_argument("--voice-test")
    ap.add_argument("--face-test")
    ap.add_argument("--out")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
