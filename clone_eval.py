#!/usr/bin/env python3
import argparse, glob, json
from pathlib import Path
import numpy as np
import bimodal as B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clones", required=True)
    ap.add_argument("--gallery", required=True)
    ap.add_argument("--calib", default="results/rehearsal_thr.json")
    ap.add_argument("--llr", default="results/llr_calib.json")
    ap.add_argument("--synth", default="results/synth_voices_emb.npz")
    ap.add_argument("--llr-thr", type=float, default=2.3)
    ap.add_argument("--z-thr", type=float, nargs="+", default=[8.92, 2.65])
    ap.add_argument("--models", default="data/VoxCeleb/models")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mu, sd = json.load(open(a.calib))["cohort"]["voice_full"]
    c = json.load(open(a.llr))["conditions"]["voice_full"]
    Z = lambda x: (x - mu) / sd
    L = lambda x: c["a"] * x + c["b"]
    G = {k: B.l2n(v["voice"]) for k, v in np.load(a.gallery, allow_pickle=True)["g"].item().items()}
    enc = B.Encoders(a.models, "cuda")
    res = {"thresholds": {"llr": a.llr_thr, "z": a.z_thr}, "attacks": {}}
    rows = []
    for d in sorted(Path(a.clones).glob("holos_*")):
        ref = d.name[len("holos_"):]
        targets = [k for k in G if k != ref and not (ref == "all" and k != "enrol_live_8s")]
        embs = [enc.voice(B.read_audio(f)) for f in sorted(d.glob("*.wav"))]
        cs = np.array([[float(e @ G[t]) for t in targets] for e in embs])
        live = np.array([float(e @ G["enrol_live_8s"]) for e in embs])
        r = {"reference": ref, "targets": targets, "n_utts": len(embs),
             "z_median": round(float(np.median(Z(cs))), 2), "llr_median": round(float(np.median(L(cs))), 2),
             "vs_live_enrol_z_median": round(float(np.median(Z(live))), 2),
             "vs_live_enrol_llr_median": round(float(np.median(L(live))), 2),
             "accept_llr_vs_live": float(np.mean(L(live) >= a.llr_thr)),
             **{f"accept_z{t}_vs_live": float(np.mean(Z(live) >= t)) for t in a.z_thr}}
        res["attacks"][ref] = r
        print(r, flush=True)
        rows += [(ref, float(x)) for x in live]
    # baselines
    names = list(G)
    gen = [float(G[x] @ G[y]) for i, x in enumerate(names) for y in names[i + 1:]]
    res["genuine_user_cross_recording"] = {"z": [round(float(Z(min(gen))), 2), round(float(Z(max(gen))), 2)],
                                           "llr": [round(float(L(min(gen))), 2), round(float(L(max(gen))), 2)]}
    if Path(a.synth).exists():
        S = np.load(a.synth)["emb"]
        m = S @ G["enrol_live_8s"]
        res["non_target_synthetic_vs_live"] = {"n": int(len(m)), "z_max": round(float(Z(m.max())), 2),
                                               "llr_max": round(float(L(m.max())), 2), "accept_llr": float(np.mean(L(m) >= a.llr_thr))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(f"{a.out}.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "attacks"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
