#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import metrics as M
import vox_data as V

FACE_FILTERS = {"face_all": lambda y: np.ones_like(y, bool), "face_yaw<=15": lambda y: np.abs(y) <= 15,
                "face_yaw>30": lambda y: np.abs(y) > 30}


def utt_means(face, keep):
    g = defaultdict(list)
    for i in np.flatnonzero(keep):
        g[(face["spk"][i], face["yt"][i], face["utt"][i])].append(i)
    return {k: V._l2n(face["emb"][v].mean(0)) for k, v in g.items()}


def zn(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)


def evaluate(sc, y):
    sim = sc
    ge, im = M.pair_scores(sim, y, np.arange(sc.shape[1]))
    return {"top1": M.topk(sc, y, 1), "top5": M.topk(sc, y, 5), "eer": M.eer(ge, im)[0], "auc": M.auc(ge, im),
            "n": len(y)}


def run(a, data=None):
    if data is None:
        face = V.load_face(a.face, a.min_id_sim)
        voices = {}
        for spec in a.voice:
            name, path = spec.split("=", 1)
            voices[f"voice_{name}"] = V.load_voice(path)
    else:
        face, voices = data
    spks = sorted(set(face["spk"]))
    cls = {s: i for i, s in enumerate(spks)}
    face_utt = {n: utt_means(face, f(face["yaw"])) for n, f in FACE_FILTERS.items()}
    for spec in (getattr(a, "face_probe", None) or []):  # degraded probe faces (gallery stays clean face_all)
        name, path = spec.split("=", 1)
        fp = V.load_face(path, a.min_id_sim) if isinstance(path, str) else path
        face_utt[f"face_{name}"] = utt_means(fp, np.ones(len(fp["spk"]), bool))
    voice_utt = {n: {(s, y, u): e for s, y, u, e in zip(v["spk"], v["yt"], v["utt"], v["emb"])} for n, v in voices.items()}
    common = sorted(set(face_utt["face_all"]) & set.intersection(*[set(d) for d in voice_utt.values()]))
    with open(a.splits, newline="") as f:
        seeds = sorted({int(r["seed"]) for r in csv.DictReader(f) if r["scheme"] == a.scheme})
    fuse = [(f, v) for f in face_utt for v in voice_utt]
    rows = []
    for seed in seeds:
        parts = V.load_parts(a.splits, a.scheme, seed)
        part = {k: parts.get((k[0], k[1]), "") for k in common}
        # galleries from TRAIN: face = all train frames, voice = full-length train utterances of that voice set
        tr_keys = [k for k in common if part[k] == "train"]
        k_enrol = getattr(a, "enrol_k", 0)
        if k_enrol:  # few-shot enrolment: k random train utterances per person (same ones for face and voice)
            rng = np.random.default_rng(1000 + seed)
            by = defaultdict(list)
            for k in tr_keys:
                by[k[0]].append(k)
            tr_keys = [k for s_ in sorted(by) for k in
                       [by[s_][j] for j in rng.permutation(len(by[s_]))[:k_enrol]]]
        gal = {}
        for n, d in {**{"face_all": face_utt["face_all"]}, **voice_utt}.items():
            E = np.stack([d[k] for k in tr_keys])
            y = np.array([cls[k[0]] for k in tr_keys])
            gal[n] = V._l2n(np.stack([E[y == c].mean(0) for c in range(len(spks))]))

        def scores(name, keys):
            d = face_utt[name] if name in face_utt else voice_utt[name]
            g = gal["face_all"] if name in face_utt else gal.get("voice_full", gal[name])  # enrol full, probe short
            ok = [k for k in keys if k in d]
            return ok, M.cosine(np.stack([d[k] for k in ok]), g) if ok else np.zeros((0, len(spks)))
        for p in ("val", "test"):
            keys = [k for k in common if part[k] == p]
            for name in list(face_utt) + list(voice_utt):
                ok, sc = scores(name, keys)
                if p == "test" and ok:
                    rows.append({"seed": seed, "scenario": name, **evaluate(sc, np.array([cls[k[0]] for k in ok]))})
        # fusion: weight from val
        for fn, vn in fuse:
            best = None
            for p in ("val", "test"):
                keys = [k for k in common if part[k] == p]
                okf, sf = scores(fn, keys)
                okv, sv = scores(vn, okf)
                if not okf:
                    continue
                sf = sf[[okf.index(k) for k in okv]]
                y = np.array([cls[k[0]] for k in okv])
                if p == "val":
                    cand = []
                    for w in np.round(np.linspace(0, 1, 11), 2):
                        r = evaluate(w * zn(sf) + (1 - w) * zn(sv), y)
                        cand.append((-r["top1"], r["eer"], abs(w - 0.5), w))  # ties -> closest to equal weights
                    best = sorted(cand)[0][3]
                elif best is not None:
                    r = evaluate(best * zn(sf) + (1 - best) * zn(sv), y)
                    rows.append({"seed": seed, "scenario": f"fusion({fn}+{vn})", "w_face": best, **r})
        print(f"seed {seed}: " + "; ".join(f"{r['scenario']} {r['top1']:.3f}" for r in rows if r["seed"] == seed),
              flush=True)
    summ = []
    for name in dict.fromkeys(r["scenario"] for r in rows):
        rs = [r for r in rows if r["scenario"] == name]
        summ.append({"scenario": name, "n_test_mean": round(np.mean([r["n"] for r in rs])),
                     **{k: M.mean_std([r[k] for r in rs]) for k in ("top1", "top5", "eer", "auc")},
                     **({"w_face": M.mean_std([r["w_face"] for r in rs], "{:.2f}")} if "w_face" in rs[0] else {})})
    for s in summ:
        print(f"{s['scenario']:>36}: top1 {s['top1']}  EER {s['eer']}  (n~{s['n_test_mean']})"
              + (f"  w_face {s['w_face']}" if "w_face" in s else ""))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        for suf, rr in (("seeds", rows), ("summary", summ)):
            fields = list(dict.fromkeys(k for r in rr for k in r))
            with open(f"{a.out}_{suf}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rr)
    return summ


def selftest():
    import tempfile

    import splits as S
    rng = np.random.default_rng(0)
    C = 10
    cf, cv = rng.normal(size=(C, 64)), rng.normal(size=(C, 32))
    face = defaultdict(list)
    voice = defaultdict(list)
    utt = []
    for c in range(C):
        for v in range(4):
            for u in range(5):
                k = (f"id{c}", f"y{c}_{v}", f"{u:05d}")
                utt.append(dict(zip(("spk", "yt", "utt"), k)))
                for fr in range(3):
                    yaw = rng.uniform(-60, 60)
                    noise = 1.0 + 3.0 * (abs(yaw) > 30)  # turned heads are worse
                    for kk, vv in zip(("spk", "yt", "utt"), k):
                        face[kk].append(vv)
                    face["emb"].append(cf[c] + noise * rng.normal(size=64))
                    face["yaw"].append(yaw)
                for kk, vv in zip(("spk", "yt", "utt"), k):
                    voice[kk].append(vv)
                voice["emb"].append(cv[c] + 2.0 * rng.normal(size=32))
    face = {k: np.array(v) for k, v in face.items()}
    face["emb"] = V._l2n(face["emb"])
    voice = {k: np.array(v) for k, v in voice.items()}
    voice["emb"] = V._l2n(voice["emb"])
    with tempfile.TemporaryDirectory() as d:
        sp, _ = S.make_splits(utt, [0, 1])
        with open(f"{d}/s.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["scheme", "seed", "spk", "yt", "part", "n_utt"])
            w.writeheader()
            w.writerows(sp)
        a = argparse.Namespace(splits=f"{d}/s.csv", scheme="B", out=f"{d}/r", enrol_k=0)
        summ = {s["scenario"]: s for s in run(a, (face, {"voice_full": voice}))}
        a.enrol_k = 1
        summ1 = {s["scenario"]: s for s in run(a, (face, {"voice_full": voice}))}
    t1 = lambda n: float(summ1[n]["top1"].split(" ")[0])
    assert t1("voice_full") < float(summ["voice_full"]["top1"].split(" ")[0]), (summ1, summ)
    t = lambda n: float(summ[n]["top1"].split(" ")[0])
    assert t("face_yaw<=15") > t("face_yaw>30"), summ
    assert t("fusion(face_yaw>30+voice_full)") >= max(t("face_yaw>30"), t("voice_full")) - 0.02, summ
    print("selftest ok: yaw degradation visible, fusion >= best single modality (within 0.02)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--face")
    ap.add_argument("--voice", nargs="+", help="name=path.npz, e.g. full=voice_dev.npz 1s=voice_dev_1s.npz")
    ap.add_argument("--face-probe", nargs="*", help="name=dir of degraded probe faces, e.g. lr16=face_dev_lr16")
    ap.add_argument("--min-id-sim", type=float, default=0.3)
    ap.add_argument("--splits", default="splits.csv")
    ap.add_argument("--scheme", default="B")
    ap.add_argument("--enrol-k", type=int, default=0, help="k train utterances per person in the gallery (0 = all)")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    run(a)


if __name__ == "__main__":
    main()
