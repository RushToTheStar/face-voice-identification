#!/usr/bin/env python3
import argparse, csv, glob, json, random, subprocess, zlib
from pathlib import Path
import numpy as np, torch
import bimodal as B
import metrics as M

SR, WIN = 16000, 64000


def codec(x, rng):
    opts = [("libopus", "ogg", ["12k", "24k", "32k"]), ("aac", "adts", ["32k", "64k", "96k"]),
            ("libmp3lame", "mp3", ["32k", "64k", "128k"])]
    fmt, ext, br = opts[int(rng.integers(len(opts)))]
    enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-c:a", fmt,
                          "-b:a", br[int(rng.integers(len(br)))], "-f", ext, "-"], input=x.astype(np.float32).tobytes(), capture_output=True).stdout
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-"],
                         input=enc, capture_output=True).stdout
    y = np.frombuffer(dec, np.float32)
    return y if len(y) > SR // 2 else x


def degrade(x, rng):
    if rng.random() < 0.5:
        x = codec(x, rng)
    if rng.random() < 0.5:
        n = rng.standard_normal(len(x)).astype(np.float32)
        if rng.random() < 0.5:                       # brown-ish noise
            n = np.cumsum(n); n -= np.convolve(n, np.ones(400) / 400, "same")
        snr = rng.uniform(10, 40)
        p = np.mean(x ** 2) + 1e-9
        x = x + n * np.sqrt(p / (np.mean(n ** 2) + 1e-9) / 10 ** (snr / 10))
    x = x * 10 ** (rng.uniform(-12, 6) / 20)
    return np.clip(x, -1, 1).astype(np.float32)


def windows(x, n=3):
    if len(x) < WIN:
        x = np.tile(x, int(np.ceil(WIN / max(len(x), 1))))[:WIN]
    starts = list(range(0, len(x) - WIN + 1, WIN))[:n] or [0]
    return [x[s:s + WIN] for s in starts]


class Feat:
    def __init__(self, name="microsoft/wavlm-base-plus"):
        from transformers import AutoFeatureExtractor, WavLMModel
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.m = WavLMModel.from_pretrained(name).cuda().eval()

    def __call__(self, wins):
        inp = self.fe(wins, sampling_rate=SR, return_tensors="pt", padding=True)
        with torch.no_grad():
            hs = self.m(inp["input_values"].cuda(), output_hidden_states=True).hidden_states
        return torch.stack([h.mean(1) for h in hs], 1).mean(0).cpu().numpy()     # (layers, dim), averaged over windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rnd = random.Random(0)
    items = [r for r in csv.DictReader(open(Path(a.data) / "list.csv"))]
    extra = {
        "target_bona": sorted(glob.glob("data/target_speaker/ref/*.wav")),
        "target_clone": sorted(glob.glob("data/target_speaker/clones/holos_*/*.wav")),
        "styletts2_teacher": sorted((lambda fs: rnd.sample(fs, min(30, len(fs))))(sorted(glob.glob("data/tts/teacher_wavs/*_0*.wav")))),
        "matcha_student": sorted((lambda fs: rnd.sample(fs, min(20, len(fs))))(sorted(glob.glob("data/tts/student_wavs/*.wav")))),
        "styletts2_31": sorted(glob.glob("data/synth_voices/st2one/*.wav")),
        "holos_preset": sorted(glob.glob("data/tts/holos_presets/holos_*.wav")),
    }
    for g, fs in extra.items():
        lab = "bona" if g.endswith("bona") else "spoof"
        items += [{"split": g, "label": lab, "spk": g, "path": f} for f in fs]
    cache = Path(f"{a.out}_feat.npz")
    F = dict(np.load(cache, allow_pickle=True))["f"].item() if cache.exists() else {}
    fx = Feat()
    for i, r in enumerate(items):
        x = B.read_audio(r["path"])
        rng = np.random.default_rng(zlib.crc32(r["path"].encode()))
        keys = [("clean", x)]
        if r["split"] in ("train", "val", "test"):
            keys.append(("deg", degrade(x, rng)))
        for kind, y in keys:
            k = (r["path"], kind)
            if k not in F:
                F[k] = fx(windows(y)).astype(np.float16)
        if i % 500 == 0:
            print(f"features {i}/{len(items)}", flush=True)
            np.savez(cache, f=np.array(F, dtype=object))
    np.savez(cache, f=np.array(F, dtype=object))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    def XY(split, kind):
        rs = [r for r in items if r["split"] == split]
        return np.stack([F[(r["path"], kind)] for r in rs]).astype(np.float32), np.array([r["label"] == "bona" for r in rs], int)
    # train on degraded + clean (both classes identically), choose the layer on val (degraded)
    Xtr = np.concatenate([XY("train", "deg")[0], XY("train", "clean")[0]]); ytr = np.concatenate([XY("train", "deg")[1], XY("train", "clean")[1]])
    Xva, yva = XY("val", "deg")
    layers = list(range(Xtr.shape[1])) + ["all"]
    val = {}
    for L in layers:
        f = (lambda X: X.reshape(len(X), -1)) if L == "all" else (lambda X, L=L: X[:, L])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(f(Xtr), ytr)
        s = clf.decision_function(f(Xva))
        val[L] = (M.eer(s[yva == 1], s[yva == 0])[0], clf, f)
        print(f"layer {L}: val EER {val[L][0]:.4f}", flush=True)
    best = min(val, key=lambda L: val[L][0])
    _, clf, f = val[best]
    sv = clf.decision_function(f(Xva))
    eer_v, thr_eer = M.eer(sv[yva == 1], sv[yva == 0])
    thr95 = float(np.percentile(sv[yva == 1], 5))
    res = {"layer": best, "val_eer": eer_v, "thr_eer": thr_eer, "thr_bona95": thr95, "groups": {}, "tests": {}}
    for split in ("test",):
        for kind in ("clean", "deg"):
            X, y = XY(split, kind); s = clf.decision_function(f(X))
            res["tests"][f"voxceleb_test_{kind}"] = {"eer": M.eer(s[y == 1], s[y == 0])[0],
                                                     "bona_pass": float(np.mean(s[y == 1] >= thr_eer)),
                                                     "spoof_pass": float(np.mean(s[y == 0] >= thr_eer))}
    for g in extra:
        X, _ = XY(g, "clean"); s = clf.decision_function(f(X))
        res["groups"][g] = {"n": len(s), "median": round(float(np.median(s)), 2),
                            "pass_at_eer_thr": round(float(np.mean(s >= thr_eer)), 3),
                            "pass_at_bona95_thr": round(float(np.mean(s >= thr95)), 3)}
    ub, uc = XY("target_bona", "clean")[0], XY("target_clone", "clean")[0]
    res["tests"]["user_eer"] = M.eer(clf.decision_function(f(ub)), clf.decision_function(f(uc)))[0]
    unseen = np.concatenate([clf.decision_function(f(XY(g, "clean")[0])) for g in ("styletts2_teacher", "matcha_student", "styletts2_31", "holos_preset")])
    vb = clf.decision_function(f(XY("test", "clean")[0][XY("test", "clean")[1] == 1]))
    res["tests"]["unseen_tts_vs_voxceleb_test_bona_eer"] = M.eer(vb, unseen)[0]
    json.dump(res, open(f"{a.out}.json", "w"), indent=2, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
