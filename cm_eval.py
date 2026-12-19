#!/usr/bin/env python3
import argparse, glob, json, random, sys
from pathlib import Path
import numpy as np, torch
import bimodal as B
import metrics as M

AAS = Path(__file__).resolve().parent / "third_party" / "aasist"
N = 64600


def windows(x):
    if len(x) < N:
        x = np.tile(x, int(np.ceil(N / max(len(x), 1))))[:N]
    return [x[i:i + N] for i in range(0, len(x) - N + 1, N)] or [x[:N]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", default="AASIST")
    a = ap.parse_args()
    sys.path.insert(0, str(AAS))
    from models.AASIST import Model
    cfg = json.load(open(AAS / "config" / f"{a.conf}.conf"))
    net = Model(cfg["model_config"]).cuda().eval()
    net.load_state_dict(torch.load(AAS / cfg["model_path"], map_location="cuda", weights_only=True))

    def score(path):
        ws = windows(B.read_audio(path))
        with torch.no_grad():
            _, out = net(torch.tensor(np.stack(ws), dtype=torch.float32).cuda())
        return [float(v) for v in out[:, 1].cpu().numpy()]
    rnd = random.Random(0)
    groups = {
        "bona_target": sorted(glob.glob("data/target_speaker/ref/*.wav")),
        "bona_voxceleb": sorted(glob.glob("data/VoxCeleb/rehearsal_vox/*/*.mp4") + glob.glob("data/VoxCeleb/calib_vox/*/*.mp4")),
        "spoof_clone_target": sorted(glob.glob("data/target_speaker/clones/holos_*/*.wav")),
        "spoof_styletts2_teacher": sorted((lambda fs: rnd.sample(fs, min(30, len(fs))))(sorted(glob.glob("data/tts/teacher_wavs/*_0*.wav")))),
        "spoof_matcha_student": sorted((lambda fs: rnd.sample(fs, min(20, len(fs))))(sorted(glob.glob("data/tts/student_wavs/*.wav")))),
        "spoof_holos_preset": sorted(glob.glob("data/tts/holos_presets/holos_*.wav")),
        "spoof_styletts2_31": sorted(glob.glob("data/synth_voices/st2one/*.wav")),
    }
    S = {g: [] for g in groups}
    for g, fs in groups.items():
        for f in fs:
            S[g] += score(f)
        print(g, len(fs), "files", len(S[g]), "windows, median", round(float(np.median(S[g])), 2), flush=True)
    bona = np.array(S["bona_target"] + S["bona_voxceleb"])
    spoof = np.array([v for g in S if g.startswith("spoof") for v in S[g]])
    eer, thr = M.eer(bona, spoof)
    thr_target95 = float(np.percentile(S["bona_target"], 5))
    res = {"model": a.conf, "eer_bona_vs_spoof": eer, "thr_eer": thr, "thr_target95": thr_target95, "groups": {}}
    for g, v in S.items():
        v = np.array(v)
        res["groups"][g] = {"windows": len(v), "median": round(float(np.median(v)), 2), "p5": round(float(np.percentile(v, 5)), 2),
                            "p95": round(float(np.percentile(v, 95)), 2),
                            "pass_at_eer_thr": round(float(np.mean(v >= thr)), 3),
                            "pass_at_user95_thr": round(float(np.mean(v >= thr_target95)), 3)}
    json.dump(res, open(f"{a.out}.json", "w"), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
