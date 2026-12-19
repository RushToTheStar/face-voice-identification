#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import bimodal as B
import metrics as M

VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".3gp"}
FACE_C = {"clean": None, "lr12": 12, "lr8": 8}
VOICE_C = {"full": None, "2s": 2.0, "1s": 1.0}
SCENARIOS = ([("face_" + f, None) for f in FACE_C] + [(None, "voice_" + v) for v in VOICE_C] +
             [("face_clean", "voice_full"), ("face_lr12", "voice_1s"), ("face_lr8", "voice_2s"), ("face_lr8", "voice_1s")])


def list_videos(root):
    people = {}
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        vids = sorted(p for p in d.iterdir() if p.suffix.lower() in VIDEO_EXT)
        if vids:
            people[d.name] = vids
    return people


def embed_all(people, a):
    """-> {(person, video name): {"face_clean": emb|None, ..., "voice_1s": emb|None, "face_px": width, "n_face": k}}"""
    cache = Path(f"{a.out}_emb.npz")
    z = dict(np.load(cache, allow_pickle=True)) if cache.exists() else {}
    old = z["data"].item() if z else {}
    if z and str(z.get("voice_enc", "ecapa")) != a.voice_enc:
        raise SystemExit(f"{cache} was made with voice encoder {z.get('voice_enc', 'ecapa')}, not {a.voice_enc}: use another --out")
    todo = [(p, v) for p, vs in people.items() for v in vs if (p, v.name) not in old]
    if todo:
        enc = B.Encoders(a.models, a.device, voice_enc=a.voice_enc)
        for i, (p, v) in enumerate(todo, 1):
            frames, wav = B.read_frames(v, a.fps, a.max_frames), B.read_audio(v)
            r = {}
            for c, px in FACE_C.items():
                r[f"face_{c}"], n, w = enc.face(frames, px)
                if c == "clean":
                    r["n_face"], r["face_px"] = n, w
            for c, sec in VOICE_C.items():
                r[f"voice_{c}"] = enc.voice(wav, sec)
            r["seconds"] = len(wav) / 16000
            old[(p, v.name)] = r
            print(f"[{i}/{len(todo)}] {p}/{v.name}: {len(frames)} frames, face in {r['n_face']} "
                  f"(~{r['face_px']:.0f} px wide), audio {r['seconds']:.1f} s", flush=True)
            np.savez(cache, data=np.array(old, dtype=object), voice_enc=a.voice_enc)
    return old


def evaluate(E, people, a):
    persons = sorted(people)
    eligible = [p for p in persons if len(people[p]) >= 2]
    n_en = min(a.n_enrolled, len(eligible) - 1) if a.n_enrolled else len(eligible) // 2
    # cohort statistics per probe condition: different people, probe condition vs enrolment condition
    cohort = {}
    for key in [f"face_{c}" for c in FACE_C] + [f"voice_{c}" for c in VOICE_C]:
        enrol_key = "face_clean" if key.startswith("face") else "voice_full"
        sims = [float(np.dot(E[(p, v.name)][key], E[(q, w.name)][enrol_key]))
                for p in persons for q in persons if p != q for v in people[p] for w in people[q]
                if E[(p, v.name)][key] is not None and E[(q, w.name)][enrol_key] is not None]
        cohort[key] = (float(np.mean(sims)), float(np.std(sims) + 1e-6)) if sims else (0.0, 1.0)
    thr_fixed = json.loads(Path(a.thr_from).read_text())["thr"] if a.thr_from else a.thr
    llr = json.loads(Path(a.llr_calib).read_text())["conditions"] if a.llr_calib else None
    modes = ["mean"] + (["llr"] if llr else [])
    rng = np.random.default_rng(a.seed)
    rows = []
    for split in range(a.splits):
        enrolled = sorted(rng.choice(eligible, n_en, replace=False))
        gallery, genuine = {}, []
        for p in enrolled:
            vids = list(people[p])
            k = int(rng.integers(len(vids)))
            ev = vids.pop(k)
            gallery[p] = {"face": E[(p, ev.name)]["face_clean"], "voice": E[(p, ev.name)]["voice_full"]}
            genuine += [(p, v) for v in vids]
        impostor = [(p, v) for p in persons if p not in enrolled for v in people[p]]
        S = B.Scorer(gallery, cohort, llr)
        for mode, (fk, vk) in [(m, sc) for m in modes for sc in SCENARIOS]:
            name = "+".join(x for x in (fk, vk) if x)
            thr_use = thr_fixed if mode == "mean" else a.llr_thr

            def fused(p, v):
                e = E[(p, v.name)]
                if mode == "llr":
                    return S.score_llr(face=e[fk] if fk else None, voice=e[vk] if vk else None,
                                       face_key=fk or "face_clean", voice_key=vk or "voice_full")
                f, _ = S.score(face=e[fk] if fk else None, voice=e[vk] if vk else None, face_key=fk, voice_key=vk)
                return f
            g_ok, g_sc, i_sc = [], [], []
            for p, v in genuine:
                f = fused(p, v)
                if np.all(np.isnan(f)):
                    g_ok.append(False)
                    g_sc.append(-np.inf)
                    continue
                g_ok.append(S.names[int(np.nanargmax(f))] == p)
                g_sc.append(float(f[S.names.index(p)]))
            for p, v in impostor:
                f = fused(p, v)
                i_sc.append(float(np.nanmax(f)) if not np.all(np.isnan(f)) else -np.inf)
            g_ok, g_sc, i_sc = np.array(g_ok), np.array(g_sc), np.array(i_sc)
            eer, thr_eer = M.eer(g_sc, i_sc)
            r = {"split": split, "fusion": mode, "scenario": name, "n_enrolled": len(enrolled), "n_genuine": len(g_sc),
                 "n_impostor": len(i_sc), "id_rate": float(g_ok.mean()), "eer": eer, "thr_eer": thr_eer,
                 "dir_far0": float((g_ok & (g_sc > (i_sc.max() if len(i_sc) else -np.inf))).mean())}
            if thr_use is not None:
                r["thr"] = thr_use
                r["far"] = float((i_sc >= thr_use).mean())
                r["frr"] = float(1 - (g_ok & (g_sc >= thr_use)).mean())
            rows.append(r)
    summ = []
    for mode, name in dict.fromkeys((r["fusion"], r["scenario"]) for r in rows):
        rs = [r for r in rows if r["scenario"] == name and r["fusion"] == mode]
        s = {"fusion": mode, "scenario": name, "n_genuine": rs[0]["n_genuine"], "n_impostor": rs[0]["n_impostor"]}
        if "thr" in rs[0]:
            s["thr"] = rs[0]["thr"]
        for k in ("id_rate", "eer", "dir_far0", "far", "frr", "thr_eer"):
            if k in rs[0]:
                s[k] = M.mean_std([r[k] for r in rs])
        summ.append(s)
    return rows, summ, cohort, thr_fixed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--voice-enc", default="ecapa", help="ecapa | WeSpeaker model dir under <models>/wespeaker (calibrate per encoder)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-enrolled", type=int, default=0, help="0 = half of the people with >= 2 videos")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--max-frames", type=int, default=40)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--thr", type=float, default=None, help="fixed decision threshold on the fused z score")
    ap.add_argument("--thr-from", help="json with {'thr': ...} (e.g. the rehearsal's <out>_thr.json)")
    ap.add_argument("--llr-calib", help="calib_llr.py json -> also evaluate the LLR fusion (in parallel with mean z)")
    ap.add_argument("--llr-thr", type=float, default=0.0, help="decision threshold on the fused LLR")
    a = ap.parse_args()
    people = list_videos(a.root)
    print(f"{len(people)} people, {sum(len(v) for v in people.values())} videos; "
          f"{sum(len(v) >= 2 for v in people.values())} with >= 2 videos", flush=True)
    E = embed_all(people, a)
    rows, summ, cohort, thr = evaluate(E, people, a)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    for suf, rr in (("splits", rows), ("summary", summ)):
        with open(f"{a.out}_{suf}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rr for k in r)))
            w.writeheader()
            w.writerows(rr)
    # EER threshold of the clean bimodal scenario -> reusable fixed threshold for another dataset
    clean = [r for r in rows if r["scenario"] == "face_clean+voice_full" and r["fusion"] == "mean"]
    B.save_json({"thr": float(np.median([r["thr_eer"] for r in clean])), "cohort": cohort,
                 "note": "median EER threshold of face_clean+voice_full over splits"}, f"{a.out}_thr.json")
    for s in summ:
        print(f"{s['fusion']:>4} {s['scenario']:>22}: id {s['id_rate']}  EER {s['eer']}  DIR@FAR0 {s['dir_far0']}"
              + (f"  FAR {s['far']}  FRR {s['frr']}" if "far" in s else ""))
    print(f"fixed threshold used: {thr}")


if __name__ == "__main__":
    main()
