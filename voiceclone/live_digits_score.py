#!/usr/bin/env python3
import argparse, csv, json
from pathlib import Path
import numpy as np
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("sessions", nargs="+")
ap.add_argument("--out", default="results/live_digits")
ap.add_argument("--gallery-person", default="", help="person code that is also the stored live enrolment owner")
ap.add_argument("--thr", type=float, default=2.3)
a = ap.parse_args()

import bimodal as B, asr_challenge as AC
from cm_model import CM

cal = json.load(open("../results/llr_calib.json"))["conditions"]["voice_full"]
L = lambda s: round(cal["a"] * s + cal["b"], 2)
enc = B.Encoders("data/VoxCeleb/models", "cuda"); asr = AC.ASR(); cm = CM("../results/cm_model.npz")

enrol, trials, spoiled = {}, [], {}
for sd in map(Path, a.sessions):
    m = json.load(open(sd / "meta.json")); p = m["person"]
    x, sr = sf.read(sd / "enrol.wav", dtype="float32"); assert sr == 16000
    enrol[f"{p}:session"] = (p, B.l2n(enc.voice(x)))
    for t in m["trials"]:
        if t.get("spoiled"):
            spoiled[p] = spoiled.get(p, 0) + 1; continue
        trials.append((p, sd / t["file"], [int(c) for c in t["prompt"]]))
if a.gallery_person:
    G = np.load("../live/gallery_conditions.npz", allow_pickle=True)["g"].item()
    enrol[f"{a.gallery_person}:stored"] = (a.gallery_person, B.l2n(G["enrol_live_8s"]["voice"]))

rows = []
for p, f, pr in trials:
    x, _ = sf.read(f, dtype="float32"); txt = asr.text(x); c = cm.score(x); e = B.l2n(enc.voice(x))
    dok, cok = bool(AC.passed(pr, txt, 1)), bool(c >= cm.thr)
    for ename, (owner, ev) in enrol.items():
        s = float(e @ ev); llr = L(s)
        rows.append(dict(speaker=p, file=f.name, prompt="".join(map(str, pr)), text=txt, digits_ok=dok, cm=round(c, 3), cm_pass=cok,
                         enrol=ename, kind="genuine" if owner == p else "impostor", cos=round(s, 4), llr=llr,
                         llr_ok=llr >= a.thr, accept=dok and cok and llr >= a.thr))
    print(p, f.name, pr, repr(txt), dok, round(c, 3), flush=True)

Path(a.out).parent.mkdir(parents=True, exist_ok=True)
with open(f"{a.out}_items.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
mean = lambda v: round(float(np.mean(v)), 3) if len(v) else None
summ = {}
for (sp, en, kind) in dict.fromkeys((r["speaker"], r["enrol"], r["kind"]) for r in rows):
    R = [r for r in rows if r["speaker"] == sp and r["enrol"] == en]
    fail = dict(digits=sum(not r["digits_ok"] for r in R), cm=sum(not r["cm_pass"] for r in R), llr=sum(not r["llr_ok"] for r in R))
    summ[f"{sp} -> {en}"] = dict(kind=kind, n=len(R), digits_ok=mean([r["digits_ok"] for r in R]), cm_pass=mean([r["cm_pass"] for r in R]),
                                 llr_ok=mean([r["llr_ok"] for r in R]), llr_median=round(float(np.median([r["llr"] for r in R])), 2),
                                 accept=mean([r["accept"] for r in R]), failures_by_check=fail)
json.dump(dict(llr_thr=a.thr, cm_thr=cm.thr, spoiled=spoiled, pairs=summ), open(f"{a.out}.json", "w"), indent=2, ensure_ascii=False)
print(f"\n{'speaker -> enrolment':28s} {'kind':9s} {'n':>3s} {'digits':>7s} {'CM':>6s} {'LLR':>6s} {'accept':>7s} {'LLR med':>8s}")
for k, v in summ.items():
    print(f"{k:28s} {v['kind']:9s} {v['n']:3d} {v['digits_ok']:7.1%} {v['cm_pass']:6.1%} {v['llr_ok']:6.1%} {v['accept']:7.1%} {v['llr_median']:8.2f}")
print("spoiled:", spoiled)
