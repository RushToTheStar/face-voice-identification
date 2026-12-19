#!/usr/bin/env python3
import csv, sys, json
from collections import Counter
f = sys.argv[1]; skip = float(sys.argv[sys.argv.index("--skip") + 1]) if "--skip" in sys.argv else 4.0
R = list(csv.DictReader(open(f))); t0 = {}
for r in R:
    t0.setdefault(r["stage"], float(r["t"]))
out = []
for st in dict.fromkeys(r["stage"] for r in R):
    rs = [r for r in R if r["stage"] == st and float(r["t"]) - t0[st] >= skip]      # first seconds: people change places
    n = len(rs); c = Counter(r["hyb_state"] for r in rs)
    fl = sorted(float(r["face_llr_best"]) for r in rs if r["face_llr_best"]); vl = sorted(float(r["voice_llr_best"]) for r in rs if r["voice_llr_best"])
    med = lambda v: v[len(v) // 2] if v else None
    row = {"stage": st, "n": n, "sum_accept": sum(r["llr_accept"] == "True" for r in rs) / n, "hybrid_accept": sum(r["hyb_accept"] == "True" for r in rs) / n,
           "limited": c["limited"] / n, "conflict": c["conflict"] / n, "reject": c["reject"] / n,
           "face_seen": len(fl) / n, "voice_seen": len(vl) / n, "face_llr_med": med(fl), "voice_llr_med": med(vl),
           "cm_fail": sum(r["cm_pass"] == "False" for r in rs) / n}
    out.append(row)
    print(f"{st[:48]:48s} n={n:3d} sum {row['sum_accept']:4.0%} hybrid {row['hybrid_accept']:4.0%} limited {row['limited']:4.0%} conflict {row['conflict']:4.0%} reject {row['reject']:4.0%}"
          f" | face {row['face_seen']:4.0%} LLR {row['face_llr_med'] if fl else float('nan'):6.1f} | voice {row['voice_seen']:4.0%} LLR {row['voice_llr_med'] if vl else float('nan'):6.1f} | cm fail {row['cm_fail']:3.0%}")
ch = f.replace("decisions_", "challenges_")
try:
    C = list(csv.DictReader(open(ch)))
    for r in C:
        print(f"challenge [{r['stage'][:30]}] asked {r['prompt']} heard '{r['text']}' digits {r['digits']} passed {r['passed']} cm {r['cm']} {r['cm_pass']}")
except FileNotFoundError:
    C = []
json.dump({"stages": out, "challenges": C, "skip_s": skip}, open(f.replace(".csv", "_summary.json"), "w"), indent=1, ensure_ascii=False)
