#!/usr/bin/env python3
import csv, sys
import numpy as np
D = list(csv.DictReader(open(sys.argv[1])))
T = list(csv.DictReader(open(sys.argv[2])))
med = lambda x: f"{np.median(x):.1f}" if len(x) else "-"
p95 = lambda x: f"{np.percentile(x, 95):.1f}" if len(x) else "-"
print("stage | accept | face z | voice z | fused (min) | face srv ms med/p95 | voice srv ms med/p95 | face rtt | voice rtt")
for s in dict.fromkeys(r["stage"] for r in D):
    d = [r for r in D if r["stage"] == s][4:]          # skip the first second of each stage (stale results)
    g = lambda k: [float(r[k]) for r in d if r[k]]
    fu = g("fused")
    acc = np.mean([r["accept"] == "True" for r in d])
    t = [r for r in T if r["stage"] == s]
    tt = lambda kind, k: [float(r[k]) for r in t if r["kind"] == kind]
    print(f"{s} | {acc:.2f} | {med(g('face_z'))} | {med(g('voice_z'))} | {med(fu)} ({min(fu) if fu else float('nan'):.1f}) | "
          f"{med(tt('face','server_ms'))}/{p95(tt('face','server_ms'))} | {med(tt('voice','server_ms'))}/{p95(tt('voice','server_ms'))} | "
          f"{med(tt('face','rtt_ms'))} | {med(tt('voice','rtt_ms'))}")
