#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import metrics as M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for vdir in sorted(p for p in Path(a.root).iterdir() if p.is_dir()):
        per = []
        for s in sorted(vdir.glob("s*/summary.csv")):
            r = [x for x in csv.DictReader(open(s, newline="")) if x["kind"] == "from_voice"]
            if r:
                per.append(r[0])
        if not per:
            continue
        mean_of = lambda k: [float(str(x[k]).split(" ± ")[0]) for x in per]
        rows.append({"variant": vdir.name, "n_seeds": len(per), "n_images": sum(int(x["n_images"]) for x in per),
                     "face_found": M.mean_std(mean_of("face_found")), "top1": M.mean_std(mean_of("top1")),
                     "top5": M.mean_std(mean_of("top5")), "vf_1to2": M.mean_std(mean_of("vf_1to2")),
                     "cos_target": M.mean_std(mean_of("cos_target")), "cos_other_mean": M.mean_std(mean_of("cos_other_mean")),
                     "chance_top1": per[0]["chance_top1"]})
    with open(f"{a.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
