#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict

import numpy as np

import metrics as M
import vox_data as V

RES = ["clean", "lr24", "lr16", "lr12", "lr8"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--face", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--scheme", default="B")
    ap.add_argument("--enrol-k", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = {r: V.load_face(a.face if r == "clean" else f"{a.face}_{r}", 0.3) for r in RES}
    clean = data["clean"]
    key = lambda d: list(zip(d["spk"], d["yt"], d["utt"]))
    spks = sorted(set(clean["spk"]))
    cls = {s: i for i, s in enumerate(spks)}
    with open(a.splits, newline="") as f:
        seeds = sorted({int(r["seed"]) for r in csv.DictReader(f) if r["scheme"] == a.scheme})
    acc = defaultdict(list)
    for seed in seeds:
        parts = V.load_parts(a.splits, a.scheme, seed)
        pc = V.assign(clean, parts)
        tr = pc == "train"
        if a.enrol_k:
            rng = np.random.default_rng(1000 + seed)
            utts = defaultdict(set)
            for s, y, u in np.array(key(clean))[tr]:
                utts[s].add((y, u))
            keep = {s: set(map(tuple, np.array(sorted(v))[rng.permutation(len(v))[:a.enrol_k]])) for s, v in utts.items()}
            tr = tr & np.array([(y, u) in keep.get(s, ()) for s, y, u in key(clean)])
        y_tr = np.array([cls[s] for s in clean["spk"][tr]])
        cen = V._l2n(np.stack([clean["emb"][tr][y_tr == c].mean(0) for c in range(len(spks))]))
        for r in RES:
            d = data[r]
            te = V.assign(d, parts) == "test"
            sim = M.cosine(d["emb"][te], cen)
            y = np.array([cls[s] for s in d["spk"][te]])
            bins = np.array([M.yaw_bin(v) if np.isfinite(v) else "" for v in d["yaw"][te]])
            for _, _, b in M.YAW_BINS + [(0, 0, "all")]:
                m = np.ones(len(y), bool) if b == "all" else bins == b
                if m.sum() < 5:
                    continue
                ge, im = M.pair_scores(sim[m], y[m], np.arange(len(spks)))
                acc[(r, b)].append((M.topk(sim[m], y[m], 1), M.eer(ge, im)[0], int(m.sum())))
    rows = []
    for (r, b), v in acc.items():
        t, e, n = zip(*v)
        rows.append({"resolution": r, "bin": b, "n_mean": round(float(np.mean(n))), "top1": M.mean_std(t), "eer": M.mean_std(e)})
    with open(f"{a.out}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    order = [b for _, _, b in M.YAW_BINS]
    for res in RES:
        pts = [(order.index(r["bin"]), r) for r in rows if r["resolution"] == res and r["bin"] in order]
        pts.sort(key=lambda t: t[0])
        x = [p[0] for p in pts]
        m = [float(p[1]["top1"].split(" ± ")[0]) for p in pts]
        s = [float(p[1]["top1"].split(" ± ")[1]) for p in pts]
        ax.errorbar(x, m, yerr=s, marker="o", capsize=3, label=res)
    ax.set_xticks(range(len(order)), order)
    ax.set_xlabel("|yaw|, degrees")
    ax.set_ylabel("Top-1 (frame level)")
    ax.set_title(f"{a.out.split('/')[-1]}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out}.png", dpi=140)


if __name__ == "__main__":
    main()
