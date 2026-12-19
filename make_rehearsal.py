#!/usr/bin/env python3
import argparse
import csv
import random
import subprocess
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--utterances", required=True)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--people", type=int, default=20)
    ap.add_argument("--clips", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude-dir", help="skip people that already have a folder here (e.g. the rehearsal set)")
    ap.add_argument("--any-gender", action="store_true", help="take people regardless of gender balance")
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.utterances, newline="", encoding="utf-8"))
            if 5.0 <= float(r["duration"]) <= 10.0 and float(r["score"]) >= 0.9 and (Path(a.videos) / f"{r['yt']}.mp4").exists()]
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["spk"]][r["yt"]].append(r)
    rnd = random.Random(a.seed)
    pick = {}
    excl = {p.name for p in Path(a.exclude_dir).iterdir()} if a.exclude_dir else set()
    for g in (("m", "f") if not a.any_gender else ("*",)):
        spks = sorted(s for s, v in by.items() if len(v) >= a.clips and s not in excl
                      and (g == "*" or next(iter(v.values()))[0]["gender"] == g))
        rnd.shuffle(spks)
        for s in spks[:a.people // (2 if g != "*" else 1)]:
            yts = sorted(by[s])
            rnd.shuffle(yts)
            pick[s] = [rnd.choice(by[s][y]) for y in yts[:a.clips]]
    for s, rs in sorted(pick.items()):
        d = Path(a.out) / s
        d.mkdir(parents=True, exist_ok=True)
        for r in rs:
            dst = d / f"{r['yt']}_{r['utt']}.mp4"
            if dst.exists():
                continue
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-ss", r["offset"], "-t", r["duration"],
                            "-i", str(Path(a.videos) / f"{r['yt']}.mp4"), "-c:v", "libx264", "-preset", "veryfast",
                            "-c:a", "aac", str(dst)], check=True, stdin=subprocess.DEVNULL)
        print(f"{s} ({rs[0]['gender']}): " + ", ".join(f"{r['yt']}/{r['utt']} {float(r['duration']):.1f}s" for r in rs),
              flush=True)
    print(f"{len(pick)} people -> {a.out}")


if __name__ == "__main__":
    main()
