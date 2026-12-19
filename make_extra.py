#!/usr/bin/env python3
import argparse
import csv
import random
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", default="inventory.csv")
    ap.add_argument("--exclude", default="selection.csv", help="comma-separated selection csvs whose speakers to skip")
    ap.add_argument("--per-gender", type=int, default=150, help="0 = every remaining speaker")
    ap.add_argument("--videos", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="selection_extra.csv")
    ap.add_argument("--only", help="comma-separated selection csvs: take ONLY their speakers (more videos per known speaker)")
    ap.add_argument("--skip-videos", help="comma-separated selection csvs whose (spk, yt) videos are already taken")
    a = ap.parse_args()
    inv = list(csv.DictReader(open(a.inventory, newline="", encoding="utf-8")))
    excl = {r["spk"] for x in a.exclude.split(",") for r in csv.DictReader(open(x, newline="", encoding="utf-8"))}
    rd = lambda x: list(csv.DictReader(open(x, newline="", encoding="utf-8")))
    only = {r["spk"] for x in a.only.split(",") for r in rd(x)} if a.only else None
    taken = {(r["spk"], r["yt"]) for x in a.skip_videos.split(",") for r in rd(x)} if a.skip_videos else set()
    by = defaultdict(list)
    for r in inv:
        if (r["set"] == "dev" and r["spk"] not in excl and (only is None or r["spk"] in only)
                and (r["spk"], r["yt"]) not in taken):
            by[(r["gender"], r["spk"])].append(r)
    rows = []
    for g in ("m", "f"):
        spks = sorted(s for gg, s in by if gg == g)
        random.Random(f"{a.seed}-{g}").shuffle(spks)
        for s in (spks[:a.per_gender] if a.per_gender else spks):
            vids = sorted(by[(g, s)], key=lambda r: (-int(r["n_utt"]), r["yt"]))
            rows += vids[:a.videos]
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(inv[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len({r['spk'] for r in rows})} speakers, {len(rows)} videos, "
          f"{sum(int(r['n_utt']) for r in rows)} utterances -> {a.out}")


if __name__ == "__main__":
    main()
