#!/usr/bin/env python3
import argparse
import csv
import random
from collections import defaultdict

SCHEMES = {"A": {"train": 0.70, "test": 0.30}, "B": {"train": 0.70, "val": 0.15, "test": 0.15}}


def split_speaker(videos, fracs, rng):
    """videos: list of (yt, n_utt). -> {yt: part}. Needs len(videos) >= len(fracs)."""
    parts = list(fracs)
    if len(videos) < len(parts):
        raise ValueError(f"{len(videos)} videos < {len(parts)} parts")
    v = videos[:]
    rng.shuffle(v)
    total = sum(n for _, n in v)
    got = {p: 0 for p in parts}
    out = {}
    first = parts[:]
    rng.shuffle(first)
    for p, (yt, n) in zip(first, v):  # one video per part
        out[yt] = p
        got[p] += n
    for yt, n in sorted(v[len(parts):], key=lambda t: -t[1]):  # big videos first -> closer to targets
        p = max(parts, key=lambda q: fracs[q] * total - got[q])
        out[yt] = p
        got[p] += n
    return out


def make_splits(utt_rows, seeds, schemes=SCHEMES):
    per = defaultdict(lambda: defaultdict(int))
    for r in utt_rows:
        per[r["spk"]][r["yt"]] += 1
    rows, skipped = [], set()
    for name, fracs in schemes.items():
        for seed in seeds:
            for spk in sorted(per):
                vids = sorted(per[spk].items())
                if len(vids) < len(fracs):
                    skipped.add((name, spk))
                    continue
                rng = random.Random(f"{name}-{seed}-{spk}")
                for yt, part in split_speaker(vids, fracs, rng).items():
                    rows.append({"scheme": name, "seed": seed, "spk": spk, "yt": yt, "part": part,
                                 "n_utt": per[spk][yt]})
    return rows, skipped


def summary(rows):
    tot = defaultdict(int)
    for r in rows:
        tot[(r["scheme"], r["seed"], r["part"])] += int(r["n_utt"])
    out = defaultdict(dict)
    for (s, seed, p), n in tot.items():
        out[(s, seed)][p] = n
    return {k: {p: round(n / sum(v.values()), 3) for p, n in v.items()} for k, v in out.items()}


def selftest():
    rng = random.Random(1)
    utt = [{"spk": f"s{s}", "yt": f"s{s}v{v}", "utt": f"{u}"}
           for s in range(10) for v in range(rng.randint(3, 12)) for u in range(rng.randint(1, 30))]
    rows, skipped = make_splits(utt, [0, 1, 2])
    assert not skipped
    # every (scheme, seed, speaker) has every part; each video in exactly one part
    seen = defaultdict(set)
    vid = defaultdict(set)
    for r in rows:
        seen[(r["scheme"], r["seed"], r["spk"])].add(r["part"])
        vid[(r["scheme"], r["seed"], r["yt"])].add(r["part"])
    for (sc, _, _), p in seen.items():
        assert p == set(SCHEMES[sc]), p
    assert all(len(p) == 1 for p in vid.values())
    # seeds differ, same seed is reproducible
    a = [r["part"] for r in rows if r["scheme"] == "A" and r["seed"] == 0]
    b = [r["part"] for r in rows if r["scheme"] == "A" and r["seed"] == 1]
    assert a != b
    rows2, _ = make_splits(utt, [0, 1, 2])
    assert rows == rows2
    # too few videos -> skipped, not crashed
    _, sk = make_splits([{"spk": "x", "yt": "x1", "utt": "1"}, {"spk": "x", "yt": "x2", "utt": "1"}], [0])
    assert ("B", "x") in sk and ("A", "x") not in sk
    sm = summary(rows)
    assert 0.55 < sm[("A", 0)]["train"] < 0.85, sm[("A", 0)]
    print("selftest ok:", {f"{k[0]}{k[1]}": v for k, v in list(sm.items())[:2]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--utterances", default="utterances.csv")
    ap.add_argument("--out", default="splits.csv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    with open(a.utterances, newline="", encoding="utf-8") as f:
        utt = list(csv.DictReader(f))
    rows, skipped = make_splits(utt, a.seeds)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["scheme", "seed", "spk", "yt", "part", "n_utt"])
        w.writeheader()
        w.writerows(rows)
    for sc in SCHEMES:
        sk = sorted(s for n, s in skipped if n == sc)
        if sk:
            print(f"!! scheme {sc}: {len(sk)} speakers with too few videos skipped: {' '.join(sk)}")
    for (sc, seed), v in sorted(summary(rows).items()):
        print(f"scheme {sc} seed {seed}: utterance shares {v}")
    print(f"{len(rows)} video rows -> {a.out}")


if __name__ == "__main__":
    main()
