#!/usr/bin/env python3
import argparse, csv, zlib
from collections import defaultdict
from pathlib import Path
import numpy as np

SR, K = 16000, 4


def l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


def make_encoder(name, device="cuda"):
    if name == "ecapa":
        import torch
        from voice_stage import load_encoder
        enc = load_encoder("data/VoxCeleb/models/ecapa", device)

        def f(x):
            with torch.no_grad():
                return enc.encode_batch(torch.from_numpy(np.ascontiguousarray(x, np.float32))[None].to(device)).squeeze().cpu().numpy()
        return f
    from voice_embed_ws import WeSpeaker
    return WeSpeaker(name, device)


def embed(a):
    import voice_embed as VE
    from voice_stage import read_audio
    rows = list(csv.DictReader(open(a.utterances)))
    if a.cohort:      # cohort: a.cohort speakers (sorted, every other one), 2 utterances each, full length
        by = defaultdict(list)
        for r in rows:
            by[r["spk"]].append(r)
        spk = sorted(by)[::max(1, len(by) // a.cohort)][:a.cohort]
        rows = [r for s in spk for r in by[s][:2]]
    enc = make_encoder(a.encoder)
    keys, E, F = [], [], []
    for i, r in enumerate(rows):
        x = VE.crop(read_audio(r["wav"]), 20.0)
        key = f"{r['spk']}/{r['yt']}/{r['utt']}"
        if a.cohort:
            F.append(enc(x))
        else:
            n = K * SR
            s = int(np.random.default_rng(zlib.crc32(r["wav"].encode())).integers(0, max(1, len(x) - n + 1)))
            seg = x[s:s + n]
            if len(seg) < n:
                seg = np.tile(seg, int(np.ceil(n / len(seg))))[:n]
            E.append(np.stack([enc(seg[j * SR:(j + 1) * SR]) for j in range(K)]))          # k consecutive 1-s windows
            F.append(np.stack([enc(seg[:k * SR]) for k in (2, 3, 4)]))                      # one window of 2/3/4 s
        keys.append(key)
        if i % 500 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, key=np.array(keys), spk=np.array([k.split("/")[0] for k in keys]),
             win=np.array(E, np.float32) if E else np.zeros(0), long=np.array(F, np.float32))
    print("saved", a.out, len(keys))


def asnorm(S, probe_coh, gal_coh, n=200):
    """S: probes x gallery raw cosines; *_coh: cosines to the cohort. Adaptive s-norm with the top-n cohort scores."""
    tp = np.sort(probe_coh, 1)[:, -n:]; tg = np.sort(gal_coh, 1)[:, -n:]
    mp, sp = tp.mean(1, keepdims=True), tp.std(1, keepdims=True) + 1e-9
    mg, sg = tg.mean(1)[None], tg.std(1)[None] + 1e-9
    return 0.5 * ((S - mp) / sp + (S - mg) / sg)


def metrics(S, y):
    import metrics as M
    top1 = float(np.mean(S.argmax(1) == y))
    gen = S[np.arange(len(y)), y]
    mask = np.ones_like(S, bool); mask[np.arange(len(y)), y] = False
    imp = S[mask]
    eer = M.eer(gen, imp)[0]
    thr = np.percentile(gen, 5)
    return top1, eer, float(np.mean(imp >= thr))


def evaluate(a):
    import vox_data as V
    W = np.load(Path(a.dir) / "win_test.npz")
    C = l2n(np.load(Path(a.dir) / "cohort.npz")["long"].astype(np.float32))
    G = np.load(a.gallery)
    gkey = {k: l2n(e.astype(np.float32)) for k, e in zip(G["key"], G["emb"])}
    wkey = {k: i for i, k in enumerate(W["key"])}
    win, lng = l2n(W["win"]), l2n(W["long"])
    seeds = sorted({int(r["seed"]) for r in csv.DictReader(open(a.splits)) if r["scheme"] == "B"})
    spks = sorted({k.split("/")[0] for k in wkey})
    cls = {s: i for i, s in enumerate(spks)}
    rows = []
    for seed in seeds:
        parts = V.load_parts(a.splits, "B", seed)
        part = {k: parts.get(tuple(k.split("/")[:2]), "") for k in wkey}
        tr = defaultdict(list)
        for k in sorted(wkey):
            if part[k] == "train" and k in gkey:
                tr[k.split("/")[0]].append(k)
        te = [k for k in sorted(wkey) if part[k] == "test"]
        y = np.array([cls[k.split("/")[0]] for k in te])
        rng = np.random.default_rng(1000 + seed)
        for ek in (1, 3, 0):
            gal = l2n(np.stack([np.mean([gkey[k] for k in (tr[s] if ek == 0 else [tr[s][j] for j in rng.permutation(len(tr[s]))[:ek]])], 0) for s in spks]))
            gc = gal @ C.T
            probes = {f"win1s_x{k}": l2n(win[[wkey[q] for q in te], :k].mean(1)) for k in range(1, K + 1)}
            probes.update({f"one_{k}s": lng[[wkey[q] for q in te], k - 2] for k in (2, 3, 4)})
            for pn, P in probes.items():
                S = P @ gal.T
                for norm, SS in (("raw", S), ("asnorm", asnorm(S, P @ C.T, gc, a.topn))):
                    t1, e, far = metrics(SS, y)
                    rows.append({"seed": seed, "enrol_k": ek or "all", "probe": pn, "norm": norm, "top1": t1, "eer": e, "far_at_frr5": far})
    import metrics as M
    out = []
    for key in dict.fromkeys((r["enrol_k"], r["probe"], r["norm"]) for r in rows):
        rs = [r for r in rows if (r["enrol_k"], r["probe"], r["norm"]) == key]
        out.append({"enrol_k": key[0], "probe": key[1], "norm": key[2], **{m: M.mean_std([r[m] for r in rs]) for m in ("top1", "eer", "far_at_frr5")}})
    for suf, rr in (("seeds", rows), ("summary", out)):
        with open(f"{a.out}_{suf}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    for r in out:
        print(f"enrol {r['enrol_k']:>3} {r['probe']:>10} {r['norm']:>6}: top1 {r['top1']}  EER {r['eer']}  FAR@FRR5 {r['far_at_frr5']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "eval"])
    ap.add_argument("--encoder", default="ecapa")
    ap.add_argument("--utterances")
    ap.add_argument("--cohort", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--dir")
    ap.add_argument("--gallery")
    ap.add_argument("--splits", default="splits_test.csv")
    ap.add_argument("--topn", type=int, default=200)
    a = ap.parse_args()
    embed(a) if a.cmd == "embed" else evaluate(a)
