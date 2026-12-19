#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import numpy as np

import metrics as M
import vox_data as V


def build(dv, df, h=256, p=0.3):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.v = nn.Sequential(nn.Linear(dv, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h))
            self.f = nn.Sequential(nn.Linear(df, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, h))
            self.head = nn.Sequential(nn.Linear(5 * h, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, 2))

        def forward(self, v, f1, f2):
            v, f1, f2 = self.v(v), self.f(f1), self.f(f2)
            return self.head(torch.cat([v, f1, f2, v * f1, v * f2], 1))
    return Net()


def triplets(voice_emb, voice_spk, face_by_spk, rng, n):
    """Random (voice, face1, face2, label): label = index of the matching face (0/1)."""
    spks = list(face_by_spk)
    i = rng.integers(0, len(voice_emb), n)
    pos = np.array([face_by_spk[voice_spk[k]][rng.integers(len(face_by_spk[voice_spk[k]]))] for k in i])
    neg_spk = []
    for k in i:
        o = spks[rng.integers(len(spks))]
        while o == voice_spk[k]:
            o = spks[rng.integers(len(spks))]
        neg_spk.append(o)
    neg = np.array([face_by_spk[o][rng.integers(len(face_by_spk[o]))] for o in neg_spk])
    lab = rng.integers(0, 2, n)
    f1 = np.where(lab[:, None] == 0, pos, neg)
    f2 = np.where(lab[:, None] == 0, neg, pos)
    return voice_emb[i], f1, f2, lab


def fit(vtr, str_, ftr, vva, sva, fva, a, seed):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build(vtr.shape[1], next(iter(ftr.values())).shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    va = [torch.tensor(x) for x in triplets(vva, sva, fva, np.random.default_rng(10_000 + seed), 4000)]
    best, state, bad = np.inf, None, 0
    for ep in range(a.epochs):
        net.train()
        v, f1, f2, y = (torch.tensor(x) for x in triplets(vtr, str_, ftr, rng, a.per_epoch))
        for b in range(0, len(y), a.batch):
            loss = F.cross_entropy(net(v[b:b + a.batch], f1[b:b + a.batch], f2[b:b + a.batch]), y[b:b + a.batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = F.cross_entropy(net(*va[:3]), va[3]).item()
        if vl < best - 1e-4:
            best, bad, state = vl, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad > a.patience:
                break
    net.load_state_dict(state)
    net.eval()
    return net, ep + 1


def evaluate(net, voice, cen, spks, gender):
    import torch
    idx = {s: i for i, s in enumerate(spks)}
    m = np.isin(voice["spk"], spks)
    V_, S_ = voice["emb"][m], voice["spk"][m]
    C = len(spks)
    win, same = [], []
    g = np.asarray(gender)
    with torch.no_grad():
        for o in range(C):
            pass
        for t_spk in spks:
            t = idx[t_spk]
            vv = torch.tensor(V_[S_ == t_spk])
            for o in range(C):
                if o == t:
                    continue
                n = len(vv)
                ft = torch.tensor(np.repeat(cen[t][None], n, 0))
                fo = torch.tensor(np.repeat(cen[o][None], n, 0))
                # both orders, averaged -> no position bias
                p1 = torch.softmax(net(vv, ft, fo), 1)[:, 0]
                p2 = torch.softmax(net(vv, fo, ft), 1)[:, 1]
                ok = ((p1 + p2) / 2 > 0.5).numpy()
                win.append(ok)
                same.append(np.full(n, g[t] == g[o]))
    win, same = np.concatenate(win), np.concatenate(same)
    return {"vf_1to2": float(win.mean()), "vf_1to2_same_gender": float(win[same].mean()),
            "vf_1to2_cross_gender": float(win[~same].mean()),
            "vf_1to2_gender_oracle": float((~same).mean() + 0.5 * same.mean()), "n_pairs": int(len(win))}


def run(a, data=None):
    import torch
    torch.set_num_threads(a.threads)
    if data is None:
        data = (V.load_voice(a.voice), V.load_face(a.face, 0.3), V.load_voice(a.voice_test), V.load_face(a.face_test, 0.3))
    voice, face, voice_t, face_t = data
    spk_tr = sorted(set(voice["spk"]) & set(face["spk"]))
    spk_te = sorted(set(voice_t["spk"]) & set(face_t["spk"]))
    face_by = {s: face["emb"][face["spk"] == s] for s in spk_tr}
    cen_te = V._l2n(np.stack([face_t["emb"][face_t["spk"] == s].mean(0) for s in spk_te]))
    gmap = dict(zip(voice_t["spk"], voice_t["gender"]))
    rows = []
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        hold = set(rng.choice(spk_tr, max(2, int(0.15 * len(spk_tr))), replace=False))
        tr = np.array([s not in hold for s in voice["spk"]]) & np.isin(voice["spk"], spk_tr)
        va = np.isin(voice["spk"], list(hold))
        net, ep = fit(voice["emb"][tr], voice["spk"][tr], {s: face_by[s] for s in spk_tr if s not in hold},
                      voice["emb"][va], voice["spk"][va], {s: face_by[s] for s in hold}, a, seed)
        r = {"seed": seed, "epochs": ep, **evaluate(net, voice_t, cen_te, spk_te, [gmap.get(s, "") for s in spk_te])}
        rows.append(r)
        print(f"seed {seed}: 1:2 {r['vf_1to2']:.3f} same-gender {r['vf_1to2_same_gender']:.3f} "
              f"cross-gender {r['vf_1to2_cross_gender']:.3f} (gender oracle {r['vf_1to2_gender_oracle']:.3f}, {ep} ep)",
              flush=True)
    keys = ["vf_1to2", "vf_1to2_same_gender", "vf_1to2_cross_gender", "vf_1to2_gender_oracle"]
    s = {k: M.mean_std([r[k] for r in rows]) for k in keys}
    print("svhf-style open-set: " + "  ".join(f"{k} {v}" for k, v in s.items()))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(f"{a.out}_seeds.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(f"{a.out}_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["mode", *s])
            w.writeheader()
            w.writerow({"mode": "svhf_style_open", **s})
    return s, rows


def selftest():
    rng = np.random.default_rng(0)
    Wf, Wv = rng.normal(size=(32, 8)), rng.normal(size=(24, 8))

    def make(n, pre):
        v = {"spk": [], "yt": [], "utt": [], "gender": [], "emb": []}
        f = {"spk": [], "emb": []}
        for s in range(n):
            z = rng.normal(size=8)
            for u in range(8):
                v["spk"].append(f"{pre}{s}"), v["yt"].append("y"), v["utt"].append(str(u))
                v["gender"].append("m" if s % 2 else "f"), v["emb"].append(Wv @ z + 0.5 * rng.normal(size=24))
            for k in range(6):
                f["spk"].append(f"{pre}{s}"), f["emb"].append(Wf @ z + 0.5 * rng.normal(size=32))
        v = {k: np.array(x) for k, x in v.items()}
        f = {k: np.array(x) for k, x in f.items()}
        v["emb"], f["emb"] = V._l2n(v["emb"].astype(np.float32)), V._l2n(f["emb"].astype(np.float32))
        return v, f
    v, f = make(40, "d")
    vt, ft = make(10, "t")
    a = argparse.Namespace(seeds=[0], lr=2e-3, wd=1e-4, epochs=60, per_epoch=4000, batch=256, patience=3, threads=2,
                           out=None)
    s, rows = run(a, (v, f, vt, ft))
    assert rows[0]["vf_1to2"] > 0.75, rows
    vt["emb"] = V._l2n(rng.normal(size=vt["emb"].shape).astype(np.float32))
    s, rows = run(a, (v, f, vt, ft))
    assert 0.35 < rows[0]["vf_1to2"] < 0.65, rows
    print("selftest ok: learns a shared latent for unseen people; random voices at chance")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--voice")
    ap.add_argument("--face")
    ap.add_argument("--voice-test")
    ap.add_argument("--face-test")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--per-epoch", type=int, default=20000, help="random triplets per epoch")
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    run(a)


if __name__ == "__main__":
    main()
