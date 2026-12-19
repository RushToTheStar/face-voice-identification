#!/usr/bin/env python3
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import metrics as M
import vox_data as V


# ------------------------------------------------------------------ model
def build(D, C, head, s=30.0, m=None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.adapt = nn.Linear(D, D)
            nn.init.eye_(self.adapt.weight)
            nn.init.zeros_(self.adapt.bias)
            self.W = nn.Parameter(torch.randn(C, D) * 0.01)
            self.s, self.m = s, (m if m is not None else (0.5 if head == "arcface" else 0.35))

        def embed(self, x):
            return F.normalize(self.adapt(x), dim=1)

        def cos(self, x):
            return self.embed(x) @ F.normalize(self.W, dim=1).T

        def loss(self, x, y):
            c = self.cos(x).clamp(-1 + 1e-7, 1 - 1e-7)
            onehot = F.one_hot(y, c.shape[1]).bool()
            if head == "arcface":
                th = torch.acos(c)
                tgt = torch.cos(th + self.m)
            else:  # cosface
                tgt = c - self.m
            logits = self.s * torch.where(onehot, tgt, c)
            return F.cross_entropy(logits, y)
    return Net()


def train(Xtr, ytr, Xva, yva, C, a, seed):
    import torch
    torch.manual_seed(seed)
    net = build(Xtr.shape[1], C, a.head)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    Xv, yv = (torch.tensor(Xva), torch.tensor(yva)) if Xva is not None and len(Xva) else (None, None)
    g = torch.Generator().manual_seed(seed)
    curve, best, best_state, bad = [], np.inf, None, 0
    for ep in range(1, a.epochs + 1):
        net.train()
        perm = torch.randperm(len(Xt), generator=g)
        tl = []
        for b in range(0, len(Xt), a.batch):
            i = perm[b:b + a.batch]
            loss = net.loss(Xt[i], yt[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl.append(loss.item() * len(i))
        row = {"epoch": ep, "train_loss": sum(tl) / len(Xt)}
        if Xv is not None:
            net.eval()
            with torch.no_grad():
                row["val_loss"] = net.loss(Xv, yv).item()
                row["val_top1"] = M.topk(net.cos(Xv).numpy(), yva, 1)
            if row["val_loss"] < best - 1e-4:
                best, bad = row["val_loss"], 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
        curve.append(row)
        if Xv is not None and not a.no_early_stop and bad > a.patience:
            break
    if best_state is not None and not a.no_early_stop:
        net.load_state_dict(best_state)
    net.eval()
    return net, curve


# ------------------------------------------------------------------ evaluation
def centroids(E, y, C):
    return V._l2n(np.stack([E[y == c].mean(0) for c in range(C)]))


def evaluate(Etr, ytr, Ete, yte, C, scores=None):
    """scores: probe x class (classifier); default = cosine to train centroids."""
    cen = centroids(Etr, ytr, C)
    sim = M.cosine(Ete, cen)
    sc = sim if scores is None else scores
    ge, im = M.pair_scores(sim, yte, np.arange(C))
    return {"top1": M.topk(sc, yte, 1), "top5": M.topk(sc, yte, 5), "eer": M.eer(ge, im)[0], "auc": M.auc(ge, im),
            "n_test": len(yte)}, sc


def yaw_table(sc, yte, yaw):
    rows = []
    hit = np.argmax(sc, 1) == yte
    bins = np.array([M.yaw_bin(v) if np.isfinite(v) else "" for v in yaw])
    for _, _, name in M.YAW_BINS:
        m = bins == name
        rows.append({"bin": name, "n": int(m.sum()), "top1": float(hit[m].mean()) if m.any() else np.nan})
    return rows


def load(a):
    if a.modality == "face":
        d = V.load_face(a.face, a.min_id_sim)
        if a.unit == "utt":
            d = V.by_utt(d)
    else:
        d = V.load_voice(a.voice)
    return d


def run(a, data=None):
    import torch
    torch.set_num_threads(a.threads)
    data = data if data is not None else load(a)
    classes = sorted(set(data["spk"]))
    C = len(classes)
    y_all = np.array([classes.index(s) for s in data["spk"]])
    with open(a.splits, newline="") as f:
        seeds = sorted({int(r["seed"]) for r in csv.DictReader(f) if r["scheme"] == a.scheme})
    seed_rows, yaw_rows, curves = [], [], []
    for seed in seeds:
        part = V.assign(data, V.load_parts(a.splits, a.scheme, seed))
        tr, va, te = part == "train", part == "val", part == "test"
        X = data["emb"].astype(np.float32)
        r0, sc0 = evaluate(X[tr], y_all[tr], X[te], y_all[te], C)
        seed_rows.append({"seed": seed, "method": "pretrained_centroid", **r0})
        net, curve = train(X[tr], y_all[tr], X[va] if va.any() else None, y_all[va] if va.any() else None, C, a, seed)
        curves += [{"seed": seed, **c} for c in curve]
        with torch.no_grad():
            Etr = net.embed(torch.tensor(X[tr])).numpy()
            Ete = net.embed(torch.tensor(X[te])).numpy()
            logits = net.cos(torch.tensor(X[te])).numpy()
        r1, sc1 = evaluate(Etr, y_all[tr], Ete, y_all[te], C, scores=logits)
        seed_rows.append({"seed": seed, "method": f"finetuned_{a.head}", "epochs": len(curve), **r1})
        if "yaw" in data:
            for meth, sc in (("pretrained_centroid", sc0), (f"finetuned_{a.head}", sc1)):
                yaw_rows += [{"seed": seed, "method": meth, **r} for r in yaw_table(sc, y_all[te], data["yaw"][te])]
        print(f"seed {seed}: n train/val/test {tr.sum()}/{va.sum()}/{te.sum()}; pretrained top1 {r0['top1']:.3f} "
              f"eer {r0['eer']:.3f} | finetuned top1 {r1['top1']:.3f} eer {r1['eer']:.3f} ({len(curve)} ep)", flush=True)
    summ = []
    for meth in dict.fromkeys(r["method"] for r in seed_rows):
        rs = [r for r in seed_rows if r["method"] == meth]
        summ.append({"method": meth, "n_seeds": len(rs),
                     **{k: M.mean_std([r[k] for r in rs]) for k in ("top1", "top5", "eer", "auc")}})
    yaw_summ = []
    for (meth, b), rs in _group(yaw_rows, ("method", "bin")).items():
        v = [r["top1"] for r in rs if np.isfinite(r["top1"])]
        yaw_summ.append({"method": meth, "bin": b, "n_mean": round(float(np.mean([r["n"] for r in rs]))),
                         "top1": M.mean_std(v) if v else "n/a"})
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        _write(f"{a.out}_seeds.csv", seed_rows)
        _write(f"{a.out}_summary.csv", summ)
        _write(f"{a.out}_curves.csv", curves)
        if yaw_summ:
            _write(f"{a.out}_yaw.csv", yaw_summ)
    for s in summ:
        print(f"{s['method']:>22}: top1 {s['top1']}  top5 {s['top5']}  EER {s['eer']}  AUC {s['auc']}")
    for s in yaw_summ:
        print(f"{s['method']:>22} |yaw| {s['bin']:>5}: top1 {s['top1']} (n~{s['n_mean']:.0f})")
    return summ, seed_rows


def _group(rows, keys):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def _write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def selftest():
    import tempfile

    import splits as S
    rng = np.random.default_rng(0)
    C, D = 8, 64
    cent = rng.normal(size=(C, D))
    vid_off = {}
    rows = {"spk": [], "yt": [], "utt": [], "emb": [], "yaw": []}
    utt = []
    for c in range(C):
        for v in range(5):
            vid_off[(c, v)] = rng.normal(size=D) * 1.5  # session effect: makes video-level split matter
            for u in range(6):
                rows["spk"].append(f"id{c}")
                rows["yt"].append(f"v{c}_{v}")
                rows["utt"].append(f"{u:05d}")
                rows["emb"].append(cent[c] + vid_off[(c, v)] + 2.5 * rng.normal(size=D))
                rows["yaw"].append(rng.uniform(-60, 60))
                utt.append({"spk": f"id{c}", "yt": f"v{c}_{v}", "utt": f"{u:05d}"})
    data = {k: np.array(v) for k, v in rows.items()}
    data["emb"] = V._l2n(data["emb"].astype(np.float32))
    with tempfile.TemporaryDirectory() as d:
        sp, _ = S.make_splits(utt, [0, 1, 2])
        with open(f"{d}/s.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["scheme", "seed", "spk", "yt", "part", "n_utt"])
            w.writeheader()
            w.writerows(sp)
        a = argparse.Namespace(splits=f"{d}/s.csv", scheme="B", head="arcface", lr=1e-2, wd=1e-4, epochs=60,
                               batch=64, patience=2, no_early_stop=False, threads=2, out=f"{d}/r")
        summ, seed_rows = run(a, data)
        for k in ("seeds", "summary", "curves", "yaw"):
            assert Path(f"{d}/r_{k}.csv").exists()
        t = {r["method"]: r for r in seed_rows if r["seed"] == 0}
        assert t["pretrained_centroid"]["top1"] > 2 / C  # far above chance
        assert all(r["epochs"] < 60 for r in seed_rows if "epochs" in r)  # early stopping triggers
        a.head = "cosface"
        a.out = None
        run(a, data)
    print("selftest ok: video-level splits, ArcFace/CosFace heads train, early stopping, yaw bins, outputs written")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--modality", choices=["face", "voice"])
    ap.add_argument("--face", help="face_embed.py output dir")
    ap.add_argument("--voice", help="voice_embed.py npz")
    ap.add_argument("--unit", choices=["frame", "utt"], default="frame", help="face: score frames or utterance means")
    ap.add_argument("--min-id-sim", type=float, default=0.3)
    ap.add_argument("--splits", default="splits.csv")
    ap.add_argument("--scheme", default="B", choices=["A", "B"])
    ap.add_argument("--head", default="arcface", choices=["arcface", "cosface"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--no-early-stop", action="store_true", help="full --epochs (for 10/20/200-epoch curves)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    run(a)


if __name__ == "__main__":
    main()
