#!/usr/bin/env python3
import argparse, json
from pathlib import Path
import numpy as np
import v2f_improve as I

FIT = "data/VoxCeleb/flame/fit"
LAM = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]; MU = [0.0, 0.25, 0.5, 1.0, 2.0]


def zrow(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


def run_split(D, AM, tr, te, seed, c, ctx=False):
    from sklearn.linear_model import RidgeCV
    R = I.train_eval(D, tr, te, seed, c)
    tr_idx = np.flatnonzero(tr); rng = np.random.default_rng(seed)                 # the same hold-out draw as train_eval
    hold = set(rng.choice(list(D.ids[tr_idx]), max(1, int(0.15 * len(tr_idx))), replace=False))
    ho = np.array([s in hold for s in D.ids]) & tr; fit = tr & ~ho
    vm = np.zeros((len(D.ids), D.Xv.shape[1]), np.float32); np.add.at(vm, D.vy, D.Xv); vm = I.l2n(vm)
    fi = np.flatnonzero(fit); mx, sx = vm[fi].mean(0), vm[fi].std(0) + 1e-9; my, sy = AM[fi].mean(0), AM[fi].std(0) + 1e-9
    reg = RidgeCV(alphas=np.array([10.0, 100.0, 1000.0, 10000.0])).fit((vm[fi] - mx) / sx, (AM[fi] - my) / sy)
    out = {}
    def parts(S):
        _, s2, labs = I.spk_mean(S.sim, S.y); pv = I.spk_mean(S.pv, S.y)[1]
        ids = S.idxs; probe = ids[labs]
        sg = (2 * pv[:, None] - 1) * (2 * S.pga[None, :] - 1)
        P = reg.predict((vm[probe] - mx) / sx); Tm = (AM[ids] - my) / sy
        s3 = -((P[:, None, :] - Tm[None, :, :]) ** 2).mean(-1)
        return zrow(s2), sg, zrow(s3), labs, S.g
    h2, hg, h3, hl, hgen = parts(R.H); t2, tg, t3, tl, tgen = parts(R.T)
    def pick(pairs, f):
        best = max(pairs, key=lambda p: (round(I.m12(f(h2, hg, h3, *p), hl, hgen)["vf"], 4), -p[0], -p[1]))
        return best
    variants = {"2D": ((0.0, 0.0), lambda a, g, b, lam, mu: a), "3D": ((0.0, 0.0), lambda a, g, b, lam, mu: b),
                "2D+gender": (None, lambda a, g, b, lam, mu: a + lam * g), "3D+gender": (None, lambda a, g, b, lam, mu: b + lam * g),
                "2D+3D": (None, lambda a, g, b, lam, mu: a + mu * b), "2D+3D+gender": (None, lambda a, g, b, lam, mu: a + lam * g + mu * b)}
    for nm, (fixed, f) in variants.items():
        if fixed is None:
            grid = [(l, m) for l in (LAM if "gender" in nm else [0.0]) for m in (MU if nm.startswith("2D+3D") else [0.0])]
            fixed = pick(grid, f)
        r = I.m12(f(t2, tg, t3, *fixed), tl, tgen); r["lam"], r["mu"] = fixed
        out[nm] = r
    if ctx:
        return out, argparse.Namespace(R=R, reg=reg, mx=mx, sx=sx, my=my, sy=sy, vm=vm, fit=fit, params={n: (r["lam"], r["mu"]) for n, r in out.items()})
    return out


def summarise(rs, cv):
    summ = {}
    for nm in rs[0]:
        s = {k: I.ms([r[nm][k] for r in rs]) for k in ("vf", "same", "cross", "top1", "top5")}
        s["lam"] = I.ms([r[nm]["lam"] for r in rs]); s["mu"] = I.ms([r[nm]["mu"] for r in rs])
        if cv:    # every identity is a probe once: per-identity means over the folds -> bootstrap CI
            for k in ("vf", "same"):
                v = np.nanmean(np.stack([r[nm]["pid"][k] for r in rs]), 0); s[f"ci_{k}"] = I.boot(v[~np.isnan(v)])
        summ[nm] = s
        print(f"{nm:>14}: 1:2 all {s['vf']} same {s['same']} cross {s['cross']} | top1 {s['top1']} top5 {s['top5']} | lam {s['lam']} mu {s['mu']}"
              + (f" | CI all [{s['ci_vf'][1]:.3f}; {s['ci_vf'][2]:.3f}] same [{s['ci_same'][1]:.3f}; {s['ci_same'][2]:.3f}]" if cv else ""), flush=True)
    return summ


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/combo"); ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--tau", type=float, default=0.2); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
    ap.add_argument("--modes", default="cv,std"); a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    D = I.build_data(argparse.Namespace(enc="r293", sets="dev,extra,extra2,extra3"))
    c = argparse.Namespace(model="two", hidden=512, depth=2, dim=128, batch=256, epochs=200, patience=3, drop=0.2, lr=1e-3, wd=1e-4, tau=a.tau, cw=1.0, gw=0.5)
    AM = np.full((len(D.ids), 18), np.nan, np.float32)
    for i, s in enumerate(D.ids):
        f = Path(FIT) / f"{s}.npz"
        if f.exists():
            z = np.load(f)
            if float(z["rms"]) <= 0.035:
                AM[i] = z["ams"]
    keep = ~np.isnan(AM[:, 0]); AM = np.nan_to_num(AM)
    print(f"{int(keep.sum())} identities with a FLAME fit ({int((keep & D.is_test).sum())} test)", flush=True)
    res = {"tau": a.tau, "n": int(keep.sum())}
    if "cv" in a.modes:
        rng = np.random.default_rng(0); idx = rng.permutation(np.flatnonzero(keep)); rs = []
        for k in range(5):
            te = np.zeros(len(D.ids), bool); te[idx[k::5]] = True
            rs.append(run_split(D, AM, keep & ~te, te, 0, c)); print(f"fold {k}: " + "  ".join(f"{n} {r['vf']:.3f}/{r['same']:.3f}" for n, r in rs[-1].items()), flush=True)
        # pid arrays of the folds have different gallery sizes -> place them into full-size arrays
        for k, r in enumerate(rs):
            te_idx = np.sort(idx[k::5])
            for nm in r:
                for kk in ("vf", "same", "cross"):
                    full = np.full(len(D.ids), np.nan); full[te_idx] = r[nm]["pid"][kk]; r[nm]["pid"][kk] = full
        print("\n5-fold CV:"); res["cv"] = summarise(rs, True)
    if "std" in a.modes:
        rs = []
        for sd in a.seeds:
            rs.append(run_split(D, AM, keep & ~D.is_test, keep & D.is_test, sd, c)); print(f"seed {sd}: " + "  ".join(f"{n} {r['vf']:.3f}/{r['same']:.3f}" for n, r in rs[-1].items()), flush=True)
        print("\n40 test identities:"); res["std"] = summarise(rs, False)
    json.dump(res, open(f"{a.out}.json", "w"), indent=1, ensure_ascii=False, default=float)
    print("->", f"{a.out}.json")


if __name__ == "__main__":
    main()
