#!/usr/bin/env python3
import argparse, json, time
from pathlib import Path
import numpy as np
import v2f_improve as VI
import vox_data as V

E = VI.E
OUT = Path("results/v2f_ext")
SEEDS = [0, 1, 2, 3, 4, 5, 6]
FOLDS = 5
KINDS = ("cos", "gate", "gatega")
CFG = dict(model="two", hidden=512, depth=2, dim=128, batch=256, epochs=200, patience=3, drop=0.2, lr=1e-3, wd=1e-4,
           tau=0.2, cw=1.0, gw=0.5)


def vdir(enc):
    return f"{E}/ws_resnet293-LM" if enc == "r293" else E


def data(enc):
    a = argparse.Namespace(enc=enc, sets="dev,extra,extra2,extra3", test_voice=None, extra_voice=None)
    D = VI.build_data(a)
    # row keys of D.Xv (same filtering as build_data) -> utterances can be aligned across encoders
    W = vdir(enc)
    v = [V.load_voice(f"{W}/voice_{s}.npz") for s in ("dev", "extra", "extra2", "extra3", "test")]
    keys = np.array([f"{s}/{y}/{u}" for d in v for s, y, u in zip(d["spk"], d["yt"], d["utt"])])
    spk = np.concatenate([d["spk"] for d in v])
    keys = keys[np.isin(spk, D.ids)]
    assert len(keys) == len(D.Xv), (len(keys), len(D.Xv))
    assert (spk[np.isin(spk, D.ids)] == D.ids[D.vy]).all(), "row order differs from build_data"
    D.keys = keys
    D.mu_train = D.Xv[~D.is_test[D.vy]].mean(0)
    # real people (phone videos, Ukrainian): voice per recording at full / 2 s / 1 s, face centroid
    pf = Path(f"results/own_{'resnet293-LM' if enc == 'r293' else 'ecapa'}_emb.npz")
    if not pf.exists():          # optional: own recordings (own_eval.py); VoxCeleb parts run without them
        D.people = None
        return D
    G = np.load(pf, allow_pickle=True)["data"].item()
    recs = [k for k in sorted(G) if not k[0].startswith("id")]
    D.people = sorted({p for p, _ in recs}); D.recs = np.array([f"{p}/{v}" for p, v in recs])
    D.pface = VI.l2n(np.stack([np.mean([G[k]["face_clean"] for k in recs if k[0] == p], 0) for p in D.people]))
    D.pvox = {n: VI.l2n(np.stack([G[k][f"voice_{n}"] for k in recs]).astype(np.float32)) for n in ("full", "2s", "1s")}
    D.prow = np.array([D.people.index(p) for p, _ in recs])
    return D


def people_scores(R, D, idxs):
    """real people: gallery = their face centroids + the test identities; probes with and without the domain shift
    x -> l2n(x - mean(other people's voices, full length) + mean(training voices)) (leave-one-person-out)."""
    Gt = VI.l2n(np.stack([R.fmap(D.Xf[D.fstart[i]:D.fstart[i] + D.fcnt[i]]).mean(0) for i in idxs]))
    Gal = np.vstack([R.fmap(D.pface), Gt])
    pf = np.concatenate([R.clf_f.predict_proba(D.pface)[:, 1], R.clf_f.predict_proba(D.cent[idxs])[:, 1]])
    out = {}
    for n, X in D.pvox.items():
        for sh in ("raw", "dom"):
            if sh == "dom":
                X = VI.l2n(np.stack([x - D.pvox["full"][D.prow != D.prow[i]].mean(0) + D.mu_train for i, x in enumerate(D.pvox[n])]))
            S = R.predv(X) @ Gal.T; pv = R.clf_v.predict_proba(X)[:, 1]
            out[f"people__{n}__{sh}__cos"] = S
            out[f"people__{n}__{sh}__gate"] = S + R.chosen["gate_utt"] * (2 * pv[:, None] - 1) * (2 * pf[None, :] - 1)
            out[f"people__{n}__{sh}__pmale"] = pv
    return out


def scores(R, D, idxs, X, y):
    """score matrices of all variants for probes X (labels y = position in idxs), the chosen lambdas of R."""
    G = VI.l2n(np.stack([R.fmap(D.Xf[D.fstart[i]:D.fstart[i] + D.fcnt[i]]).mean(0) for i in idxs]))
    P = R.predv(X); S = P @ G.T
    pv = R.clf_v.predict_proba(X)[:, 1]; pvs = VI.spk_mean(pv, y)[0]
    pf = R.clf_f.predict_proba(D.cent[idxs])[:, 1]
    pga = np.where(np.isnan(D.ga[idxs]), 0.5, D.ga[idxs]) if D.ga is not None else None
    out = {}
    for kind in KINDS:
        if kind == "cos":
            s_utt = s_spk = S
        else:
            fg = pf if kind == "gate" else pga
            if fg is None:
                continue
            s_utt = S + R.chosen[f"{kind}_utt"] * (2 * pv[:, None] - 1) * (2 * fg[None, :] - 1)
            s_spk = S + R.chosen[f"{kind}_avg"] * (2 * pvs[:, None] - 1) * (2 * fg[None, :] - 1)
        out[f"{kind}_utt"] = s_utt.astype(np.float16)
        out[f"{kind}_avg"] = VI.spk_mean(s_spk, y)[1].astype(np.float32)
    return out


def train(a):
    import torch
    torch.set_num_threads(a.threads)
    D = data(a.enc); c = argparse.Namespace(**CFG)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.mode == "std":
        plan = [(0, ~D.is_test, D.is_test, s, s) for s in SEEDS]
    else:   # same fold assignment for both encoders: built from identity names + gender, not from row order
        rng = np.random.default_rng(100); fold = np.empty(len(D.ids), int)
        for gval in (0.0, 1.0):
            i = np.flatnonzero(D.gbin == gval); i = i[np.argsort(D.ids[i])]; i = rng.permutation(i); fold[i] = np.arange(len(i)) % FOLDS
        plan = [(f, fold != f, fold == f, s * 10 + f, s) for f in range(FOLDS) for s in SEEDS]   # s = 0 -> seed f, as rep 0 of v2f_improve --mode cv
    short = {}
    if a.mode == "std":
        for n in ("2s", "1s"):
            v = V.load_voice(f"{vdir(a.enc)}/voice_test_{n}.npz")
            short[n] = (np.array([f"{s}/{y}/{u}" for s, y, u in zip(v["spk"], v["yt"], v["utt"])]), v["spk"], VI.l2n(v["emb"].astype(np.float32)))
    for f, tr, te, tseed, s in plan:
        fn = OUT / f"{a.mode}_{a.enc}_f{f}_s{s}.npz"
        if fn.exists():
            continue
        t0 = time.time(); R = VI.train_eval(D, tr, te, tseed, c)
        idxs = np.flatnonzero(te); ids = D.ids[idxs]
        rows = te[D.vy]; y = np.searchsorted(idxs, D.vy[rows])
        sv = {"full": (D.keys[rows], y, scores(R, D, idxs, D.Xv[rows], y))}
        for n, (k, spk, X) in short.items():
            m = np.isin(spk, ids); yy = np.searchsorted(ids, spk[m]); assert (ids[yy] == spk[m]).all()
            sv[n] = (k[m], yy, scores(R, D, idxs, X[m], yy))
        pack = {"ids": ids, "gbin": D.gbin[idxs], "chosen": json.dumps(R.chosen), "acc": json.dumps(R.acc)}
        if a.mode == "std" and D.people is not None:
            pack.update(people_scores(R, D, idxs)); pack["people_recs"] = D.recs; pack["people_row"] = D.prow
        for n, (k, yy, sc) in sv.items():
            pack[f"{n}__keys"] = k; pack[f"{n}__y"] = yy
            for v_, m_ in sc.items():
                pack[f"{n}__{v_}"] = m_
        tmp = fn.with_suffix(".tmp.npz"); np.savez(tmp, **pack); tmp.replace(fn)
        r = VI.m12(sc_ := sv["full"][2]["gatega_utt"].astype(np.float32), sv["full"][1], D.gbin[idxs])
        print(f"{fn.name}: {R.acc['epochs']} ep {time.time() - t0:.0f} s; gatega_utt {r['vf']:.3f}/{r['same']:.3f}", flush=True)
    print("TRAIN_DONE", a.mode, a.enc, flush=True)


def load(mode, enc, f, s):
    z = np.load(OUT / f"{mode}_{enc}_f{f}_s{s}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def ens(models, probe, var):
    """average the score matrices of several models (rows aligned by key for _utt, by identity for _avg)."""
    ids = models[0]["ids"]
    for m in models:
        assert (m["ids"] == ids).all()
    if var.endswith("_avg"):
        return np.mean([m[f"{probe}__{var}"] for m in models], 0), np.arange(len(ids)), models[0]["gbin"]
    common = set(models[0][f"{probe}__keys"])
    for m in models[1:]:
        common &= set(m[f"{probe}__keys"])
    ref = models[0]; keep = np.isin(ref[f"{probe}__keys"], list(common)); order = ref[f"{probe}__keys"][keep]
    acc = None
    for m in models:
        pos = {k: i for i, k in enumerate(m[f"{probe}__keys"])}; sel = [pos[k] for k in order]
        x = m[f"{probe}__{var}"][sel].astype(np.float32); acc = x if acc is None else acc + x
    return acc / len(models), ref[f"{probe}__y"][keep], ref["gbin"]


def report(a):
    encs = [e for e in ("r293", "ecapa") if (OUT / f"std_{e}_f0_s0.npz").exists()]
    res = {}
    VARS = ["gatega_utt", "gatega_avg", "gate_utt", "gate_avg", "cos_utt", "cos_avg"]
    for mode in ("std", "cv"):
        folds = [0] if mode == "std" else list(range(FOLDS))
        have = {e: all((OUT / f"{mode}_{e}_f{f}_s{s}.npz").exists() for f in folds for s in SEEDS) for e in encs}
        combos = [(f"{e}, 1 model (mean over 7)", [e], "single") for e in encs if have[e]] + \
                 [(f"{e}, ensemble of 7", [e], "ens") for e in encs if have[e]]
        if all(have.get(e) for e in ("r293", "ecapa")):
            combos.append(("r293 + ecapa, ensemble of 14", ["r293", "ecapa"], "ens"))
        probes = ["full", "2s", "1s"] if mode == "std" else ["full"]
        for probe in probes:
            for var in VARS:
                for name, es, how in combos:
                    if how == "single":
                        vals = []
                        for s in SEEDS:
                            pid = {k: [] for k in ("vf", "same")}
                            for f in folds:
                                m = load(mode, es[0], f, s); S, y, g = ens([m], probe, var); r = VI.m12(S, y, g)
                                for k in pid: pid[k].append(r["pid"][k])
                            vals.append({k: float(np.nanmean(np.concatenate(v))) for k, v in pid.items()})
                        out = {k: [float(np.mean([v[k] for v in vals])), float(np.std([v[k] for v in vals], ddof=1))] for k in ("vf", "same")}
                    else:
                        pid = {k: [] for k in ("vf", "same")}; top = []
                        for f in folds:
                            S, y, g = ens([load(mode, e, f, s) for e in es for s in SEEDS], probe, var); r = VI.m12(S, y, g)
                            for k in pid: pid[k].append(r["pid"][k])
                            top.append(r["top1"])
                        out = {k: VI.boot(np.concatenate(v)) for k, v in pid.items()}; out["top1"] = float(np.mean(top))
                    res[f"{mode}|{probe}|{var}|{name}"] = out
                    fmt = lambda v: f"{v[0]:.3f} ± {v[1]:.3f}" if len(v) == 2 else f"{v[0]:.3f} [{v[1]:.3f}; {v[2]:.3f}]"
                    print(f"{mode:3s} {probe:4s} {var:11s} {name:32s} all {fmt(out['vf'])}  same {fmt(out['same'])}", flush=True)
    # real people (std models only)
    if "people_row" not in load("std", encs[0], 0, SEEDS[0]):
        combos = []
    else:
        combos = [(f"{e}, ensemble of 7", [e]) for e in encs] + ([("r293 + ecapa, ensemble of 14", ["r293", "ecapa"])] if len(encs) == 2 else [])
    for probe in ("full", "2s", "1s"):
        for sh in ("raw", "dom"):
            for kind in ("cos", "gate"):
                for name, es in combos:
                    ms_ = [load("std", e, 0, s) for e in es for s in SEEDS]
                    S = np.mean([m[f"people__{probe}__{sh}__{kind}"] for m in ms_], 0); row = ms_[0]["people_row"]
                    recs = ms_[0]["people_recs"]; npl = int(row.max()) + 1
                    per = []
                    for i, o in enumerate(row):
                        per.append(dict(rec=str(recs[i]), rank=int(1 + (S[i] > S[i, o]).sum()), gallery=S.shape[1],
                                        pair=float(np.mean([S[i, o] > S[i, q] for q in range(npl) if q != o]))))
                    out = dict(pair_mean=float(np.mean([r["pair"] for r in per])), rank_median=float(np.median([r["rank"] for r in per])), recs=per)
                    res[f"people|{probe}|{sh}|{kind}|{name}"] = out
                    print(f"people {probe:4s} {sh:3s} {kind:4s} {name:32s} 1:2 vs other real {out['pair_mean']:.3f}  rank median {out['rank_median']:.0f}/{S.shape[1]}  "
                          + " ".join(f"{r['rec'].split('/')[0]}:{r['rank']}" for r in per), flush=True)
    json.dump(res, open(OUT / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "report"])
    ap.add_argument("--mode", choices=["std", "cv"], default="std"); ap.add_argument("--enc", choices=["r293", "ecapa"], default="r293")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    (train if a.stage == "train" else report)(a)
