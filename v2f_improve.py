#!/usr/bin/env python3
import argparse, csv, json, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import voice2face as VF
import vox_data as V
import metrics as M

E = "data/VoxCeleb/emb"
GA = "results/face_gender_ga.json"
LAMS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]


def l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def build_data(a):
    W = f"{E}/ws_resnet293-LM" if a.enc == "r293" else E
    vtr = V.load_voice(",".join(f"{W}/voice_{s}.npz" for s in a.sets.split(",")))
    ftr = V.load_face(",".join(f"{E}/face_{s}" for s in ("dev", "extra", "extra2", "extra3")))
    vte, fte = V.load_voice(f"{W}/voice_test.npz"), V.load_face(f"{E}/face_test")
    meta = {r[0]: r[2] for r in csv.reader(open("data/VoxCeleb/vox1_meta.csv", encoding="utf-8"), delimiter="\t")
            if r and r[0].startswith("id")}
    if getattr(a, "test_voice", None):         # another TEST set instead of the 40 VoxCeleb1 test identities (e.g. VoxCeleb2 test)
        vte, fte = V.load_voice(a.test_voice), V.load_face(a.test_face)
        tm = {r[0].strip(): r[2].strip() for r in csv.reader(open(a.test_meta, encoding="utf-8")) if r and r[0].strip().startswith("id")}
        kv_, kf_ = np.isin(vte["spk"], list(tm)), np.isin(fte["spk"], list(tm))   # only identities listed in the test meta
        vte, fte = {k: v[kv_] for k, v in vte.items()}, {k: v[kf_] for k, v in fte.items()}
        assert not set(vte["spk"]) & set(vtr["spk"]), "test identities overlap the training identities"
        meta.update({s: tm[s] for s in set(vte["spk"]) if s in tm})
        print(f"test set replaced: {len(set(vte['spk']))} identities from {a.test_voice}", flush=True)
    if getattr(a, "extra_voice", None):        # additional TRAINING identities (VoxCeleb2, vox2_fetch.py); never in the test set
        xv, xf = V.load_voice(a.extra_voice), V.load_face(a.extra_face)
        xm = {r[0].strip(): r[2].strip() for r in csv.reader(open(a.extra_meta, encoding="utf-8")) if r and r[0].strip().startswith("id")}
        ok = sorted(set(xv["spk"]) & set(xf["spk"]) & set(xm))
        if a.extra_n:
            ok = list(np.random.default_rng(0).permutation(ok)[: a.extra_n])
        okset = set(ok); kv_, kf_ = np.isin(xv["spk"], ok), np.isin(xf["spk"], ok)
        vtr = {k: np.concatenate([vtr[k], xv[k][kv_]]) for k in ("spk", "yt", "utt", "emb")}
        ftr = {k: np.concatenate([ftr[k], xf[k][kf_]]) for k in ("spk", "emb")}
        meta.update({s: xm[s] for s in okset})
        print(f"extra training identities: {len(okset)}", flush=True)
    voice = {k: np.concatenate([vtr[k], vte[k]]) for k in ("spk", "yt", "utt", "emb")}
    face = {k: np.concatenate([ftr[k], fte[k]]) for k in ("spk", "emb")}
    ids = sorted(set(voice["spk"]) & set(face["spk"])); idx = {s: i for i, s in enumerate(ids)}
    vy = np.array([idx.get(s, -1) for s in voice["spk"]]); kv = vy >= 0
    fy = np.array([idx.get(s, -1) for s in face["spk"]]); kf = fy >= 0
    Xf, fy = face["emb"][kf], fy[kf]
    o = np.argsort(fy, kind="stable"); Xf, fy = Xf[o], fy[o]
    cent = np.zeros((len(ids), Xf.shape[1]), np.float32); np.add.at(cent, fy, Xf)
    te_names = set(vte["spk"])
    ga = None                                   # face gender from insightface genderage (face_gender.py), if computed
    if Path(GA).exists():
        j = json.load(open(GA)); ga = np.array([j[s][0] if s in j else np.nan for s in ids], np.float32)
    D = argparse.Namespace(ids=np.array(ids), Xv=voice["emb"][kv], vy=vy[kv], Xf=Xf, fy=fy, cent=l2n(cent),
                           fstart=np.searchsorted(fy, np.arange(len(ids))), fcnt=np.bincount(fy, minlength=len(ids)),
                           gbin=np.array([1.0 if meta.get(s) == "m" else 0.0 for s in ids], np.float32),
                           is_test=np.array([s in te_names for s in ids]), ga=ga)
    print(f"{a.enc} sets {a.sets}: {len(ids)} identities ({int(D.is_test.sum())} test), {len(D.Xv)} utterances, "
          f"{len(Xf)} face frames, voice dim {D.Xv.shape[1]}", flush=True)
    return D


def m12(sim, y, g):
    """1:2 over all (probe, other identity) pairs + split by gender + top-k + per-identity means (for the bootstrap)."""
    n = len(y); ar = np.arange(n)
    win = sim[ar, y][:, None] > sim
    other = np.ones_like(win, bool); other[ar, y] = False
    same = (g[y][:, None] == g[None, :]) & other; cross = (g[y][:, None] != g[None, :]) & other
    rank = (sim > sim[ar, y][:, None]).sum(1)
    r = {"vf": float(win[other].mean()), "same": float(win[same].mean()) if same.any() else np.nan,
         "cross": float(win[cross].mean()) if cross.any() else np.nan,
         "top1": float((rank == 0).mean()), "top5": float((rank < 5).mean()), "n": n, "gallery": sim.shape[1]}
    pid = {k: np.full(sim.shape[1], np.nan) for k in ("vf", "same", "cross")}
    for c in np.unique(y):
        rows = y == c
        for k, msk in (("vf", other), ("same", same), ("cross", cross)):
            if msk[rows].any():
                pid[k][c] = win[rows][msk[rows]].mean()
    r["pid"] = pid
    return r


def spk_mean(v, y):
    """mean of v over the rows of each speaker; returns (per-row values, per-speaker values, speaker labels)."""
    labs = np.unique(y)
    per = np.stack([v[y == c].mean(0) for c in labs])
    return per[np.searchsorted(labs, y)], per, labs


def mlp(din, dout, hidden, depth, p):
    import torch.nn as nn
    layers, d = [], din
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(p)]; d = hidden
    layers.append(nn.Linear(d, dout))
    return nn.Sequential(*layers)


def fit_two(Xv, yv, D, fit_idx, gen, c, seed, val_fn):
    """Two towers into a shared space. yv: class index (position in fit_idx) per utterance."""
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(seed); rs = np.random.default_rng(seed); g = torch.Generator().manual_seed(seed)
    S = len(fit_idx)
    fv, ff = mlp(Xv.shape[1], c.dim, c.hidden, c.depth, c.drop), mlp(D.Xf.shape[1], c.dim, c.hidden, c.depth, c.drop)
    C = nn.Parameter(torch.randn(S, c.dim) * 0.05); gh = nn.Linear(c.dim, 1)
    opt = torch.optim.AdamW(list(fv.parameters()) + list(ff.parameters()) + [C] + list(gh.parameters()), lr=c.lr, weight_decay=c.wd)
    XV, YV, XF, GC = torch.tensor(Xv), torch.tensor(yv), torch.tensor(D.Xf), torch.tensor(gen)
    st, cn = D.fstart[fit_idx], D.fcnt[fit_idx]
    bce = F.binary_cross_entropy_with_logits

    def predv(X):
        fv.eval()
        with torch.no_grad():
            return l2n(fv(torch.tensor(X)).numpy())

    def fmap(Xa):
        ff.eval()
        with torch.no_grad():
            return l2n(ff(torch.tensor(np.asarray(Xa, np.float32))).numpy())

    def galf(idxs):   # identity embedding = mean of the tower output over the identity's frames
        return l2n(np.stack([fmap(D.Xf[D.fstart[i]:D.fstart[i] + D.fcnt[i]]).mean(0) for i in idxs]))
    best, state, bad, ep = -1.0, None, 0, 0
    for ep in range(1, c.epochs + 1):
        fv.train(); ff.train()
        perm = torch.randperm(len(XV), generator=g)
        for b in range(0, len(XV), c.batch):
            i = perm[b:b + c.batch]; yb = YV[i]; ynp = yb.numpy()
            fi = torch.tensor(st[ynp] + (rs.random(len(ynp)) * cn[ynp]).astype(np.int64))
            ev, ef, Cn = F.normalize(fv(XV[i]), dim=1), F.normalize(ff(XF[fi]), dim=1), F.normalize(C, dim=1)
            loss = F.cross_entropy(ev @ Cn.T / c.tau, yb) + F.cross_entropy(ef @ Cn.T / c.tau, yb) \
                + c.gw * (bce(gh(ev).squeeze(1), GC[yb]) + bce(gh(ef).squeeze(1), GC[yb])) + c.cw * (1 - (ev * ef).sum(1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v = val_fn(predv, galf)
        if v > best + 1e-4:
            best, bad = v, 0
            state = [{k: t.clone() for k, t in m.state_dict().items()} for m in (fv, ff)]
        else:
            bad += 1
        if bad > c.patience:
            break
    fv.load_state_dict(state[0]); ff.load_state_dict(state[1])
    return predv, galf, fmap, ep


def train_eval(D, tr, te, seed, c, want_sims=False):
    """tr / te: boolean masks over identities. Returns per-variant metrics on te + what fusion_eval needs."""
    from sklearn.linear_model import LogisticRegression
    tr_idx = np.flatnonzero(tr); spk_tr = list(D.ids[tr_idx])
    rng = np.random.default_rng(seed)                      # same hold-out draw as voice2face.run_open
    hold = set(rng.choice(spk_tr, max(1, int(0.15 * len(spk_tr))), replace=False))
    ho = np.array([s in hold for s in D.ids]) & tr
    fit = tr & ~ho
    mv_fit, mv_ho, mv_te = fit[D.vy], ho[D.vy], te[D.vy]
    t0 = time.time()
    if c.model == "base":
        pos = np.full(len(D.ids), -1); pos[tr_idx] = np.arange(len(tr_idx))
        # same layer order as voice2face.build -> the defaults (512, 2, 0.2) give the identical initialisation
        VF.build = lambda din, dout, hidden=512, p=0.2: mlp(din, dout, c.hidden, c.depth, c.drop)
        hp = argparse.Namespace(lr=c.lr, wd=c.wd, batch=c.batch, tau=c.tau, cos_w=c.cw, epochs=c.epochs, patience=c.patience,
                                gender_w=c.gw, margin=0.0, margin_type="cos")
        net, curve = VF.fit(D.Xv[mv_fit], pos[D.vy[mv_fit]], D.cent[tr_idx], hp, seed, D.Xv[mv_ho], pos[D.vy[mv_ho]],
                            gen_cent=D.gbin[tr_idx])
        predv, galf, fmap, ep = (lambda X: VF.predict(net, X)), (lambda idxs: D.cent[idxs]), (lambda Xa: l2n(np.asarray(Xa, np.float32))), len(curve)
    else:
        fit_idx = np.flatnonzero(fit); posf = np.full(len(D.ids), -1); posf[fit_idx] = np.arange(len(fit_idx))
        ho_idx0 = np.flatnonzero(ho); lab0 = np.searchsorted(ho_idx0, D.vy[mv_ho])

        def val_fn(pv, gf):
            return m12(pv(D.Xv[mv_ho]) @ gf(ho_idx0).T, lab0, D.gbin[ho_idx0])["vf"]
        predv, galf, fmap, ep = fit_two(D.Xv[mv_fit], posf[D.vy[mv_fit]], D, fit_idx, D.gbin[fit_idx], c, seed, val_fn)
    # gender classifiers and the male-female face direction: training identities minus the hold-out only
    clf_v = LogisticRegression(max_iter=3000, class_weight="balanced").fit(D.Xv[mv_fit], D.gbin[D.vy[mv_fit]])
    fr = np.concatenate([D.fstart[i] + np.random.default_rng(i).permutation(D.fcnt[i])[:15] for i in np.flatnonzero(fit)])
    clf_f = LogisticRegression(max_iter=3000, class_weight="balanced").fit(D.Xf[fr], D.gbin[D.fy[fr]])
    fit_i = np.flatnonzero(fit)
    d = l2n((D.cent[fit_i[D.gbin[fit_i] > 0.5]].mean(0) - D.cent[fit_i[D.gbin[fit_i] < 0.5]].mean(0))[None])[0]

    def pack(mask_ids, mask_rows):
        idxs = np.flatnonzero(mask_ids); y = np.searchsorted(idxs, D.vy[mask_rows]); X = D.Xv[mask_rows]
        P = predv(X); G = galf(idxs)
        return argparse.Namespace(idxs=idxs, y=y, P=P, G=G, sim=P @ G.T, pv=clf_v.predict_proba(X)[:, 1],
                                  pf=clf_f.predict_proba(D.cent[idxs])[:, 1], g=D.gbin[idxs],
                                  pga=None if getattr(D, "ga", None) is None else np.where(np.isnan(D.ga[idxs]), 0.5, D.ga[idxs]))
    H, T = pack(ho, mv_ho), pack(te, mv_te)

    def sims(S, kind, level, par):
        pv = S.pv if level == "utt" else spk_mean(S.pv, S.y)[0]
        if kind == "cos":
            s = S.sim
        elif kind == "shift":
            s = l2n(S.P + par * (2 * pv[:, None] - 1) * d[None, :]) @ S.G.T
        else:
            s = S.sim + par * (2 * pv[:, None] - 1) * (2 * {"gate": S.pf, "gatega": S.pga, "gatemeta": S.g}[kind][None, :] - 1)
        if level == "avg":
            _, s, labs = spk_mean(s, S.y)
            return s, labs
        return s, S.y
    out, chosen, keep = {}, {}, {}
    kinds = ["cos", "gate"] + (["gatega"] if T.pga is not None else []) + ["gatemeta"] + (["shift"] if c.model == "base" else [])
    for kind in kinds:
        for level in ("utt", "spk", "avg"):
            if kind == "cos" and level == "spk":
                continue
            name = f"{kind}_{level}"
            if kind == "cos":
                par = 0.0
            else:
                grid = VF.BETAS if kind == "shift" else LAMS
                val = {p: m12(*sims(H, kind, level, p), H.g)["vf"] for p in grid}
                par = max(grid, key=lambda p: (round(val[p], 4), -p))
            s, y = sims(T, kind, level, par)
            out[name] = m12(s, y, T.g); chosen[name] = par
            if want_sims:
                keep[name] = (s, y)
    acc = {"voice_gender_utt": float(((T.pv > 0.5) == (T.g[T.y] > 0.5)).mean()),
           "voice_gender_spk": float(((spk_mean(T.pv, T.y)[1] > 0.5) == (T.g[np.unique(T.y)] > 0.5)).mean()),
           "face_gender_test_ids": float(((T.pf > 0.5) == (T.g > 0.5)).mean()),
           "face_gender_holdout_ids": float(((H.pf > 0.5) == (H.g > 0.5)).mean()),
           **({"face_gender_ga_test_ids": float(((T.pga > 0.5) == (T.g > 0.5)).mean())} if T.pga is not None else {}),
           "val_cos": m12(H.sim, H.y, H.g)["vf"], "val_same": m12(H.sim, H.y, H.g)["same"], "epochs": ep, "sec": time.time() - t0}
    return argparse.Namespace(out=out, chosen=chosen, acc=acc, T=T, H=H, sims=keep, predv=predv, fmap=fmap, clf_v=clf_v, clf_f=clf_f)


def load_fusion():
    import fusion as FU
    W = f"{E}/ws_resnet293-LM"
    ft = V.load_face(f"{E}/face_test")
    F_ = {"all": FU.utt_means(ft, np.ones(len(ft["spk"]), bool))}
    for n in ("lr12", "lr8"):
        fp = V.load_face(f"{E}/face_test_{n}"); F_[n] = FU.utt_means(fp, np.ones(len(fp["spk"]), bool))
    Vv = {}
    for n, f in (("full", "voice_test.npz"), ("1s", "voice_test_1s.npz")):
        v = V.load_voice(f"{W}/{f}"); Vv[n] = {(s, y, u): e for s, y, u, e in zip(v["spk"], v["yt"], v["utt"], v["emb"])}
    spks = sorted(set(ft["spk"]))
    return argparse.Namespace(F=F_, V=Vv, spks=spks, cls={s: i for i, s in enumerate(spks)})


def fusion_eval(R, lam, FS, seed):
    """Incomplete-data scenario with FACE-ONLY enrolment (1 utterance per person, clean face; the voice is not
    enrolled): probe = degraded face (+ voice). Voice->face gives a second score against the same face gallery.
    Same splits / enrolment draw / weight selection as fusion.py (weight of the face score chosen on val)."""
    import fusion as FU
    parts = V.load_parts("splits_test.csv", "B", seed)
    common = sorted(set(FS.F["all"]) & set(FS.V["full"]) & set(FS.V["1s"]))
    part = {k: parts.get((k[0], k[1]), "") for k in common}
    rng = np.random.default_rng(1000 + seed); by = defaultdict(list)
    for k in common:
        if part[k] == "train":
            by[k[0]].append(k)
    enrol = {s: by[s][rng.permutation(len(by[s]))[0]] for s in sorted(by)}
    G = l2n(np.stack([FS.F["all"][enrol[s]] for s in FS.spks]))
    Gx, pf = R.fmap(G), R.clf_f.predict_proba(G)[:, 1]
    rows = []
    for fn in ("lr8", "lr12"):
        for vn in ("full", "1s"):
            best = None
            for p in ("val", "test"):
                keys = [k for k in common if part[k] == p and k in FS.F[fn]]
                y = np.array([FS.cls[k[0]] for k in keys])
                sf = np.stack([FS.F[fn][k] for k in keys]) @ G.T
                Xv = np.stack([FS.V[vn][k] for k in keys])
                sx = R.predv(Xv) @ Gx.T + lam * (2 * R.clf_v.predict_proba(Xv)[:, 1][:, None] - 1) * (2 * pf[None, :] - 1)
                if p == "val":
                    cand = []
                    for w in np.round(np.linspace(0, 1, 21), 2):
                        r = FU.evaluate(w * FU.zn(sf) + (1 - w) * FU.zn(sx), y)
                        cand.append((-r["top1"], r["eer"], -w, w))     # ties -> more weight on the face
                    best = sorted(cand)[0][3]
                else:
                    for nm, sc in ((f"face_{fn}", sf), (f"v2f_{vn}", sx), (f"face_{fn}+v2f_{vn}", best * FU.zn(sf) + (1 - best) * FU.zn(sx))):
                        r = FU.evaluate(sc, y)
                        rows.append({"seed": seed, "scenario": nm, "w_face": best if "+" in nm else "", **r})
    return rows


def boot(v, B=10000, seed=0):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if not len(v):
        return [np.nan, np.nan, np.nan]
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return [float(v.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def ms(x):
    x = np.asarray(x, float)
    return f"{np.nanmean(x):.3f} ± {np.nanstd(x, ddof=1) if len(x) > 1 else 0:.3f}"


def run_std(D, c, a):
    tr, te = ~D.is_test, D.is_test
    FS = load_fusion() if a.fusion else None
    per, accs, chosen, frow, ens = defaultdict(list), [], defaultdict(list), [], defaultdict(list)
    for seed in a.seeds:
        R = train_eval(D, tr, te, seed, c, want_sims=True)
        for k, r in R.out.items():
            per[k].append(r); chosen[k].append(R.chosen[k]); ens[k].append(R.sims[k])
        accs.append(R.acc)
        print(f"seed {seed} ({R.acc['epochs']} ep, {R.acc['sec']:.0f} s): " + "  ".join(
            f"{k} {R.out[k]['vf']:.3f}/{R.out[k]['same']:.3f}/{R.out[k]['cross']:.3f}" for k in R.out if k.endswith("_utt") or k == "shift_spk"),
            flush=True)
        if FS is not None:
            try:
                fr = fusion_eval(R, R.chosen["gate_utt"], FS, seed); frow += fr
                print("   fusion: " + "; ".join(f"{r['scenario']} {r['top1']:.3f}" for r in fr), flush=True)
            except Exception as ex:       # the fusion add-on must not lose the main result of this stage
                import traceback
                print("   !! fusion failed:", ex); traceback.print_exc()
    summ = {}
    for k, rs in per.items():
        summ[k] = {m: ms([r[m] for r in rs]) for m in ("vf", "same", "cross", "top1", "top5")}
        summ[k]["param"] = ms(chosen[k])
        for m in ("vf", "same"):
            summ[k][f"ci_{m}"] = boot(np.nanmean(np.stack([r["pid"][m] for r in rs]), 0))
        e = m12(np.mean([x[0] for x in ens[k]], 0), ens[k][0][1], D.gbin[np.flatnonzero(te)])
        summ[k]["ensemble"] = {m: round(e[m], 4) for m in ("vf", "same", "cross", "top1", "top5")}
    acc = {k: ms([x[k] for x in accs]) for k in accs[0]}
    print("\nvariant: 1:2 all / same gender / cross gender / top1 / top5 | param | 95% CI of all, same (identity bootstrap) | 7-seed ensemble all/same/top1")
    for k, s in summ.items():
        print(f"{k:>13}: {s['vf']} / {s['same']} / {s['cross']} / {s['top1']} / {s['top5']} | {s['param']} | "
              f"[{s['ci_vf'][1]:.3f}; {s['ci_vf'][2]:.3f}] [{s['ci_same'][1]:.3f}; {s['ci_same'][2]:.3f}] | "
              f"{s['ensemble']['vf']:.3f}/{s['ensemble']['same']:.3f}/{s['ensemble']['top1']:.3f}")
    print("accuracies / val:", acc)
    res = {"config": vars(c), "sets": a.sets, "enc": a.enc, "summary": summ, "acc": acc}
    if frow:
        fs = {}
        for nm in dict.fromkeys(r["scenario"] for r in frow):
            rs = [r for r in frow if r["scenario"] == nm]
            fs[nm] = {"top1": ms([r["top1"] for r in rs]), "eer": ms([r["eer"] for r in rs]),
                      "w_face": ms([r["w_face"] for r in rs]) if "+" in nm else "", "top1_seeds": [round(r["top1"], 4) for r in rs]}
            print(f"{nm:>22}: top1 {fs[nm]['top1']}  EER {fs[nm]['eer']}  {('w_face ' + fs[nm]['w_face']) if '+' in nm else ''}")
        res["fusion"] = fs
    return res


def run_cv(D, c, a):
    n = len(D.ids); acc = defaultdict(lambda: defaultdict(lambda: [np.zeros(n), np.zeros(n)])); rows = []   # sum, count
    for rep in a.seeds:
        rng = np.random.default_rng(100 + rep); fold = np.empty(n, int)
        for gval in (0.0, 1.0):                                    # folds stratified by gender
            i = rng.permutation(np.flatnonzero(D.gbin == gval)); fold[i] = np.arange(len(i)) % a.folds
        for f in range(a.folds):
            te = fold == f
            R = train_eval(D, ~te, te, rep * 10 + f, c)
            for k, r in R.out.items():
                for m in ("vf", "same", "cross"):
                    ok = ~np.isnan(r["pid"][m])
                    acc[k][m][0][R.T.idxs[ok]] += r["pid"][m][ok]; acc[k][m][1][R.T.idxs[ok]] += 1
                rows.append({"rep": rep, "fold": f, "variant": k, **{m: r[m] for m in ("vf", "same", "cross", "top1", "top5", "gallery")}})
            print(f"rep {rep} fold {f} ({int(te.sum())} ids, {R.acc['epochs']} ep, {R.acc['sec']:.0f} s): " + "  ".join(
                f"{k} {R.out[k]['vf']:.3f}/{R.out[k]['same']:.3f}" for k in R.out if k.endswith("_utt") or k == "shift_spk"), flush=True)
    pid = {k: {m: np.where(v[1] > 0, v[0] / np.maximum(v[1], 1), np.nan) for m, v in d.items()} for k, d in acc.items()}
    summ = {}
    print(f"\n{a.folds}-fold CV over {n} identities; per-identity mean and 95% bootstrap CI: all pairs | same gender | cross gender; "
          "pair-weighted fold mean ± std of all / same")
    for k in pid:
        rs = [r for r in rows if r["variant"] == k]
        summ[k] = {m: boot(pid[k][m]) for m in ("vf", "same", "cross")}
        summ[k]["fold_vf"], summ[k]["fold_same"] = ms([r["vf"] for r in rs]), ms([r["same"] for r in rs])
        summ[k]["test40_vf"] = boot(pid[k]["vf"][D.is_test]); summ[k]["test40_same"] = boot(pid[k]["same"][D.is_test])
        s = summ[k]
        print(f"{k:>13}: " + " | ".join(f"{s[m][0]:.3f} [{s[m][1]:.3f}; {s[m][2]:.3f}]" for m in ("vf", "same", "cross"))
              + f" ; {s['fold_vf']} / {s['fold_same']}")
    return {"config": vars(c), "sets": a.sets, "enc": a.enc, "folds": a.folds, "reps": a.seeds, "summary": summ}


def run_hp(D, c, a):
    tr, te = ~D.is_test, D.is_test
    base = vars(c).copy()
    grid = {"base": [{}, {"wd": 1e-2}, {"wd": 1e-1}, {"drop": 0.5}, {"drop": 0.0}, {"hidden": 256}, {"hidden": 1024}, {"depth": 1}, {"depth": 0},
                     {"tau": 0.05}, {"tau": 0.2}, {"lr": 3e-4}, {"batch": 1024}, {"gw": 0.0}, {"gw": 2.0}, {"cw": 0.0}],
            "two": [{}, {"dim": 64}, {"dim": 256}, {"tau": 0.05}, {"tau": 0.2}, {"cw": 0.0}, {"cw": 3.0}, {"wd": 1e-2}, {"wd": 1e-1},
                    {"drop": 0.5}, {"hidden": 1024}, {"depth": 1}, {"depth": 0}, {"gw": 0.0}, {"gw": 2.0}, {"lr": 3e-4}]}[c.model]
    res = []
    for g in grid:
        cc = argparse.Namespace(**{**base, **g}); vals = defaultdict(list)
        for seed in a.seeds:
            R = train_eval(D, tr, te, seed, cc)
            vals["val_cos"].append(R.acc["val_cos"]); vals["val_same"].append(R.acc["val_same"]); vals["ep"].append(R.acc["epochs"])
            for k in ("cos_utt", "gate_utt"):
                vals[f"te_{k}"].append(R.out[k]["vf"]); vals[f"te_{k}_same"].append(R.out[k]["same"])
        row = {"change": json.dumps(g), **{k: float(np.mean(v)) for k, v in vals.items()}}
        res.append(row)
        print(f"{row['change']:>18}: HOLD-OUT cos all {row['val_cos']:.3f} same {row['val_same']:.3f} | test cos {row['te_cos_utt']:.3f}/"
              f"{row['te_cos_utt_same']:.3f} gate {row['te_gate_utt']:.3f}/{row['te_gate_utt_same']:.3f} | {row['ep']:.0f} ep", flush=True)
    res.sort(key=lambda r: -r["val_same"])
    print("\nranked by hold-out same-gender 1:2:"); [print(f"  {r['change']:>18} {r['val_same']:.3f} (all {r['val_cos']:.3f})") for r in res]
    return {"config": base, "sets": a.sets, "seeds": a.seeds, "rows": res}


def selftest():
    """Synthetic identities: a latent vector (first coordinate = gender) drives both the voice and the face embedding.
    Checks that every mode runs and that the learned mappings beat chance on unseen identities."""
    rng = np.random.default_rng(0); n, k, dv, df = 160, 6, 24, 48
    Z = rng.normal(size=(n, k)); gb = (rng.random(n) < 0.5).astype(np.float32); Z[:, 0] = (2 * gb - 1) * 2
    A, B = rng.normal(size=(k, dv)), rng.normal(size=(k, df))
    vy = np.repeat(np.arange(n), 20); fy = np.repeat(np.arange(n), 12)
    Xv = l2n(Z[vy] @ A + 0.8 * rng.normal(size=(len(vy), dv))).astype(np.float32)
    Xf = l2n(Z[fy] @ B + 0.8 * rng.normal(size=(len(fy), df))).astype(np.float32)
    cent = np.zeros((n, df), np.float32); np.add.at(cent, fy, Xf)
    D = argparse.Namespace(ids=np.array([f"id{i:05d}" for i in range(n)]), Xv=Xv, vy=vy, Xf=Xf, fy=fy, cent=l2n(cent),
                           fstart=np.searchsorted(fy, np.arange(n)), fcnt=np.bincount(fy, minlength=n), gbin=gb,
                           is_test=np.arange(n) >= n - 30)
    a = argparse.Namespace(seeds=[0, 1], folds=3, fusion=False, sets="synthetic", enc="synthetic")
    for model in ("base", "two"):
        c = argparse.Namespace(model=model, hidden=64, depth=2, dim=32, batch=128, epochs=40, patience=3, drop=0.2, lr=1e-3,
                               wd=1e-4, tau=0.1, cw=1.0, gw=0.5)
        r = run_std(D, c, a)
        v = float(r["summary"]["cos_utt"]["vf"].split()[0]); g = float(r["summary"]["gate_utt"]["vf"].split()[0])
        assert v > 0.6, (model, v)
        assert g >= v - 0.02, (model, v, g)
        json.dumps(r, default=float)
        a.seeds = [0]; r = run_cv(D, c, a); json.dumps(r, default=float); a.seeds = [0, 1]
        assert r["summary"]["cos_utt"]["vf"][0] > 0.6
    c.model = "base"; a.seeds = [0]
    r = run_hp(D, c, a); json.dumps(r, default=float)
    print("selftest ok")


def main():
    import sys
    if "--selftest" in sys.argv:
        import torch
        torch.set_num_threads(4)
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["std", "cv", "hp"], default="std")
    ap.add_argument("--model", choices=["base", "two"], default="base")
    ap.add_argument("--enc", choices=["r293", "ecapa"], default="r293")
    ap.add_argument("--sets", default="dev,extra,extra2,extra3")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fusion", action="store_true")
    ap.add_argument("--extra-voice", help="extra training voice npz (e.g. VoxCeleb2)"); ap.add_argument("--extra-face", help="extra training face dir")
    ap.add_argument("--extra-meta", help="csv: id, ..., gender (m/f) in column 3"); ap.add_argument("--extra-n", type=int, default=0, help="random subset of extra ids (0 = all)")
    ap.add_argument("--test-voice", help="voice npz of another test set"); ap.add_argument("--test-face", help="its face dir")
    ap.add_argument("--test-meta", help="csv: id, ..., gender (m/f) in column 3")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", required=True)
    for k, v in (("hidden", 512), ("depth", 2), ("dim", 128), ("batch", 256), ("epochs", 200), ("patience", None)):
        ap.add_argument(f"--{k}", type=int, default=v)
    for k, v in (("drop", 0.2), ("lr", 1e-3), ("wd", 1e-4), ("tau", 0.1), ("cw", 1.0), ("gw", 0.5)):
        ap.add_argument(f"--{k}", type=float, default=v)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    if a.patience is None:
        a.patience = 2 if a.model == "base" else 3
    c = argparse.Namespace(**{k: getattr(a, k) for k in ("model", "hidden", "depth", "dim", "batch", "epochs", "patience", "drop", "lr", "wd", "tau", "cw", "gw")})
    D = build_data(a)
    res = {"std": run_std, "cv": run_cv, "hp": run_hp}[a.mode](D, c, a)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(f"{a.out}_{a.mode}.json", "w"), indent=1, ensure_ascii=False, default=float)
    print("->", f"{a.out}_{a.mode}.json")


if __name__ == "__main__":
    main()
