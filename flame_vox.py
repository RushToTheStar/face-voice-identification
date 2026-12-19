#!/usr/bin/env python3
import argparse, csv, json, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

V = "data/VoxCeleb"; OUT = f"{V}/flame"; FL = "data/flame"
SETS = ["dev", "extra", "extra2", "extra3", "test"]


def id_list():
    ids = {}
    for st in SETS:
        for f in sorted(Path(f"{V}/emb/face_{st}").glob("*.npz")):
            ids.setdefault(f.stem, []).append((st, f))
    return ids


# ------------------------------------------------------------------ lmk
def _lmk_one(job):
    spk, parts, a = job
    out = Path(OUT) / "lmk" / f"{spk}.npz"
    if out.exists():
        return spk, -1
    import cv2
    import face_stage as FS
    global _LM
    if "_LM" not in globals():
        _LM = FS.make_landmarker(f"{FL}/face_landmarker.task")
    cand = defaultdict(list)
    for st, f in parts:
        z = np.load(f)
        ok = z["ok"] & (np.nan_to_num(z["id_sim"], nan=-1) >= 0.5) & (np.abs(np.nan_to_num(z["yaw"], nan=99)) <= 25) & (z["face_px"] >= 70)
        for i in np.flatnonzero(ok):
            cand[str(z["yt"][i])].append((abs(float(z["yaw"][i])), st, str(z["frame_file"][i]), z["bbox"][i]))
    vids = sorted(cand, key=lambda v: -len(cand[v]))[:a.videos]
    L, meta = [], []
    for v in vids:
        for _, st, ff, bb in sorted(cand[v], key=lambda x: x[0])[:a.per_video * 2]:
            if sum(m[0] == v for m in meta) >= a.per_video:
                break
            img = cv2.imread(f"{V}/vox1_frames/{st}/{spk}/{ff}")
            if img is None:
                continue
            best, bi = None, 0.0
            for lm in FS.detect_all(_LM, img):
                x0, y0 = lm[:, :2].min(0); x1, y1 = lm[:, :2].max(0)
                ix = max(0, min(x1, bb[2]) - max(x0, bb[0])) * max(0, min(y1, bb[3]) - max(y0, bb[1]))
                u = (x1 - x0) * (y1 - y0) + (bb[2] - bb[0]) * (bb[3] - bb[1]) - ix
                if ix / max(u, 1e-6) > bi:
                    best, bi = lm, ix / max(u, 1e-6)
            if best is None or bi < 0.3:
                continue
            yaw, roll, _ = FS.head_angles(best); _, mouth = FS.expression_metrics(best)
            if abs(yaw) > 20 or abs(roll) > 15 or mouth > 0.3:
                continue
            L.append(best); meta.append((v, yaw, roll, FS.sharpness(img, best), FS.face_size(best), mouth))
    if L:
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(out) + ".tmp.npz", lmk=np.stack(L), yt=np.array([m[0] for m in meta]), yaw=np.array([m[1] for m in meta], np.float32),
                 roll=np.array([m[2] for m in meta], np.float32), sharp=np.array([m[3] for m in meta], np.float32),
                 face_px=np.array([m[4] for m in meta], np.float32), mouth=np.array([m[5] for m in meta], np.float32))
        os.replace(str(out) + ".tmp.npz", out)
    return spk, len(L)


def cmd_lmk(a):
    from multiprocessing import Pool
    jobs = [(s, p, a) for s, p in id_list().items()]
    n = 0
    with Pool(a.workers) as pool:
        for i, (spk, k) in enumerate(pool.imap_unordered(_lmk_one, jobs)):
            n += k > 0
            if i % 100 == 0:
                print(i, spk, k, flush=True)
    print("LMK_DONE", len(list((Path(OUT) / "lmk").glob("*.npz"))), "identities with landmarks")


# ------------------------------------------------------------------ fit
def _fit_one(spk):
    out = Path(OUT) / "fit" / f"{spk}.npz"
    if out.exists():
        return spk, -1
    import torch
    import flame_ams as FA
    torch.set_num_threads(1)
    global _F
    if "_F" not in globals():
        _F = FA.Flame(FA.load_flame_pkl(f"{FL}/flame_data/FLAME2020/generic_model.pkl"),
                      FA.load_embedding(f"{FL}/flame_data/embedding/mediapipe_landmark_embedding.npz"))
    z = np.load(Path(OUT) / "lmk" / f"{spk}.npz")
    lm, yt = z["lmk"], z["yt"]
    if len(lm) < 3:
        return spk, 0
    cov = lambda m: [float(np.mean(np.abs(z["yaw"][m]))), float(np.mean(np.log(z["sharp"][m] + 1e-6))), float(np.mean(np.log(z["face_px"][m]))),
                     float(np.mean(np.abs(z["roll"][m]))), float(np.mean(z["mouth"][m]))]
    allm = np.ones(len(lm), bool)
    r = FA.fit_identity(_F, lm, iters=400)
    res = {"beta": r["beta"], "ams": FA.neutral_ams(_F, r["beta"]), "rms": r["rms"], "n": len(lm), "cov": np.array(cov(allm), np.float32)}
    vb, va, vr, vn, vc, vv = [], [], [], [], [], []
    for v in sorted(set(yt)):
        m = yt == v
        if m.sum() >= 3:
            rv = FA.fit_identity(_F, lm[m], iters=300)
            vb.append(rv["beta"]); va.append(FA.neutral_ams(_F, rv["beta"])); vr.append(rv["rms"]); vn.append(int(m.sum())); vc.append(cov(m)); vv.append(v)
    out.parent.mkdir(parents=True, exist_ok=True)
    sh = lambda x, d: np.array(x, np.float32).reshape(len(x), d)
    np.savez(str(out) + ".tmp.npz", **res, v_beta=sh(vb, len(res["beta"])), v_ams=sh(va, len(res["ams"])),
             v_rms=np.array(vr, np.float32), v_n=np.array(vn), v_cov=sh(vc, 5), v_yt=np.array(vv), fit_yt=np.array(sorted(set(yt))))
    os.replace(str(out) + ".tmp.npz", out)
    return spk, len(vb)


def cmd_fit(a):
    from multiprocessing import Pool
    ids = sorted(p.stem for p in (Path(OUT) / "lmk").glob("*.npz"))
    with Pool(a.workers) as pool:
        for i, (spk, k) in enumerate(pool.imap_unordered(_fit_one, ids)):
            if i % 100 == 0:
                print(i, spk, k, flush=True)
    print("FIT_DONE", len(list((Path(OUT) / "fit").glob("*.npz"))))


# ------------------------------------------------------------------ eval
def _std(tr, x):
    m, s = tr.mean(0), tr.std(0) + 1e-9
    return (x - m) / s, m, s


def ridge_cv_predict(X, Y, folds, alphas=(1, 10, 100, 1000, 10000), resid=None):
    """Out-of-fold predictions of standardised targets. resid: covariates regressed out of Y inside every training fold.
    Returns (true, pred) in the standardised (per training fold) units, both out-of-fold."""
    from sklearn.linear_model import RidgeCV
    T = np.zeros_like(Y, dtype=np.float64); P = np.zeros_like(Y, dtype=np.float64)
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        Ytr, Yte = Y[tr].astype(np.float64), Y[te].astype(np.float64)
        if resid is not None:
            C = np.c_[np.ones(tr.sum()), resid[tr]]; B = np.linalg.lstsq(C, Ytr, rcond=None)[0]
            Ytr = Ytr - C @ B; Yte = Yte - np.c_[np.ones(te.sum()), resid[te]] @ B
        Xtr, mx, sx = _std(X[tr], X[tr]); Xte = (X[te] - mx) / sx
        Ytr_s, my, sy = _std(Ytr, Ytr)
        m = RidgeCV(alphas=np.asarray(alphas, float)).fit(Xtr, Ytr_s)
        P[te] = m.predict(Xte); T[te] = (Yte - my) / sy
    return T, P


def corr_cols(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    return (A * B).sum(0) / (np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0)) + 1e-12)


def within(x, g):
    x = x.copy()
    for v in (0, 1):
        x[g == v] -= x[g == v].mean(0)
    return x


def match12(P, T, g):
    """1:2 choice: is the predicted vector of identity i closer to the true vector of i than to that of j?"""
    d = ((P[:, None, :] - T[None, :, :]) ** 2).sum(-1)
    win = d.diagonal()[:, None] < d; n = len(g); off = ~np.eye(n, dtype=bool)
    same = (g[:, None] == g[None, :]) & off; cross = (g[:, None] != g[None, :]) & off
    return float(win[off].mean()), float(win[same].mean()), float(win[cross].mean())


def cmd_eval(a):
    import torch
    import flame_ams as FA
    import vox_data as VD
    rng = np.random.default_rng(0)
    flame = FA.Flame(FA.load_flame_pkl(f"{FL}/flame_data/FLAME2020/generic_model.pkl"),
                     FA.load_embedding(f"{FL}/flame_data/embedding/mediapipe_landmark_embedding.npz"))
    names = FA.available_ams(flame.mp_idx)
    meta = {r[0]: r[2] for r in csv.reader(open(f"{V}/vox1_meta.csv", encoding="utf-8"), delimiter="\t") if r and r[0].startswith("id")}
    test_ids = {p.stem for p in Path(f"{V}/emb/face_test").glob("*.npz")}
    W = f"{V}/emb/ws_resnet293-LM"
    vo = VD.load_voice(",".join(f"{W}/voice_{s}.npz" for s in ("dev", "extra", "extra2", "extra3", "rest", "test")))
    by = defaultdict(list)
    for i, s in enumerate(vo["spk"]):
        by[s].append(i)
    rows = []
    for f in sorted((Path(OUT) / "fit").glob("*.npz")):
        z = np.load(f); s = f.stem
        if s not in by or s not in meta or float(z["rms"]) > a.max_rms:
            continue
        idx = np.array(by[s]); fit_v = set(z["fit_yt"])
        dis = idx[[vo["yt"][i] not in fit_v for i in idx]]
        r = {"spk": s, "g": int(meta[s] == "m"), "test": s in test_ids, "beta": z["beta"], "ams": z["ams"], "cov": z["cov"], "rms": float(z["rms"]), "n": int(z["n"]),
             "v_all": VD._l2n(vo["emb"][idx].mean(0)), "v_dis": VD._l2n(vo["emb"][dis].mean(0)) if len(dis) >= 3 else None,
             "v_ams": z["v_ams"], "v_beta": z["v_beta"], "v_cov": z["v_cov"]}
        rows.append(r)
    n = len(rows); g = np.array([r["g"] for r in rows]); is_test = np.array([r["test"] for r in rows])
    AM = np.stack([r["ams"] for r in rows]); BE = np.stack([r["beta"] for r in rows])[:, :a.n_beta]; COV = np.stack([r["cov"] for r in rows])[:, :3]
    Xall = np.stack([r["v_all"] for r in rows])
    has_dis = np.array([r["v_dis"] is not None for r in rows])
    print(f"{n} identities with a FLAME fit and a voice ({int(is_test.sum())} test, {int(g.sum())} men); {int(has_dis.sum())} also have voice from videos not used for the fit; "
          f"frames per identity median {np.median([r['n'] for r in rows]):.0f}, fit rms median {np.median([r['rms'] for r in rows]):.4f}", flush=True)
    folds = np.zeros(n, int)
    for v in (0, 1):
        ii = rng.permutation(np.flatnonzero(g == v)); folds[ii] = np.arange(len(ii)) % 5
    res = {"n": n, "n_test": int(is_test.sum()), "names": names, "cov_names": ["mean_abs_yaw", "log_sharpness", "log_face_px"]}

    def boot_ci(T, P, B=2000):
        """mean over columns of r_within, bootstrap over identities"""
        v = []
        for _ in range(B):
            ii = rng.integers(0, len(T), len(T)); v.append(float(np.mean(corr_cols(within(T[ii], gg[ii]), within(P[ii], gg[ii])))))
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    def perm_p(X, Y, fo, obs, resid=None, B=a.perm):
        cnt = 0
        for _ in range(B):
            Xp = X.copy()
            for v in (0, 1):
                ii = np.flatnonzero(gg == v); Xp[ii] = X[rng.permutation(ii)]
            T, P = ridge_cv_predict(Xp, Y, fo, alphas=(1000,), resid=resid)
            cnt += float(np.mean(corr_cols(within(T, gg), within(P, gg)))) >= obs
        return (cnt + 1) / (B + 1)

    def block(tag, X, sel):
        global gg
        gg = g[sel]; fo = folds[sel]; out = {}
        for nm, Y, rs in (("indices", AM[sel], None), ("indices_resid_yaw", AM[sel], COV[sel][:, :1]), ("indices_resid_yaw_sharp_size", AM[sel], COV[sel]),
                          ("covariates", COV[sel], None), ("beta", BE[sel], None)):
            T, P = ridge_cv_predict(X[sel], Y, fo, resid=rs)
            ra, rw = corr_cols(T, P), corr_cols(within(T, gg), within(P, gg))
            o = {"r_all_mean": float(ra.mean()), "r_within_mean": float(rw.mean()), "r_all": ra.tolist(), "r_within": rw.tolist()}
            if nm != "beta":
                o["r_within_ci"] = boot_ci(T, P); o["perm_p_within"] = perm_p(X[sel], Y, fo, o["r_within_mean"], rs)
            o["match12_all_same_cross"] = match12(P, T, gg) if nm != "covariates" else None
            out[nm] = o
            print(f"[{tag}] {nm:>30}: r_all {o['r_all_mean']:.3f}  r_within {o['r_within_mean']:.3f}"
                  + (f" CI [{o['r_within_ci'][0]:.3f}; {o['r_within_ci'][1]:.3f}] perm p {o['perm_p_within']:.4f}" if "perm_p_within" in o else "")
                  + (f"  1:2 {o['match12_all_same_cross'][0]:.3f}/{o['match12_all_same_cross'][1]:.3f}/{o['match12_all_same_cross'][2]:.3f}" if o["match12_all_same_cross"] else ""), flush=True)
        # gender-only baseline for the 1:2 choice: predict the per-gender mean of the training folds
        T, P = ridge_cv_predict(gg[:, None].astype(float), AM[sel], fo, alphas=(1e-6,))
        out["match12_gender_only"] = match12(P, T, gg); print(f"[{tag}] 1:2 with gender only: {out['match12_gender_only']}")
        return out
    all_sel = np.ones(n, bool)
    res["cv_all_voice"] = block("5-fold, voice from all videos", Xall, all_sel)
    Xdis = np.stack([r["v_dis"] if r["v_dis"] is not None else np.zeros_like(r["v_all"]) for r in rows])
    res["cv_disjoint_voice"] = block("5-fold, voice from OTHER videos", Xdis, has_dis)
    res["cv_all_voice_same_subset"] = block("5-fold, voice from all videos, same identities as the disjoint row", Xall, has_dis)
    # per-index table (disjoint voice)
    T, P = ridge_cv_predict(Xdis[has_dis], AM[has_dis], folds[has_dis]); gd = g[has_dis]
    rw = corr_cols(within(T, gd), within(P, gd)); ra = corr_cols(T, P)
    rsx = [float(np.corrcoef(AM[has_dis][:, j], gd)[0, 1]) for j in range(AM.shape[1])]
    # ceiling: two different videos of the same person
    A, Bv, gv, MA, MB = [], [], [], [], []
    for r in rows:
        if len(r["v_ams"]) >= 2:
            i, j = rng.choice(len(r["v_ams"]), 2, replace=False); A.append(r["v_ams"][i]); Bv.append(r["v_ams"][j]); gv.append(r["g"])
            MA.append(r["v_beta"][i]); MB.append(r["v_beta"][j])
    A, Bv, gv = np.array(A), np.array(Bv), np.array(gv)
    ceil_all, ceil_w = corr_cols(A, Bv), corr_cols(within(A, gv), within(Bv, gv))
    res["ceiling"] = {"n": len(A), "r_all_mean": float(ceil_all.mean()), "r_within_mean": float(ceil_w.mean()), "r_within": ceil_w.tolist(),
                      "match12_all_same_cross": match12((A - A.mean(0)) / A.std(0), (Bv - Bv.mean(0)) / Bv.std(0), gv)}
    print(f"ceiling (two videos of one person, {len(A)} identities): r_all {ceil_all.mean():.3f}, r_within {ceil_w.mean():.3f}, 1:2 {res['ceiling']['match12_all_same_cross']}")
    res["per_index"] = [{"name": nm, "r_all": float(ra[j]), "r_within": float(rw[j]), "r_sex": rsx[j], "ceiling_r_within": float(ceil_w[j])} for j, nm in enumerate(names)]
    for r in sorted(res["per_index"], key=lambda x: -x["r_within"]):
        print(f"   {r['name']:>22}: r_all {r['r_all']:.3f}  r_within {r['r_within']:.3f}  r_sex {r['r_sex']:+.2f}  ceiling r_within {r['ceiling_r_within']:.3f}")
    # geometry: predicted mesh vs video-estimated mesh (mm); train identities -> test identities and 5-fold
    from sklearn.linear_model import RidgeCV
    def mesh_err(Bp, Bt):
        ns = flame.ns
        def full(b):
            x = np.zeros((len(b), ns), np.float32); x[:, :b.shape[1]] = b; return x
        Bp, Bt = full(Bp), full(Bt)
        dv = np.einsum("vcs,ns->nvc", flame.sd_full[..., :ns], Bp - Bt)
        dl = torch.einsum("ncs,ks->knc", flame.lm_s, torch.tensor(Bp - Bt)).numpy()
        return float(1000 * np.linalg.norm(dv, axis=-1).mean()), float(1000 * np.linalg.norm(dl, axis=-1).mean())
    Bfull = np.stack([r["beta"] for r in rows])
    Pb = np.zeros_like(BE, dtype=np.float64); Pm = np.zeros_like(Bfull); Pg = np.zeros_like(Bfull); Pgv = np.zeros_like(Bfull)
    for k in range(5):
        te, tr = folds == k, folds != k
        Xtr, mx, sx = _std(Xall[tr], Xall[tr]); m = RidgeCV(alphas=(10, 100, 1000, 10000)).fit(Xtr, BE[tr]); Pb[te] = m.predict((Xall[te] - mx) / sx)
        Pm[te] = Bfull[tr].mean(0)
        for v in (0, 1):
            Pg[te & (g == v)] = Bfull[tr & (g == v)].mean(0)
        # gender mean + what the voice adds on top of it (ridge on gender-centred shape coefficients)
        gm = np.stack([Bfull[tr & (g == v)].mean(0) for v in (0, 1)])
        m2 = RidgeCV(alphas=(10, 100, 1000, 10000)).fit(Xtr, (Bfull[tr] - gm[g[tr]])[:, :a.n_beta])
        Pgv[te] = gm[g[te]]; Pgv[te, :a.n_beta] += m2.predict((Xall[te] - mx) / sx)
    geo = {"voice": mesh_err(Pb, Bfull), "mean_face": mesh_err(Pm, Bfull), "gender_mean_face": mesh_err(Pg, Bfull), "gender_mean_plus_voice": mesh_err(Pgv, Bfull),
           "other_video_same_person": mesh_err(np.array(MA), np.array(MB)) if len(MA) else None,
           "random_other_person": mesh_err(Bfull[rng.permutation(n)], Bfull)}
    for v in (0, 1):
        geo[f"voice_{'men' if v else 'women'}"] = mesh_err(Pb[g == v], Bfull[g == v]); geo[f"gender_mean_{'men' if v else 'women'}"] = mesh_err(Pg[g == v], Bfull[g == v]); geo[f"gender_mean_plus_voice_{'men' if v else 'women'}"] = mesh_err(Pgv[g == v], Bfull[g == v])
    res["geometry_mm_vertex_landmark"] = geo
    print("geometry, mean distance in mm (all mesh vertices / 105 face landmarks):")
    for k, v in geo.items():
        print(f"   {k:>26}: {v[0]:.2f} / {v[1]:.2f}" if v else f"   {k}: -")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["lmk", "fit", "eval"])
    ap.add_argument("--workers", type=int, default=14); ap.add_argument("--videos", type=int, default=6); ap.add_argument("--per-video", type=int, default=8)
    ap.add_argument("--max-rms", type=float, default=0.035); ap.add_argument("--n-beta", type=int, default=30); ap.add_argument("--perm", type=int, default=500)
    ap.add_argument("--out", default="results/flame_vox.json")
    a = ap.parse_args()
    {"lmk": cmd_lmk, "fit": cmd_fit, "eval": cmd_eval}[a.cmd](a)
