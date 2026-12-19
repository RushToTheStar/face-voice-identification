#!/usr/bin/env python3
import argparse, csv, glob, json, os
from collections import defaultdict
from pathlib import Path
import numpy as np

V = "data/VoxCeleb"; OUT = f"{V}/flame"; FEATS = f"{OUT}/acoustic_feats.npz"
AGE = "results/age_by_id.json"


# ------------------------------------------------------------------ classical features
def frames(x, n, h):
    k = 1 + max(0, (len(x) - n) // h)
    return np.lib.stride_tricks.as_strided(x, (k, n), (x.strides[0] * h, x.strides[0])).copy()


def lpc(fr, order):
    """Autocorrelation method, Levinson-Durbin; fr: (frames, n) windowed. -> (frames, order) a_1..a_p."""
    n = fr.shape[1]
    r = np.stack([(fr[:, : n - k] * fr[:, k:]).sum(1) for k in range(order + 1)], 1)
    r[:, 0] *= 1.0 + 1e-6; r[:, 0] += 1e-9
    a = np.zeros((len(fr), order + 1)); a[:, 0] = 1; e = r[:, 0].copy()
    for i in range(1, order + 1):
        acc = r[:, i] + (a[:, 1:i] * r[:, i - 1:0:-1]).sum(1)
        k = -acc / e
        a[:, 1:i] = a[:, 1:i] + k[:, None] * a[:, i - 1:0:-1]
        a[:, i] = k; e = e * (1 - k ** 2)
    return a[:, 1:]


def feats_of(x, sr=16000):
    from scipy.signal import resample_poly, get_window
    import torch, torchaudio.compliance.kaldi as K
    x = x.astype(np.float64); x = x - x.mean()
    n, h = int(0.04 * sr), int(0.01 * sr)
    F = frames(x, n, h); en = np.sqrt((F ** 2).mean(1))
    voiced = en > max(0.1 * np.median(en), 1e-4)
    w = get_window("hann", n); Fw = F[voiced] * w
    # f0: normalised autocorrelation peak in 60-400 Hz
    lo, hi = sr // 400, sr // 60
    spec = np.fft.rfft(Fw, 2 * n); ac = np.fft.irfft(np.abs(spec) ** 2)[:, :n]; ac = ac / (ac[:, :1] + 1e-12)
    lag = lo + np.argmax(ac[:, lo:hi], 1); peak = ac[np.arange(len(ac)), lag]
    f0 = sr / lag[peak > 0.45]
    f0s = [np.median(f0), np.percentile(f0, 10), np.percentile(f0, 90), np.log(np.median(f0))] if len(f0) >= 20 else [np.nan] * 4
    # formants at 10 kHz
    y = resample_poly(x, 5, 8); sr2 = 10000; n2, h2 = int(0.025 * sr2), int(0.01 * sr2)
    G = frames(np.append(y[0], y[1:] - 0.97 * y[:-1]), n2, h2); e2 = np.sqrt((G ** 2).mean(1)); G = G[e2 > max(0.1 * np.median(e2), 1e-4)] * get_window("hamming", n2)
    A = lpc(G, 12); fm = []
    for a in A:
        rts = np.roots(np.r_[1, a]); rts = rts[np.imag(rts) > 0]
        fr_, bw = np.angle(rts) * sr2 / (2 * np.pi), -np.log(np.abs(rts) + 1e-12) * sr2 / np.pi
        f = np.sort(fr_[(fr_ > 90) & (bw < 400)])
        if len(f) >= 3:
            fm.append(f[:3])
    fmt = np.median(np.array(fm), 0) if len(fm) >= 20 else np.full(3, np.nan)
    L = lpc(F[voiced] * get_window("hamming", n), 16); lpcs = np.r_[L.mean(0), L.std(0)]
    M = K.mfcc(torch.from_numpy((x * 32768).astype(np.float32))[None], num_ceps=20, num_mel_bins=40, sample_frequency=sr, dither=0.0).numpy()
    return np.r_[f0s], fmt, lpcs, np.r_[M.mean(0), M.std(0)]


def _one(job):
    spk, wavs = job
    from voice_stage import read_audio
    acc = defaultdict(list)
    for p in wavs:
        try:
            x = read_audio(p)
            if len(x) > 8 * 16000:
                s = (len(x) - 8 * 16000) // 2; x = x[s:s + 8 * 16000]
            for k, v in zip(("f0", "fmt", "lpc", "mfcc"), feats_of(x)):
                acc[k].append(v)
        except Exception as ex:
            print("!!", p, ex, flush=True)
    return spk, {k: np.nanmedian(np.stack(v), 0) if k in ("f0", "fmt") else np.mean(np.stack(v), 0) for k, v in acc.items()}


def cmd_feats(a):
    from multiprocessing import Pool
    utt = defaultdict(list)
    for f in sorted(glob.glob("utterances*.csv")):
        for r in csv.DictReader(open(f, newline="", encoding="utf-8")):
            if os.path.exists(r["wav"]) and r["wav"] not in utt[r["spk"]]:
                utt[r["spk"]].append(r["wav"])
    fits = {p.stem for p in (Path(OUT) / "fit").glob("*.npz")}
    rng = np.random.default_rng(0)
    jobs = [(s, list(rng.permutation(w)[: a.per_spk])) for s, w in sorted(utt.items()) if s in fits]
    done = {}
    if Path(FEATS).exists():
        z = np.load(FEATS); done = {s: {k: z[k][i] for k in ("f0", "fmt", "lpc", "mfcc")} for i, s in enumerate(z["spk"])}
    jobs = [j for j in jobs if j[0] not in done]
    print(f"{len(jobs)} identities to do, {len(done)} done", flush=True)

    def save():
        S = sorted(done); np.savez(FEATS, spk=np.array(S), **{k: np.stack([done[s][k] for s in S]) for k in ("f0", "fmt", "lpc", "mfcc")})
    with Pool(a.workers) as P:
        for i, (s, d) in enumerate(P.imap_unordered(_one, jobs), 1):
            if len(d) == 4:
                done[s] = d
            if i % 50 == 0:
                save(); print(f"[{i}/{len(jobs)}]", flush=True)
    save(); print("FEATS_DONE", len(done))


# ------------------------------------------------------------------ evaluation
def mlp_cv_predict(X, Y, folds, resid=None, seed=0):
    from sklearn.neural_network import MLPRegressor
    import flame_vox as FV
    T = np.zeros_like(Y, dtype=np.float64); P = np.zeros_like(Y, dtype=np.float64)
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        Ytr, Yte = Y[tr].astype(np.float64), Y[te].astype(np.float64)
        if resid is not None:
            C = np.c_[np.ones(tr.sum()), resid[tr]]; Bc = np.linalg.lstsq(C, Ytr, rcond=None)[0]
            Ytr = Ytr - C @ Bc; Yte = Yte - np.c_[np.ones(te.sum()), resid[te]] @ Bc
        Xtr, mx, sx = FV._std(X[tr], X[tr]); Xte = (X[te] - mx) / sx
        Ytr_s, my, sy = FV._std(Ytr, Ytr)
        best = None
        for alpha in (1.0, 10.0):
            m = MLPRegressor(hidden_layer_sizes=(256,), alpha=alpha, early_stopping=True, validation_fraction=0.15, max_iter=600, random_state=seed).fit(Xtr, Ytr_s)
            if best is None or m.best_validation_score_ > best.best_validation_score_:
                best = m
        P[te] = best.predict(Xte); T[te] = (Yte - my) / sy
    return T, P


def cmd_eval(a):
    import flame_vox as FV, vox_data as VD
    from sklearn.linear_model import LogisticRegressionCV, RidgeCV
    meta = {r[0]: r[2] for r in csv.reader(open(f"{V}/vox1_meta.csv", encoding="utf-8"), delimiter="\t") if r and r[0].startswith("id")}
    W = f"{V}/emb/ws_resnet293-LM"
    vo = VD.load_voice(",".join(f"{W}/voice_{s}.npz" for s in ("dev", "extra", "extra2", "extra3", "rest", "test")))
    by = defaultdict(list)
    for i, s in enumerate(vo["spk"]):
        by[s].append(i)
    fa = VD.load_face(",".join(f"{V}/emb/face_{s}" for s in ("dev", "extra", "extra2", "extra3", "test")))
    fby = defaultdict(list)
    for i, s in enumerate(fa["spk"]):
        fby[s].append(i)
    z = np.load(FEATS); AF = {s: {k: z[k][i] for k in ("f0", "fmt", "lpc", "mfcc")} for i, s in enumerate(z["spk"])}
    age = json.load(open(AGE))["vox1_birth_year"] if Path(AGE).exists() else {}
    rows = []
    for f in sorted((Path(OUT) / "fit").glob("*.npz")):
        q = np.load(f); s = f.stem
        if s not in by or s not in meta or s not in AF or s not in fby or float(q["rms"]) > a.max_rms:
            continue
        d = AF[s]
        if not all(np.all(np.isfinite(d[k])) for k in d):
            continue
        rows.append({"spk": s, "g": int(meta[s] == "m"), "ams": q["ams"], "beta": q["beta"][:30], "cov": q["cov"][:3],
                     "r293": VD._l2n(vo["emb"][by[s]].mean(0)), "face": VD._l2n(fa["emb"][fby[s]].mean(0)), "birth": age.get(s, np.nan), **d})
    n = len(rows); g = np.array([r["g"] for r in rows]); AM = np.stack([r["ams"] for r in rows]); BE = np.stack([r["beta"] for r in rows])
    COV = np.stack([r["cov"] for r in rows]); FC = np.stack([r["face"] for r in rows]); birth = np.array([r["birth"] for r in rows], float)
    X = {k: np.stack([r[k] for r in rows]) for k in ("f0", "fmt", "lpc", "mfcc", "r293")}
    SETS = {"f0": X["f0"], "formants": X["fmt"], "f0+formants": np.c_[X["f0"], X["fmt"]], "lpc": X["lpc"], "mfcc": X["mfcc"],
            "classical_all": np.c_[X["f0"], X["fmt"], X["lpc"], X["mfcc"]], "resnet293": X["r293"],
            "resnet293+classical": np.c_[X["r293"], X["f0"], X["fmt"], X["lpc"], X["mfcc"]]}
    rng = np.random.default_rng(0); folds = np.zeros(n, int)
    for v in (0, 1):
        ii = rng.permutation(np.flatnonzero(g == v)); folds[ii] = np.arange(len(ii)) % 5
    has_age = np.isfinite(birth)
    print(f"{n} identities ({int(g.sum())} men), {int(has_age.sum())} with birth year", flush=True)
    res = {"n": n, "n_with_birth_year": int(has_age.sum()), "sets": {}}

    def rw(T, P, gg):
        return float(np.mean(FV.corr_cols(FV.within(T, gg), FV.within(P, gg))))

    for nm, Xs in SETS.items():
        o = {"dim": int(Xs.shape[1])}
        for model, fn in (("ridge", lambda X_, Y_, fo, rs: FV.ridge_cv_predict(X_, Y_, fo, resid=rs)),
                          ("mlp", lambda X_, Y_, fo, rs: mlp_cv_predict(X_, Y_, fo, resid=rs))):
            if model == "mlp" and nm not in a.mlp_sets.split(","):
                continue
            T, P = fn(Xs, AM, folds, COV); o[f"{model}_indices_resid_r_within"] = rw(T, P, g)
            o[f"{model}_indices_resid_match12"] = FV.match12(P, T, g)
            T, P = fn(Xs, BE, folds, None); o[f"{model}_beta_r_within"] = rw(T, P, g)
            sel = has_age
            T, P = fn(Xs[sel], AM[sel], folds[sel], np.c_[COV[sel], birth[sel]]); o[f"{model}_indices_resid_age_r_within"] = rw(T, P, g[sel])
            T, P = fn(Xs[sel], AM[sel], folds[sel], COV[sel]); o[f"{model}_indices_resid_noage_sameids_r_within"] = rw(T, P, g[sel])
        # gender from voice features
        pg = np.zeros(n)
        for k in range(5):
            te, tr = folds == k, folds != k; Xtr, mx, sx = FV._std(Xs[tr], Xs[tr])
            pg[te] = LogisticRegressionCV(Cs=6, max_iter=3000).fit(Xtr, g[tr]).predict_proba((Xs[te] - mx) / sx)[:, 1]
        o["gender_acc"] = float(((pg > 0.5) == g).mean())
        # 1:2 in the ArcFace space (ridge -> face centroid; cosine)
        Pf = np.zeros_like(FC)
        for k in range(5):
            te, tr = folds == k, folds != k; Xtr, mx, sx = FV._std(Xs[tr], Xs[tr])
            Pf[te] = RidgeCV(alphas=np.asarray((10, 100, 1000, 10000), float)).fit(Xtr, FC[tr]).predict((Xs[te] - mx) / sx)
        Pf = Pf / (np.linalg.norm(Pf, axis=1, keepdims=True) + 1e-9); wins = {"all": [], "same": [], "cross": []}
        for k in range(5):
            ii = np.flatnonzero(folds == k); S = Pf[ii] @ FC[ii].T; win = S.diagonal()[:, None] > S; gg = g[ii]
            off = ~np.eye(len(ii), dtype=bool); same = (gg[:, None] == gg[None]) & off
            wins["all"].append(win[off].mean()); wins["same"].append(win[same].mean()); wins["cross"].append(win[off & ~same].mean())
        o["arcface_match12"] = {k: float(np.mean(v)) for k, v in wins.items()}
        res["sets"][nm] = o
        print(nm, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()}, ensure_ascii=False), flush=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False); print("EVAL_DONE ->", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["feats", "eval"])
    ap.add_argument("--workers", type=int, default=10); ap.add_argument("--per-spk", type=int, default=8)
    ap.add_argument("--max-rms", type=float, default=0.035); ap.add_argument("--mlp-sets", default="classical_all,resnet293,resnet293+classical")
    ap.add_argument("--out", default="results/flame_extra.json"); a = ap.parse_args()
    {"feats": cmd_feats, "eval": cmd_eval}[a.cmd](a)
