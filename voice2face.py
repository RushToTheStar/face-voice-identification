#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path

import numpy as np

import metrics as M
import vox_data as V


def build(din, dout, hidden=512, p=0.2):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Dropout(p), nn.Linear(hidden, hidden), nn.GELU(),
                         nn.Dropout(p), nn.Linear(hidden, dout))


def fit(Xv, spk, face_cent, a, seed, Xval=None, spk_val=None, gen_cent=None):
    """Xv: voice emb (N x 192), spk: index into face_cent (S x 512).
    gen_cent (optional, S floats: 1 = male, 0 = female) + a.gender_w > 0 -> multi-task: a linear head on the predicted
    (L2-normalised) face embedding must also predict the speaker's gender (BCE), pushing predictions into the right
    gender half of ArcFace space."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.manual_seed(seed)
    net = build(Xv.shape[1], face_cent.shape[1])
    gw = float(getattr(a, "gender_w", 0.0) or 0.0)
    ghead = nn.Linear(face_cent.shape[1], 1) if gw > 0 and gen_cent is not None else None
    params = list(net.parameters()) + (list(ghead.parameters()) if ghead is not None else [])
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    X, y, T = torch.tensor(Xv), torch.tensor(spk), torch.tensor(face_cent)
    GC = torch.tensor(np.asarray(gen_cent, np.float32)) if ghead is not None else None
    g = torch.Generator().manual_seed(seed)
    best, state, bad, curve = np.inf, None, 0, []

    def loss_fn(xb, yb, train=True):
        p = F.normalize(net(xb), dim=1)
        cosm = p @ T.T
        m = float(getattr(a, "margin", 0.0) or 0.0)
        if m > 0 and train:
            # margin on the speaker's own face centroid (the others are untouched); softmax over ALL training
            # identities, scale 1/tau. cosface: cos - m (Wang et al. 2018); arcface: cos(theta + m) (Deng et al. 2019)
            oh = F.one_hot(yb, cosm.shape[1]).bool()
            if getattr(a, "margin_type", "cos") == "arc":
                th = torch.acos(cosm.clamp(-1 + 1e-6, 1 - 1e-6))
                cosm = torch.where(oh, torch.cos(th + m), cosm)
            else:
                cosm = torch.where(oh, cosm - m, cosm)
        logits = cosm / a.tau
        loss = F.cross_entropy(logits, yb) + a.cos_w * (1 - (p * T[yb]).sum(1)).mean()
        if ghead is not None:
            loss = loss + gw * F.binary_cross_entropy_with_logits(ghead(p).squeeze(1), GC[yb])
        return loss
    for ep in range(1, a.epochs + 1):
        net.train()
        perm = torch.randperm(len(X), generator=g)
        tl = 0.0
        for b in range(0, len(X), a.batch):
            i = perm[b:b + a.batch]
            loss = loss_fn(X[i], y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item() * len(i)
        row = {"epoch": ep, "train_loss": tl / len(X)}
        if Xval is not None and len(Xval):
            net.eval()
            with torch.no_grad():
                row["val_loss"] = loss_fn(torch.tensor(Xval), torch.tensor(spk_val)).item()
            if row["val_loss"] < best - 1e-4:
                best, bad, state = row["val_loss"], 0, {k: v.clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
        curve.append(row)
        if state is not None and bad > a.patience:
            break
    if state is not None:
        net.load_state_dict(state)
    net.eval()
    return net, curve


def predict(net, X):
    import torch
    with torch.no_grad():
        return V._l2n(net(torch.tensor(X)).numpy())


def centroids(face, spks):
    return V._l2n(np.stack([face["emb"][face["spk"] == s].mean(0) for s in spks]))


def score(pred, true_idx, gallery, genders=None):
    """genders: gender per gallery identity (optional) -> 1:2 split into same-/cross-gender impostor pairs, plus the
    1:2 accuracy a gender-only oracle would reach (1 on cross-gender pairs, 0.5 on same-gender pairs)."""
    sim = M.cosine(pred, gallery)
    ge, im = M.pair_scores(sim, true_idx, np.arange(len(gallery)))
    # 1:2 over ALL (target, other) pairs: no sampling noise
    win = sim[np.arange(len(sim)), true_idx][:, None] > sim
    other = np.ones_like(win, bool)
    other[np.arange(len(sim)), true_idx] = False
    r = {"top1": M.topk(sim, true_idx, 1), "top5": M.topk(sim, true_idx, 5), "vf_1to2": float(win[other].mean()),
         "eer": M.eer(ge, im)[0], "auc": M.auc(ge, im), "n_probe": len(true_idx), "n_gallery": len(gallery),
         "chance_top1": 1 / len(gallery), "chance_top5": min(5, len(gallery)) / len(gallery)}
    if genders is not None:
        g = np.asarray(genders)
        same = (g[true_idx][:, None] == g[None, :]) & other
        cross = (g[true_idx][:, None] != g[None, :]) & other
        r["vf_1to2_same_gender"] = float(win[same].mean()) if same.any() else float("nan")
        r["vf_1to2_cross_gender"] = float(win[cross].mean()) if cross.any() else float("nan")
        r["vf_1to2_gender_oracle"] = float((cross.sum() * 1.0 + same.sum() * 0.5) / other.sum())
    return r


def gender_shift(pred, p_male, direction, beta):
    """Move predicted face embeddings along the (male - female) face direction by beta * (2 * P(male) - 1)."""
    return V._l2n(pred + beta * (2 * np.asarray(p_male)[:, None] - 1) * direction[None, :])


def speaker_mean(values, spk):
    """Replace each utterance's value by the mean over all utterances of the same speaker (multi-utterance probe)."""
    out = np.empty(len(values), np.float64)
    for s_ in np.unique(spk):
        m = spk == s_
        out[m] = np.mean(values[m])
    return out


BETAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6]


def run_closed(a, voice, face):
    rows, preds = [], {}
    with open(a.splits, newline="") as f:
        seeds = sorted({int(r["seed"]) for r in csv.DictReader(f) if r["scheme"] == a.scheme})
    spks = sorted(set(voice["spk"]) & set(face["spk"]))
    idx = {s: i for i, s in enumerate(spks)}
    for seed in seeds:
        parts = V.load_parts(a.splits, a.scheme, seed)
        pv, pf = V.assign(voice, parts), V.assign(face, parts)
        okv = np.isin(voice["spk"], spks)
        ftr = pf == "train"
        gal = centroids({"emb": face["emb"][ftr], "spk": face["spk"][ftr]}, spks)
        tr, va, te = okv & (pv == "train"), okv & (pv == "val"), okv & (pv == "test")
        yv = np.array([idx.get(s, -1) for s in voice["spk"]])
        net, curve = fit(voice["emb"][tr], yv[tr], gal, a, seed, voice["emb"][va], yv[va])
        pred = predict(net, voice["emb"][te])
        gmap = dict(zip(voice["spk"], voice["gender"]))
        r = score(pred, yv[te], gal, [gmap.get(x, "") for x in spks])
        rows.append({"seed": seed, "epochs": len(curve), **r})
        if seed == seeds[0]:
            keys = [f"{s}/{y}/{u}" for s, y, u in zip(voice["spk"][te], voice["yt"][te], voice["utt"][te])]
            preds = {"key": np.array(keys), "emb": pred}
        print(f"closed seed {seed}: top1 {r['top1']:.3f} (chance {r['chance_top1']:.3f}) top5 {r['top5']:.3f} "
              f"1:2 {r['vf_1to2']:.3f} EER {r['eer']:.3f} ({len(curve)} ep)", flush=True)
    return rows, preds


def shift_variants(a, seed, net, voice, m, h, ytr, spk_tr, gal_tr, gen_cent, pred_te, X_te, spk_te_utt, yte, gal_te,
                   genders_te):
    """Post-hoc gender correction. Voice->gender logistic regression and the male-female face direction come from the
    TRAINING speakers only (minus the hold-out); beta is chosen on the hold-out speakers (max 1:2), never on test.
    Two probe levels: 'utt' = gender from the single utterance; 'spk' = P(male) averaged over all utterances of
    the person (multi-utterance probe)."""
    from sklearn.linear_model import LogisticRegression
    Xtr, Xho = voice["emb"][m][~h], voice["emb"][m][h]
    g_utt = np.array([1 if gen_cent[i] > 0.5 else 0 for i in ytr])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr, g_utt[~h])
    used = np.unique(ytr[~h])
    gm, gf = (gal_tr[[i for i in used if gen_cent[i] > 0.5]].mean(0), gal_tr[[i for i in used if gen_cent[i] < 0.5]].mean(0))
    d = V._l2n((gm - gf)[None, :])[0]
    # hold-out "test": its own speakers as gallery
    ho_ids = np.unique(ytr[h])
    remap = {k: i for i, k in enumerate(ho_ids)}
    y_ho = np.array([remap[k] for k in ytr[h]])
    gal_ho = gal_tr[ho_ids]
    pred_ho = predict(net, Xho)
    spk_ho = np.asarray(voice["spk"])[m][h]
    out = []
    for level in ("utt", "spk"):
        p_ho = clf.predict_proba(Xho)[:, 1]
        p_te = clf.predict_proba(X_te)[:, 1]
        if level == "spk":
            p_ho, p_te = speaker_mean(p_ho, spk_ho), speaker_mean(p_te, np.asarray(spk_te_utt))
        betas = getattr(a, "betas", None) or BETAS
        val = {b: score(gender_shift(pred_ho, p_ho, d, b), y_ho, gal_ho)["vf_1to2"] for b in betas}
        b_best = max(betas, key=lambda b: (round(val[b], 4), -b))
        if getattr(a, "betas", None):
            print(f"  seed {seed} {level} val 1:2 by beta: " + " ".join(f"{b}:{val[b]:.3f}" for b in betas), flush=True)
        r = score(gender_shift(pred_te, p_te, d, b_best), yte, gal_te, genders_te)
        acc = float(((p_te > 0.5) == (np.asarray(genders_te)[yte] == "m")).mean())
        out.append({"seed": seed, "variant": f"shift_{level}", "beta": b_best, "gender_acc": acc, **r})
        print(f"  seed {seed} shift_{level}: beta {b_best} (val 1:2 {val[b_best]:.3f} vs {val[0.0]:.3f} at 0) "
              f"gender acc {acc:.3f} -> 1:2 {r['vf_1to2']:.3f} same {r['vf_1to2_same_gender']:.3f} "
              f"cross {r['vf_1to2_cross_gender']:.3f} top1 {r['top1']:.3f}", flush=True)
        if getattr(a, "save_all_preds", False) and a.out:
            np.savez(f"{a.out}_pred_s{seed}_shift_{level}.npz", key=np.array(getattr(a, "_keys", [])),
                     emb=gender_shift(pred_te, p_te, d, b_best))
    return out


def run_open(a, voice, face, voice_t, face_t):
    spk_tr = sorted(set(voice["spk"]) & set(face["spk"]))
    spk_te = sorted(set(voice_t["spk"]) & set(face_t["spk"]))
    gal_tr, gal_te = centroids(face, spk_tr), centroids(face_t, spk_te)
    m = np.isin(voice["spk"], spk_tr)
    ytr = np.array([spk_tr.index(s) for s in voice["spk"][m]])
    mt = np.isin(voice_t["spk"], spk_te)
    yte = np.array([spk_te.index(s) for s in voice_t["spk"][mt]])
    rows, preds = [], {}
    gtr = dict(zip(voice["spk"], voice["gender"]))
    gen_cent = np.array([1.0 if gtr.get(x) == "m" else 0.0 for x in spk_tr], np.float32)
    a.shift_rows = []
    for seed in a.seeds:
        # no val part across identities here: hold out 15% of training speakers for early stopping
        rng = np.random.default_rng(seed)
        hold = set(rng.choice(spk_tr, max(1, int(0.15 * len(spk_tr))), replace=False))
        h = np.array([s in hold for s in voice["spk"][m]])
        net, curve = fit(voice["emb"][m][~h], ytr[~h], gal_tr, a, seed, voice["emb"][m][h], ytr[h], gen_cent=gen_cent)
        pred = predict(net, voice_t["emb"][mt])
        gmap = dict(zip(voice_t["spk"], voice_t["gender"]))
        r = score(pred, yte, gal_te, [gmap.get(x, "") for x in spk_te])
        rows.append({"seed": seed, "epochs": len(curve), **r})
        a._keys = [f"{s}/{y}/{u}" for s, y, u in zip(voice_t["spk"][mt], voice_t["yt"][mt], voice_t["utt"][mt])]
        if getattr(a, "gender_shift", False):
            a.shift_rows += shift_variants(a, seed, net, voice, m, h, ytr, spk_tr, gal_tr, gen_cent, pred,
                                           voice_t["emb"][mt], voice_t["spk"][mt], yte, gal_te,
                                           [gmap.get(x, "") for x in spk_te])
        keys = [f"{s}/{y}/{u}" for s, y, u in zip(voice_t["spk"][mt], voice_t["yt"][mt], voice_t["utt"][mt])]
        if seed == a.seeds[0]:
            preds = {"key": np.array(keys), "emb": pred}
        if getattr(a, "save_all_preds", False) and a.out:  # one file per seed (Arc2Face evaluation over all seeds)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            np.savez(f"{a.out}_pred_s{seed}.npz", key=np.array(keys), emb=pred)
        print(f"open seed {seed}: top1 {r['top1']:.3f} (chance {r['chance_top1']:.3f}) top5 {r['top5']:.3f} "
              f"1:2 {r['vf_1to2']:.3f} EER {r['eer']:.3f} ({len(curve)} ep)", flush=True)
    return rows, preds


def summarise(rows):
    keys = ["top1", "top5", "vf_1to2", "vf_1to2_same_gender", "vf_1to2_cross_gender", "vf_1to2_gender_oracle",
            "eer", "auc"]
    return {k: M.mean_std([r[k] for r in rows]) for k in keys if k in rows[0]}


def run(a, data=None):
    import torch
    torch.set_num_threads(a.threads)
    if data is None:
        voice, face = V.load_voice(a.voice), V.load_face(a.face, a.min_id_sim)
        if a.mode == "open":
            data = (voice, face, V.load_voice(a.voice_test), V.load_face(a.face_test, a.min_id_sim))
        else:
            data = (voice, face)
    rows, preds = run_closed(a, *data) if a.mode == "closed" else run_open(a, *data)
    s = summarise(rows)
    print(f"{a.mode}: " + "  ".join(f"{k} {v}" for k, v in s.items()) +
          f"  (chance top1 {rows[0]['chance_top1']:.3f}, 1:2 0.5, EER 0.5)")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(f"{a.out}_seeds.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        with open(f"{a.out}_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["mode", *s])
            w.writeheader()
            w.writerow({"mode": a.mode, **s})
        np.savez(f"{a.out}_pred.npz", **preds)
        sr = getattr(a, "shift_rows", [])
        if sr:
            with open(f"{a.out}_gshift_seeds.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(sr[0]))
                w.writeheader()
                w.writerows(sr)
            with open(f"{a.out}_gshift_summary.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["variant", "beta", "gender_acc", *summarise(sr)])
                w.writeheader()
                for v in dict.fromkeys(r["variant"] for r in sr):
                    rr = [r for r in sr if r["variant"] == v]
                    w.writerow({"variant": v, "beta": M.mean_std([r["beta"] for r in rr]),
                                "gender_acc": M.mean_std([r["gender_acc"] for r in rr]), **summarise(rr)})
    for v in dict.fromkeys(r["variant"] for r in getattr(a, "shift_rows", [])):
        rr = [r for r in a.shift_rows if r["variant"] == v]
        print(f"{v}: " + "  ".join(f"{k} {x}" for k, x in summarise(rr).items()))
    return s, rows


def selftest():
    rng = np.random.default_rng(0)
    # identities: a latent z drives both face and voice (partially shared) -> mapping is learnable for new people
    def make(n_spk, prefix, n_utt=12, n_frm=10):
        Wf, Wv = make.Wf, make.Wv
        v, f = {"spk": [], "yt": [], "utt": [], "emb": [], "gender": []}, {"spk": [], "yt": [], "utt": [], "emb": []}
        for s in range(n_spk):
            z = rng.normal(size=16)
            for u in range(n_utt):
                v["spk"].append(f"{prefix}{s}")
                v["yt"].append(f"{prefix}{s}_y{u % 4}")
                v["utt"].append(f"{u:05d}")
                v["gender"].append("m" if s % 2 else "f")
                v["emb"].append(Wv @ z + 0.5 * rng.normal(size=24))
            for k in range(n_frm):
                f["spk"].append(f"{prefix}{s}")
                f["yt"].append(f"{prefix}{s}_y{k % 4}")
                f["utt"].append(f"{k:05d}")
                f["emb"].append(Wf @ z + 0.5 * rng.normal(size=32))
        out = []
        for d in (v, f):
            d = {k: np.array(x) for k, x in d.items()}
            d["emb"] = V._l2n(d["emb"].astype(np.float32))
            out.append(d)
        return out
    make.Wf, make.Wv = rng.normal(size=(32, 16)), rng.normal(size=(24, 16))
    voice, face = make(40, "d")
    voice_t, face_t = make(12, "t")
    a = argparse.Namespace(mode="open", seeds=[0, 1], lr=3e-3, wd=1e-4, epochs=80, batch=128, patience=3, tau=0.1,
                           cos_w=1.0, threads=2, out=None, gender_w=0.0, gender_shift=False)
    s, rows = run(a, (voice, face, voice_t, face_t))
    assert np.mean([r["vf_1to2"] for r in rows]) > 0.7, rows   # shared latent -> above chance on unseen people
    # no shared latent -> chance level on unseen people
    make.Wv = rng.normal(size=(24, 16))
    voice_t2, _ = make(12, "t")
    voice_t2["emb"] = V._l2n(rng.normal(size=voice_t2["emb"].shape).astype(np.float32))
    s2, rows2 = run(a, (voice, face, voice_t2, face_t))
    assert 0.3 < np.mean([r["vf_1to2"] for r in rows2]) < 0.7, rows2
    r0 = rows2[0]
    assert abs(r0["vf_1to2_gender_oracle"] - (0.5 * 5 / 11 + 1.0 * 6 / 11)) < 1e-9, r0  # 12 ids, 6 m / 6 f
    print("selftest ok: learnable mapping generalises to unseen identities; random voices stay at chance")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mode", choices=["closed", "open"], default="closed")
    ap.add_argument("--voice")
    ap.add_argument("--face")
    ap.add_argument("--voice-test")
    ap.add_argument("--face-test")
    ap.add_argument("--min-id-sim", type=float, default=0.3)
    ap.add_argument("--splits", default="splits.csv")
    ap.add_argument("--scheme", default="B", choices=["A", "B"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6], help="open mode")
    ap.add_argument("--save-all-preds", action="store_true", help="open mode: also write <out>_pred_s<seed>.npz per seed")
    ap.add_argument("--gender-w", type=float, default=0.0, help="multi-task: weight of the gender BCE head (0 = off)")
    ap.add_argument("--gender-shift", action="store_true",
                    help="open mode: also score post-hoc gender-shift variants (beta chosen on hold-out speakers)")
    ap.add_argument("--betas", type=float, nargs="+", default=None,
                    help="beta grid for --gender-shift (default: the original BETAS)")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--cos-w", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=0.0, help="additive margin on the own-identity logit (training only)")
    ap.add_argument("--margin-type", choices=["cos", "arc"], default="cos", help="cos = CosFace, arc = ArcFace")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    run(a)


if __name__ == "__main__":
    main()
