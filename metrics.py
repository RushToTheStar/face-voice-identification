#!/usr/bin/env python3
import argparse

import numpy as np

YAW_BINS = [(0, 15, "0-15"), (15, 30, "15-30"), (30, 45, "30-45"), (45, 1e9, ">45")]


def topk(scores, labels, k=1):
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    k = min(k, scores.shape[1])
    top = np.argsort(-scores, axis=1)[:, :k]
    return float(np.mean((top == labels[:, None]).any(1)))


def l2n(x):
    x = np.asarray(x, dtype=np.float64)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def cosine(a, b):
    return l2n(a) @ l2n(b).T


def gallery_scores(probe, gallery, gallery_labels, classes):
    sim = cosine(probe, gallery)
    gl = np.asarray(gallery_labels)
    out = np.full((sim.shape[0], len(classes)), -np.inf)
    for j, c in enumerate(classes):
        m = gl == c
        if m.any():
            out[:, j] = sim[:, m].max(1)
    return out


def pair_scores(sim, lp, lg):
    same = np.asarray(lp)[:, None] == np.asarray(lg)[None, :]
    return sim[same], sim[~same]


def roc(genuine, impostor):
    g = np.asarray(genuine, float)
    i = np.asarray(impostor, float)
    s = np.concatenate([g, i])
    y = np.concatenate([np.ones(len(g)), np.zeros(len(i))])
    o = np.argsort(-s, kind="mergesort")
    s, y = s[o], y[o]
    last = np.r_[np.diff(s) != 0, True]  # keep the last index of each tied score
    tp = np.cumsum(y)[last]
    fp = np.cumsum(1 - y)[last]
    tpr = np.r_[0, tp / max(len(g), 1)]
    fpr = np.r_[0, fp / max(len(i), 1)]
    return fpr, tpr, np.r_[np.inf, s[last]]


def auc(genuine, impostor):
    fpr, tpr, _ = roc(genuine, impostor)
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def eer(genuine, impostor):
    fpr, tpr, thr = roc(genuine, impostor)
    fnr = 1 - tpr
    k = int(np.argmin(np.abs(fnr - fpr)))
    # linear interpolation between k and its neighbour where the curves cross
    j = k + 1 if k + 1 < len(fpr) and (fnr[k] - fpr[k]) > 0 else max(k - 1, 0)
    d0, d1 = fnr[k] - fpr[k], fnr[j] - fpr[j]
    if j != k and d0 != d1 and d0 * d1 <= 0:
        t = d0 / (d0 - d1)
        return float(fpr[k] + t * (fpr[j] - fpr[k])), float(thr[k])
    return float((fnr[k] + fpr[k]) / 2), float(thr[k])


def vf_1to2(probe, gallery, lp, lg, rng=None, n_rep=1):
    """For each probe: mean embedding of its true identity in gallery vs a random other identity's mean."""
    rng = rng or np.random.default_rng(0)
    lg = np.asarray(lg)
    cls = np.unique(lg)
    cent = l2n(np.stack([l2n(gallery[lg == c]).mean(0) for c in cls]))
    idx = {c: i for i, c in enumerate(cls)}
    sim = cosine(probe, cent)
    hits = []
    for _ in range(n_rep):
        for p, c in enumerate(lp):
            t = idx[c]
            o = rng.choice([i for i in range(len(cls)) if i != t])
            hits.append(sim[p, t] > sim[p, o])
    return float(np.mean(hits))


def yaw_bin(yaw):
    a = abs(float(yaw))
    for lo, hi, name in YAW_BINS:
        if lo <= a < hi:
            return name
    return YAW_BINS[-1][2]


def mean_std(values, fmt="{:.3f}"):
    v = np.asarray(values, float)
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{fmt.format(v.mean())} ± {fmt.format(sd)}"


def selftest():
    rng = np.random.default_rng(0)
    # perfect / chance separation
    assert abs(auc([1, 2, 3], [-1, -2]) - 1) < 1e-9 and eer([1, 2, 3], [-1, -2])[0] < 1e-9
    g, i = rng.normal(0, 1, 20000), rng.normal(0, 1, 20000)
    assert abs(auc(g, i) - 0.5) < 0.02 and abs(eer(g, i)[0] - 0.5) < 0.02
    # two unit-variance gaussians d' apart: EER = Phi(-d'/2); d'=2 -> 0.1587
    g = rng.normal(2, 1, 50000)
    i = rng.normal(0, 1, 50000)
    e, _ = eer(g, i)
    assert abs(e - 0.1587) < 0.01, e
    assert abs(auc(g, i) - 0.9214) < 0.01  # Phi(2/sqrt2)
    # ties: identical scores -> AUC 0.5
    assert abs(auc([1, 1], [1, 1]) - 0.5) < 1e-9
    # identification on clustered embeddings
    C, D = 10, 32
    cent = rng.normal(size=(C, D))
    lab = np.repeat(np.arange(C), 20)
    x = cent[lab] + 0.3 * rng.normal(size=(len(lab), D))
    gal, prb = x[::2], x[1::2]
    lg, lp = lab[::2], lab[1::2]
    sc = gallery_scores(prb, gal, lg, list(range(C)))
    assert topk(sc, lp, 1) > 0.95 and topk(sc, lp, 5) >= topk(sc, lp, 1)
    ge, im = pair_scores(cosine(prb, gal), lp, lg)
    assert len(ge) == 10 * 10 * 10 and len(im) == 100 * 100 - 1000 and ge.mean() > im.mean()
    assert vf_1to2(prb, gal, lp, lg) > 0.95
    noise = rng.normal(size=prb.shape)
    assert 0.35 < vf_1to2(noise, gal, lp, lg, n_rep=20) < 0.65
    assert [yaw_bin(v) for v in (3, -20, 44.9, 45, -90)] == ["0-15", "15-30", "30-45", ">45", ">45"]
    assert mean_std([1, 2, 3]) == "2.000 ± 1.000"
    print("selftest ok: EER/AUC match closed-form gaussian values, top-k, 1:2 matching, yaw bins")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
    else:
        ap.print_help()
