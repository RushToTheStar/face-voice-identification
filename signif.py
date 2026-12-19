#!/usr/bin/env python3
import argparse, csv, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import vox_data as V
import metrics as M
import fusion as FU

E = "data/VoxCeleb/emb"
B = 10000


def boot(per_spk, rng):
    """per_spk: dict spk -> (sum of outcome, count) arrays per variant [n_var]; returns B x n_var resampled means."""
    spks = sorted(per_spk)
    S = np.stack([per_spk[s][0] for s in spks]); N = np.stack([per_spk[s][1] for s in spks])
    idx = rng.integers(0, len(spks), (B, len(spks)))
    return S[idx].sum(1) / N[idx].sum(1)


def summarize(names, per_spk, seed_vals, rng, pairs, chance=None):
    bs = boot(per_spk, rng)
    tot = np.stack([per_spk[s][0] for s in per_spk]).sum(0) / np.stack([per_spk[s][1] for s in per_spk]).sum(0)
    out = {"metric": {}, "diff": {}}
    for i, n in enumerate(names):
        r = {"value": round(float(tot[i]), 4), "ci95": [round(float(x), 4) for x in np.percentile(bs[:, i], [2.5, 97.5])]}
        if chance is not None:
            r["p_vs_chance"] = float(min(1.0, 2 * np.mean(bs[:, i] <= chance)))
        out["metric"][n] = r
    for a_, b_ in pairs:
        i, j = names.index(a_), names.index(b_)
        d = bs[:, i] - bs[:, j]
        sv = np.array(seed_vals[a_]) - np.array(seed_vals[b_])
        k = int((sv > 0).sum()); n = len(sv)
        from math import comb
        p_sign = min(1.0, 2 * sum(comb(n, x) for x in range(max(k, n - k), n + 1)) / 2 ** n)
        out["diff"][f"{a_} - {b_}"] = {"diff": round(float(tot[i] - tot[j]), 4), "ci95": [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])],
                                       "p_boot": float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))),
                                       "seeds_better": f"{k}/{n}", "p_sign": round(p_sign, 4)}
    return out


def v2f(rng):
    vt = V.load_voice(f"{E}/voice_test.npz"); ft = V.load_face(f"{E}/face_test", 0.3)
    import voice2face as VF
    spk_te = sorted(set(vt["spk"]) & set(ft["spk"]))
    gal = VF.centroids(ft, spk_te)
    keys = np.array([f"{s}/{y}/{u}" for s, y, u in zip(vt["spk"], vt["yt"], vt["utt"])])
    variants = {"n50": "results/v2f7/n0050_pred_s{}.npz", "n1011": "results/v2f7/n1011_pred_s{}.npz",
                "n1194": "results/v2f7/n1194_pred_s{}.npz", "shift_spk": "results/v2fg/shift_pred_s{}_shift_spk.npz"}
    pub = {"n50": "results/v2f7/n0050_seeds.csv", "n1011": "results/v2f7/n1011_seeds.csv", "n1194": "results/v2f7/n1194_seeds.csv",
           "shift_spk": "results/v2fg/shift_gshift_seeds.csv"}
    names = list(variants)
    win_sum = defaultdict(lambda: np.zeros(len(names))); cnt = defaultdict(lambda: np.zeros(len(names)))
    seed_vals = {n: [] for n in names}; check = {}
    for vi, n in enumerate(names):
        acc = None
        for s in range(7):
            z = np.load(variants[n].format(s))
            kidx = {k: i for i, k in enumerate(z["key"])}
            order = [kidx[k] for k in keys if k in kidx]
            spk = np.array([k.split("/")[0] for k in z["key"][order]])
            y = np.array([spk_te.index(x) for x in spk])
            sim = M.cosine(V._l2n(z["emb"][order].astype(np.float32)), gal)
            win = (sim[np.arange(len(y)), y][:, None] > sim).astype(float)
            win[np.arange(len(y)), y] = np.nan
            w = np.nanmean(win, 1)
            seed_vals[n].append(float(np.nanmean(win)))
            acc = w if acc is None else acc + w
        acc /= 7
        for sp, x in zip(spk, acc):
            win_sum[sp][vi] += x; cnt[sp][vi] += 1
        rows = [r for r in csv.DictReader(open(pub[n]))]
        col = "vf_1to2"
        if n == "shift_spk":
            rows = [r for r in rows if r["variant"] == "shift_spk"]
        pubv = [float(r[col]) for r in rows][:7]
        check[n] = {"recomputed": [round(v, 4) for v in seed_vals[n]], "published": [round(v, 4) for v in pubv]}
    per_spk = {s: (win_sum[s], cnt[s]) for s in win_sum}
    res = summarize(names, per_spk, seed_vals, rng, [("n1011", "n50"), ("n1194", "n1011"), ("shift_spk", "n1194")], chance=0.5)
    res["check_vs_published"] = check
    return res


def fusion_part(rng, voice_sets, tag):
    """voice_sets: {'1s': npz, 'full': npz}; per probe Top-1 hit for face_lr8, voice_1s, fusion with the published val weight."""
    face = V.load_face(f"{E}/face_test", 0.3); fp = V.load_face(f"{E}/face_test_lr8", 0.3)
    fu = FU.utt_means(face, np.ones(len(face["spk"]), bool)); f8 = FU.utt_means(fp, np.ones(len(fp["spk"]), bool))
    vo = {n: {(s, y, u): e for s, y, u, e in zip(*(V.load_voice(p)[k] for k in ("spk", "yt", "utt", "emb")))} for n, p in voice_sets.items() if not n.startswith("_")}
    spks = sorted(set(face["spk"])); cls = {s: i for i, s in enumerate(spks)}
    common = sorted(set(fu) & set(vo["full"]) & set(vo["1s"]))
    pubrows = [r for r in csv.DictReader(open(voice_sets["_pub"]))]
    names = ["face_lr8", "voice_1s", "fusion"]
    hit = defaultdict(lambda: np.zeros(3)); cnt = defaultdict(lambda: np.zeros(3)); seed_vals = {n: [] for n in names}
    check = {}; probe_hits = {}
    for seed in range(7):
        parts = V.load_parts("splits_test.csv", "B", seed)
        part = {k: parts.get((k[0], k[1]), "") for k in common}
        tr = [k for k in common if part[k] == "train"]
        rng_e = np.random.default_rng(1000 + seed); by = defaultdict(list)
        for k in tr:
            by[k[0]].append(k)
        tr = [k for s_ in sorted(by) for k in [by[s_][j] for j in rng_e.permutation(len(by[s_]))[:1]]]
        y_tr = np.array([cls[k[0]] for k in tr])
        gf = V._l2n(np.stack([np.stack([fu[k] for k in tr])[y_tr == c].mean(0) for c in range(len(spks))]))
        gv = V._l2n(np.stack([np.stack([vo["full"][k] for k in tr])[y_tr == c].mean(0) for c in range(len(spks))]))
        te = [k for k in common if part[k] == "test" and k in f8]
        y = np.array([cls[k[0]] for k in te])
        sf = M.cosine(np.stack([f8[k] for k in te]), gf); sv = M.cosine(np.stack([vo["1s"][k] for k in te]), gv)
        w = float([r for r in pubrows if int(r["seed"]) == seed and r["scenario"] == "fusion(face_lr8+voice_1s)"][0]["w_face"])
        sc = {"face_lr8": sf, "voice_1s": sv, "fusion": w * FU.zn(sf) + (1 - w) * FU.zn(sv)}
        for i, n in enumerate(names):
            h = (sc[n].argmax(1) == y).astype(float)
            seed_vals[n].append(float(h.mean()))
            for k, x in zip(te, h):
                probe_hits.setdefault(n, {})[(seed, k)] = x
            for k, x in zip(te, h):
                hit[k[0]][i] += x; cnt[k[0]][i] += 1
        pubs = {n: float([r for r in pubrows if int(r["seed"]) == seed and r["scenario"] == s][0]["top1"])
                for n, s in (("face_lr8", "face_lr8"), ("voice_1s", "voice_1s"), ("fusion", "fusion(face_lr8+voice_1s)"))}
        check[seed] = {n: (round(seed_vals[n][-1], 4), round(pubs[n], 4)) for n in names}
    per_spk = {s: (hit[s], cnt[s]) for s in hit}
    res = summarize(names, per_spk, seed_vals, rng, [("fusion", "face_lr8"), ("fusion", "voice_1s")])
    res["check_vs_published"] = check
    res["_hits"] = probe_hits; res["_seed_vals"] = seed_vals
    return res


def enc_compare(rng, A, B_, la, lb):
    """Paired (same probes, same seeds) Top-1 differences between two encoders for voice_1s and the fusion."""
    out = {}
    for n in ("voice_1s", "fusion"):
        ha, hb = A["_hits"][n], B_["_hits"][n]
        common = sorted(set(ha) & set(hb))
        hit = defaultdict(lambda: np.zeros(2)); cnt = defaultdict(lambda: np.zeros(2))
        for sk in common:
            sp = sk[1][0]; hit[sp] += [hb[sk], ha[sk]]; cnt[sp] += 1
        sv = {lb: B_["_seed_vals"][n], la: A["_seed_vals"][n]}
        r = summarize([lb, la], {s_: (hit[s_], cnt[s_]) for s_ in hit}, sv, rng, [(lb, la)])
        r["n_probe_seed_pairs"] = len(common)
        out[n] = r
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="v2f,fusion")
    ap.add_argument("--encoders", default="resnet293-LM")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    if "v2f" in a.parts:
        res["v2f_1to2"] = v2f(rng)
        print(json.dumps(res["v2f_1to2"], indent=1), flush=True)
    if "fusion" in a.parts:
        res["fusion_top1_ecapa_k1"] = fusion_part(rng, {"full": f"{E}/voice_test.npz", "1s": f"{E}/voice_test_1s.npz",
                                                        "_pub": "results/fusion2_test_k1_seeds.csv"}, "ecapa")
        print(json.dumps(res["fusion_top1_ecapa_k1"], indent=1), flush=True)
    if "enc" in a.parts:
        ec = res.get("fusion_top1_ecapa_k1") or fusion_part(rng, {"full": f"{E}/voice_test.npz", "1s": f"{E}/voice_test_1s.npz",
                                                                 "_pub": "results/fusion2_test_k1_seeds.csv"}, "ecapa")
        for m in a.encoders.split(","):
            W = f"{E}/ws_{m}"
            wr = fusion_part(rng, {"full": f"{W}/voice_test.npz", "1s": f"{W}/voice_test_1s.npz", "_pub": f"results/ws/fusion_{m}_k1_seeds.csv"}, m)
            res[f"fusion_top1_{m}_k1"] = wr
            res[f"enc_{m}_vs_ecapa_k1"] = enc_compare(rng, ec, wr, "ecapa", m)
            print(m, json.dumps(res[f"enc_{m}_vs_ecapa_k1"], indent=1), flush=True)
        ws = {m: res[f"fusion_top1_{m}_k1"] for m in a.encoders.split(",")}
        if "resnet293-LM" in ws:  # is the best encoder also better than the runner-up?
            for m in ws:
                if m != "resnet293-LM":
                    res[f"enc_resnet293-LM_vs_{m}_k1"] = enc_compare(rng, ws[m], ws["resnet293-LM"], m, "resnet293-LM")
                    print("r293 vs", m, json.dumps(res[f"enc_resnet293-LM_vs_{m}_k1"]["voice_1s"]), flush=True)
    old = json.load(open(f"{a.out}.json")) if Path(f"{a.out}.json").exists() else {}
    old.update({k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in res.items()})
    json.dump(old, open(f"{a.out}.json", "w"), indent=1)
