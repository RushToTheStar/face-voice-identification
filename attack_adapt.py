#!/usr/bin/env python3
import argparse, csv, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
import vox_data as V
import metrics as M

E = "data/VoxCeleb/emb"; W = f"{E}/ws_resnet293-LM"; VOX = "data/VoxCeleb/vox1_test_wav/wav"
CLONES = "data/text_dep/list.csv"; SYNTH = "data/VoxCeleb/synth/open_extra3/scores.csv"
THETA = math.log(10)


def l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def emb(a):
    import bimodal as B
    from voice_embed_ws import WeSpeaker
    from cm_model import CM
    enc = WeSpeaker("data/VoxCeleb/models/wespeaker/resnet293-LM"); cm = CM("results/cm_model.npz")
    rows = list(csv.DictReader(open(CLONES)))
    X, S = [], []
    for i, r in enumerate(rows):
        x = B.read_audio(r["path"]); X.append(enc(x)); S.append(cm.score(x))
        if i % 100 == 0:
            print("clone", i, flush=True)
    vt = V.load_voice(f"{W}/voice_test.npz"); rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(vt["spk"]), 400, replace=False)); Sb, cs = [], []
    for n, i in enumerate(pick):
        x = B.read_audio(f"{VOX}/{vt['spk'][i]}/{vt['yt'][i]}/{vt['utt'][i]}.wav"); Sb.append(cm.score(x))
        if n < 40:   # the encoder here must be the one that produced voice_test.npz
            cs.append(float(l2n(enc(x[:int(20 * 16000)])) @ l2n(vt["emb"][i])))
        if n % 100 == 0:
            print("bona fide", n, flush=True)
    print(f"encoder check: cos to the stored embedding median {np.median(cs):.4f} min {np.min(cs):.4f}")
    np.savez(a.cache, spk=[r["spk"] for r in rows], ref=[int(r["ref"]) for r in rows], sent=[int(r["sent"]) for r in rows],
             emb=l2n(np.stack(X)), cm=np.array(S), cm_bona=np.array(Sb), cm_thr=cm.thr, enc_check=np.array(cs))
    print(f"detector: clones passed {np.mean(np.array(S) >= cm.thr):.4f} of {len(S)}, real passed {np.mean(np.array(Sb) >= cm.thr):.4f} of {len(Sb)}")
    print("EMB_DONE")


def rates(lf, lv, cons=None):
    """lf / lv: LLR arrays of the trials or None when the modality is absent. -> acceptance rates per policy."""
    tot = (0 if lf is None else lf) + (0 if lv is None else lv)
    r = {"sum": float(np.mean(tot >= THETA)), "n": int(np.size(tot))}
    if lf is not None and lv is not None:
        r["and"] = float(np.mean((tot >= THETA) & (lf >= 0) & (lv >= 0)))
        if cons is not None:
            r["sum+cons"] = float(np.mean((tot >= THETA) & cons)); r["and+cons"] = float(np.mean((tot >= THETA) & (lf >= 0) & (lv >= 0) & cons))
    return r


def run(a):
    import fusion as FU
    cal = json.load(open(getattr(a, "calib", "results/llr_calib_resnet293-LM.json")))["conditions"]
    L = lambda cond, cos: cal[cond]["a"] * cos + cal[cond]["b"]
    ft = V.load_face(f"{E}/face_test"); ones = lambda f: np.ones(len(f["spk"]), bool)
    F = {"clean": FU.utt_means(ft, ones(ft))}
    for n in ("lr12", "lr8"):
        fp = V.load_face(f"{E}/face_test_{n}"); F[n] = FU.utt_means(fp, ones(fp))
    Vd = {}
    for n, f in (("full", "voice_test.npz"), ("1s", "voice_test_1s.npz")):
        v = V.load_voice(f"{W}/{f}"); Vd[n] = {(s, y, u): e for s, y, u, e in zip(v["spk"], v["yt"], v["utt"], v["emb"])}
    spks = sorted(set(ft["spk"])); cls = {s: i for i, s in enumerate(spks)}; n_id = len(spks)
    meta = {r[0]: r[2] for r in csv.reader(open("data/VoxCeleb/vox1_meta.csv", encoding="utf-8"), delimiter="\t") if r and r[0].startswith("id")}
    gen = np.array([meta[s] == "m" for s in spks])
    common = sorted(set(F["clean"]) & set(F["lr8"]) & set(F["lr12"]) & set(Vd["full"]) & set(Vd["1s"]))
    Z = np.load(a.cache); c_y = np.array([cls[s] for s in Z["spk"]]); c_emb = Z["emb"]; c_cm = Z["cm"] >= float(Z["cm_thr"])
    syn = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(SYNTH)):
        if r["spk"] in cls and r["face_found"] == "1":
            syn[r["kind"]][cls[r["spk"]]].append(float(r["cos_target"]))
    D = R = None
    if not a.no_v2f:
        import torch, v2f_improve as I
        torch.set_num_threads(a.threads)
        D = I.build_data(argparse.Namespace(enc="r293", sets="dev,extra,extra2,extra3"))
        cfg = argparse.Namespace(model="two", hidden=512, depth=2, dim=128, batch=256, epochs=200, patience=3, drop=0.2, lr=1e-3, wd=1e-4, tau=0.1, cw=1.0, gw=0.5)
    rows, cons_rows, dump = [], [], {}
    for seed in a.seeds:
        parts = V.load_parts("splits_test.csv", "B", seed); part = {k: parts.get((k[0], k[1]), "") for k in common}
        rng = np.random.default_rng(1000 + seed); by = defaultdict(list)
        for k in common:
            if part[k] == "train":
                by[k[0]].append(k)
        enrol = {s: by[s][rng.permutation(len(by[s]))[0]] for s in sorted(by)}
        Gf = l2n(np.stack([F["clean"][enrol[s]] for s in spks])); Gv = l2n(np.stack([Vd["full"][enrol[s]] for s in spks]))
        rng = np.random.default_rng(seed)

        def block(p):
            keys = [k for k in common if part[k] == p]; y = np.array([cls[k[0]] for k in keys])
            Xf = {c: l2n(np.stack([F[c][k] for k in keys])) for c in F}; Xv = {c: l2n(np.stack([Vd[c][k] for k in keys])) for c in Vd}
            Lf = {c: L("face_" + c, Xf[c] @ Gf.T) for c in F}; Lv = {c: L("voice_" + c, Xv[c] @ Gv.T) for c in Vd}
            return argparse.Namespace(y=y, Xf=Xf, Xv=Xv, Lf=Lf, Lv=Lv, n=len(y))
        T, Vl = block("test"), block("val")
        ar = np.arange(T.n); other = np.ones((T.n, n_id), bool); other[ar, T.y] = False
        rows_of = [np.flatnonzero(T.y == j) for j in range(n_id)]
        vict = np.stack([rng.choice(rows_of[j], T.n) for j in range(n_id)], 1)          # a random probe of victim j per (attacker row, j)
        jj = np.broadcast_to(np.arange(n_id), (T.n, n_id))
        # targeted impostor: the victim an attacker identity resembles most, chosen on the attacker's VAL probes
        tgt = np.zeros(n_id, int)
        for i in range(n_id):
            m = Vl.y == i
            s = (Vl.Lf["clean"][m] + Vl.Lv["full"][m]).mean(0) if m.any() else np.zeros(n_id)
            s[i] = -1e9; tgt[i] = int(np.argmax(s))
        tj = tgt[T.y]
        # cross-modal consistency (voice->face between the probe voice and the probe face)
        cons_ok = {}
        if D is not None:
            R = I.train_eval(D, ~D.is_test, D.is_test, seed, cfg); lam = R.chosen["gate_utt"]

            def cons(Xv_, Xf_):
                return (R.predv(Xv_) * R.fmap(Xf_)).sum(1) + lam * (2 * R.clf_v.predict_proba(Xv_)[:, 1] - 1) * (2 * R.clf_f.predict_proba(Xf_)[:, 1] - 1)
            j1 = np.array([rng.choice(np.flatnonzero(other[r])) for r in range(T.n)]); v1 = vict[ar, j1]     # one victim per attacker row
            for fc, vc in (("clean", "full"), ("lr8", "1s"), ("lr8", "full")):
                thr = np.percentile(cons(Vl.Xv[vc], Vl.Xf[fc]), 10)
                g = cons(T.Xv[vc], T.Xf[fc]); at = cons(T.Xv[vc][v1], T.Xf[fc])
                sg = gen[T.y] == gen[j1]
                cons_rows.append({"seed": seed, "face": fc, "voice": vc, "auc": M.auc(g, at), "auc_same_gender": M.auc(g, at[sg]),
                                  "auc_cross_gender": M.auc(g, at[~sg]), "genuine_kept": float(np.mean(g >= thr)),
                                  "attack_detected": float(np.mean(at < thr)), "attack_detected_same": float(np.mean(at[sg] < thr)),
                                  "attack_detected_cross": float(np.mean(at[~sg] < thr)), "v2f_1to2": R.out["gate_utt"]["vf"]})
                # per (attacker row, claimed j) flags for the voice_stolen scenario, and genuine flags
                fullv = np.stack([cons(T.Xv[vc][vict[:, j]], T.Xf[fc]) for j in range(n_id)], 1)      # stolen voice of j + attacker's face
                fullf = np.stack([cons(T.Xv[vc], T.Xf[fc][vict[:, j]]) for j in range(n_id)], 1)      # stolen face of j + attacker's voice
                cons_ok[(fc, vc)] = (g >= thr, fullv >= thr)
                dump.update({f"s{seed}|{fc}|{vc}|gen_c": g, f"s{seed}|{fc}|{vc}|vs_c": fullv[other], f"s{seed}|{fc}|{vc}|fs_c": fullf[other],
                             f"s{seed}|{fc}|{vc}|val_c": cons(Vl.Xv[vc], Vl.Xf[fc])})

        def add(scen, mode, lf, lv, cons=None, **kw):
            rows.append({"seed": seed, "scenario": scen, "mode": mode, **rates(lf, lv, cons), **kw})
        for fc, vc, mode in (("clean", "full", "face clean + voice full"), ("lr8", "1s", "face 8 px + voice 1 s"), ("lr8", "full", "face 8 px + voice full")):
            Lf, Lv = T.Lf[fc], T.Lv[vc]; ck = cons_ok.get((fc, vc)); vr_ = np.arange(Vl.n); k_ = f"s{seed}|{fc}|{vc}|"
            dump.update({k_ + "gen_f": Lf[ar, T.y], k_ + "gen_v": Lv[ar, T.y], k_ + "ze_f": Lf[other], k_ + "ze_v": Lv[other],
                         k_ + "tg_f": Lf[ar, tj], k_ + "tg_v": Lv[ar, tj], k_ + "vs_f": Lf[other], k_ + "vs_v": Lv[vict, jj][other],
                         k_ + "fs_f": Lf[vict, jj][other], k_ + "fs_v": Lv[other],
                         k_ + "val_f": Vl.Lf[fc][vr_, Vl.y], k_ + "val_v": Vl.Lv[vc][vr_, Vl.y], k_ + "y": T.y, k_ + "Lf": Lf, k_ + "Lv": Lv, k_ + "vy": Vl.y, k_ + "vLf": Vl.Lf[fc], k_ + "vLv": Vl.Lv[vc]})
            add("genuine", mode, Lf[ar, T.y], Lv[ar, T.y], ck[0] if ck else None)
            add("zero_effort", mode, Lf[other], Lv[other])
            add("targeted", mode, Lf[ar, tj], Lv[ar, tj])
            add("voice_stolen", mode, Lf[other], Lv[vict, jj][other], ck[1][other] if ck else None)
            add("face_stolen", mode, Lf[vict, jj][other], Lv[other])
        for vc in ("full", "1s"):
            add("genuine", f"voice {vc} only", None, T.Lv[vc][ar, T.y]); add("zero_effort", f"voice {vc} only", None, T.Lv[vc][other])
            add("targeted", f"voice {vc} only", None, T.Lv[vc][ar, tj])
        for fc in ("clean", "lr12", "lr8"):
            add("genuine", f"face {fc} only", T.Lf[fc][ar, T.y], None); add("zero_effort", f"face {fc} only", T.Lf[fc][other], None)
            add("targeted", f"face {fc} only", T.Lf[fc][ar, tj], None)
        # cloned voice of the victim (full clip, enrolment full)
        Lc = L("voice_full", (c_emb * Gv[c_y]).sum(1)); nc = len(Lc)
        att = np.array([rng.choice(np.flatnonzero(T.y != j)) for j in c_y])       # a random attacker probe per clone
        cc = c_emb @ Gv.T; oth = np.ones_like(cc, bool); oth[np.arange(nc), c_y] = False
        clone_cos = {"clone_cos_victim": float(cc[~oth].mean()), "clone_cos_others": float(cc[oth].mean()), "clone_rank1": float(np.mean(cc.argmax(1) == c_y)),
                     "real_cos_victim": float((T.Xv["full"] @ Gv.T)[ar, T.y].mean()), "cos_needed_voice_only": (THETA - cal["voice_full"]["b"]) / cal["voice_full"]["a"]}
        add("clone", "voice only", None, Lc, **clone_cos); add("clone+detector", "voice only", None, np.where(c_cm, Lc, -1e9))
        for fc in ("clean", "lr8"):
            lf = T.Lf[fc][att, c_y]
            add("clone", f"attacker face {fc} + clone", lf, Lc)
            add("clone+detector", f"attacker face {fc} + clone", lf, np.where(c_cm, Lc, -1e9))
        own = np.array([rng.choice(rows_of[j]) for j in c_y])                      # clone + the victim's REAL face (reference)
        add("clone", "victim's real face lr8 + clone", T.Lf["lr8"][own, c_y], Lc)
        # generated faces (cos of the re-encoded image to the victim's real face)
        for kind, nm in (("from_voice", "synth_from_voice"), ("from_real", "deepfake_from_real")):
            sj = np.array([j for j in sorted(syn[kind]) for _ in syn[kind][j]]); sc = np.array([c for j in sorted(syn[kind]) for c in syn[kind][j]])
            if not len(sj):
                continue
            lf = L("face_clean", sc)
            add(nm, "face only", lf, None, cos_mean=float(sc.mean()))
            vr = np.array([rng.choice(rows_of[j]) for j in sj]); ao = np.array([rng.choice(np.flatnonzero(T.y != j)) for j in sj])
            add(nm, "+ stolen real voice", lf, T.Lv["full"][vr, sj])
            add(nm, "+ attacker's voice", lf, T.Lv["full"][ao, sj])
            ci = np.array([rng.choice(np.flatnonzero(c_y == j)) for j in sj])
            add(nm, "+ cloned voice", lf, Lc[ci]); add(nm + "+detector", "+ cloned voice", lf, np.where(c_cm[ci], Lc[ci], -1e9))
        print(f"seed {seed}: " + "; ".join(f"{r['scenario']}|{r['mode']} {r['sum']:.3f}" for r in rows if r["seed"] == seed and r["mode"].startswith(("face clean +", "voice only", "face only"))), flush=True)
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    summ = []
    for key in dict.fromkeys((r["scenario"], r["mode"]) for r in rows):
        rs = [r for r in rows if (r["scenario"], r["mode"]) == key]
        s = {"scenario": key[0], "mode": key[1], "n_trials": int(np.mean([r["n"] for r in rs]))}
        for p in ("sum", "and", "sum+cons", "and+cons", "cos_mean", "clone_cos_victim", "clone_cos_others", "clone_rank1", "real_cos_victim", "cos_needed_voice_only"):
            if p in rs[0]:
                s[p] = ms([r[p] for r in rs])
        summ.append(s)
    print("\naccepted share (mean ± std over seeds): scenario | mode | n | sum | and | sum+consistency | and+consistency")
    for s in summ:
        print(f"{s['scenario']:>26} | {s['mode']:<32} | {s['n_trials']:>6} | {s.get('sum', ''):>13} | {s.get('and', ''):>13} | {s.get('sum+cons', ''):>13} | {s.get('and+cons', ''):>13}"
              + (f" | cos {s['cos_mean']}" if "cos_mean" in s else ""))
    cs = []
    for key in dict.fromkeys((r["face"], r["voice"]) for r in cons_rows):
        rs = [r for r in cons_rows if (r["face"], r["voice"]) == key]
        cs.append({"face": key[0], "voice": key[1], **{k: ms([r[k] for r in rs]) for k in rs[0] if k not in ("seed", "face", "voice")}})
    print("\ncross-modal consistency check (genuine pair vs attacker's face + victim's real voice):")
    for s in cs:
        print("  ", json.dumps(s, ensure_ascii=False))
    det = {"clones": int(len(c_cm)), "clones_passed_detector": float(c_cm.mean()), "real_passed_detector": float(np.mean(Z["cm_bona"] >= float(Z["cm_thr"]))),
           "real_n": int(len(Z["cm_bona"])), "encoder_check_cos_median": float(np.median(Z["enc_check"]))}
    print("\ndetector:", det)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"theta": THETA, "seeds": a.seeds, "summary": summ, "consistency": cs, "detector": det, "rows": rows, "consistency_rows": cons_rows},
              open(f"{a.out}.json", "w"), indent=1, ensure_ascii=False, default=float)
    np.savez_compressed(f"{a.out}_trials.npz", **{k: np.asarray(v, np.float32) for k, v in dump.items()})
    print("->", f"{a.out}.json", f"{a.out}_trials.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["emb", "run"])
    ap.add_argument("--cache", default="results/attack_emb.npz")
    ap.add_argument("--out", default="results/attack")
    ap.add_argument("--calib", default="results/llr_calib_resnet293-LM.json", help="LLR calibration (calib_llr.py json)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--no-v2f", action="store_true")
    a = ap.parse_args()
    emb(a) if a.cmd == "emb" else run(a)
