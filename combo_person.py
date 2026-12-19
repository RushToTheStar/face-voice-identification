#!/usr/bin/env python3
import argparse, json, os
from pathlib import Path
import numpy as np

DEV = os.environ.get("DEV", "cuda")   # DEV=cpu: run without a GPU
V = "data/VoxCeleb"; FL = "data/flame"


def frames_of(rec, stage):
    return sorted((Path(rec) / stage / "frames").glob("*.jpg"))


def cmd_prep(a):
    import cv2
    import face_stage as FS
    lmk = FS.make_landmarker(f"{FL}/face_landmarker.task"); L = []
    for f in frames_of(a.rec, a.face_stage)[::2]:
        img = cv2.imread(str(f)); faces = FS.detect_all(lmk, img)
        if not faces:
            continue
        lm = max(faces, key=FS.face_size); yaw, roll, _ = FS.head_angles(lm); _, mouth = FS.expression_metrics(lm)
        if abs(yaw) <= 20 and abs(roll) <= 15 and mouth <= 0.3 and FS.face_size(lm) >= 70:
            L.append(lm)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / "lmk.npz", lmk=np.stack(L)); print("PREP_DONE", len(L), "frames with landmarks")


def cmd_run(a):
    import cv2, torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.linear_model import RidgeCV
    import bimodal as B, flame_ams as FA, v2f_improve as I, combo_eval as CE, flame_viz as FV
    torch.set_num_threads(a.threads); out = Path(a.out)
    # ---- the person: face vector, face gender, FLAME shape, voice windows
    enc = B.Encoders(f"{V}/models", DEV, voice_enc="resnet293-LM")
    fr = frames_of(a.rec, a.face_stage); fe = []
    for f in fr[::4]:
        e, n, w = enc.face([cv2.imread(str(f))], None)
        if e is not None:
            fe.append(B.l2n(e))
    u_face = B.l2n(np.mean(fe, 0))
    from insightface.app import FaceAnalysis
    ga = FaceAnalysis(name="antelopev2", root=f"{V}/models/insightface", providers=["CUDAExecutionProvider", "CPUExecutionProvider"], allowed_modules=["detection", "genderage"])
    ga.prepare(ctx_id=0, det_size=(640, 640)); gv = []
    for f in fr[::8]:
        fs = ga.get(cv2.imread(str(f)))
        if fs:
            gv.append(int(max(fs, key=lambda d: (d.bbox[2] - d.bbox[0])).gender) == 1)
    u_pga = float(np.mean(gv))
    flame = FA.Flame(FA.load_flame_pkl(f"{FL}/flame_data/FLAME2020/generic_model.pkl"), FA.load_embedding(f"{FL}/flame_data/embedding/mediapipe_landmark_embedding.npz"))
    fit = FA.fit_identity(flame, np.load(out / "lmk.npz")["lmk"][:40], iters=400); u_beta = fit["beta"]; u_ams = FA.neutral_ams(flame, u_beta)
    voices = {}
    for st in a.voice_stages.split(","):
        w = np.fromfile(Path(a.rec) / st / "audio.f32", np.float32); n = len(w) // (5 * 16000)
        voices[st] = np.stack([B.l2n(enc.voice(w[i * 5 * 16000:(i + 1) * 5 * 16000], None)) for i in range(n)])
    print(f"person: {len(fe)} face frames, face gender P(male) {u_pga:.2f}, FLAME fit rms {fit['rms']:.4f}, voice windows " + ", ".join(f"{k}: {len(v)}" for k, v in voices.items()), flush=True)
    del enc
    # ---- models on the training identities (the 40 test identities + the person are the gallery)
    D = I.build_data(argparse.Namespace(enc="r293", sets="dev,extra,extra2,extra3", extra_voice=a.extra_voice, extra_face=a.extra_face, extra_meta=a.extra_meta, extra_n=0))
    AM = np.full((len(D.ids), 18), np.nan, np.float32); BE = np.zeros((len(D.ids), flame.ns), np.float32)
    for i, s in enumerate(D.ids):
        f = Path(CE.FIT) / f"{s}.npz"
        if f.exists():
            z = np.load(f)
            if float(z["rms"]) <= 0.035:
                AM[i] = z["ams"]; BE[i] = z["beta"]
    keep = ~np.isnan(AM[:, 0]); AM = np.nan_to_num(AM); tr, te = keep & ~D.is_test, keep & D.is_test
    c2 = argparse.Namespace(model="two", hidden=512, depth=2, dim=128, batch=256, epochs=200, patience=3, drop=0.2, lr=1e-3, wd=1e-4, tau=0.2, cw=1.0, gw=0.5)
    rows = []; te_idx = np.flatnonzero(te)
    for seed in a.seeds:
        _, C = CE.run_split(D, AM, tr, te, seed, c2, ctx=True); R = C.R
        Gf = np.vstack([R.T.G, R.fmap(u_face[None])])                        # 40 test faces + the person, shared space
        pga = np.r_[R.T.pga, u_pga]; Tm = (np.vstack([AM[te_idx], u_ams[None]]) - C.my) / C.sy
        for st, Vw in voices.items():
            s2 = (R.predv(Vw) @ Gf.T).mean(0, keepdims=True); pv = float(R.clf_v.predict_proba(Vw)[:, 1].mean())
            sg = (2 * pv - 1) * (2 * pga[None, :] - 1)
            vmean = B.l2n(Vw.mean(0)); P = C.reg.predict(((vmean - C.mx) / C.sx)[None]); s3 = -((P[:, None, :] - Tm[None]) ** 2).mean(-1)
            z2, z3 = CE.zrow(s2), CE.zrow(s3)
            for nm, f in (("2D", lambda l, m: z2), ("3D", lambda l, m: z3), ("2D+gender", lambda l, m: z2 + l * sg), ("3D+gender", lambda l, m: z3 + l * sg),
                          ("2D+3D", lambda l, m: z2 + m * z3), ("2D+3D+gender", lambda l, m: z2 + l * sg + m * z3)):
                s = f(*C.params[nm])[0]; own = s[-1]
                rows.append({"seed": seed, "voice": st, "variant": nm, "rank_of_41": int(1 + (s[:-1] > own).sum()), "win_1to2": float((own > s[:-1]).mean()), "p_male_voice": pv})
        if a.extra_voice:   # 2D route trained on ALL training identities incl. the extra ones (they have no FLAME fit, so run_split skips them)
            R2 = I.train_eval(D, ~D.is_test, D.is_test, seed, c2); G2 = np.vstack([R2.T.G, R2.fmap(u_face[None])]); pga2 = np.r_[R2.T.pga, u_pga]
            lam = float(R2.chosen["gate_spk"])
            for st, Vw in voices.items():
                s2 = (R2.predv(Vw) @ G2.T).mean(0); pv = float(R2.clf_v.predict_proba(Vw)[:, 1].mean())
                for nm, s in (("2D+extra", s2), ("2D+gender+extra", s2 + lam * (2 * pv - 1) * (2 * pga2 - 1))):
                    own = s[-1]; rows.append({"seed": seed, "voice": st, "variant": nm, "rank_of_41": int(1 + (s[:-1] > own).sum()), "win_1to2": float((own > s[:-1]).mean()), "p_male_voice": pv})
        print(f"seed {seed}: " + "; ".join(f"{r['voice']} {r['variant']} rank {r['rank_of_41']}" for r in rows if r["seed"] == seed and r["variant"] in ("2D+gender", "3D+gender", "2D+3D+gender", "2D+gender+extra")), flush=True)
    summ = {"extra_training": a.extra_voice or "", "n_train_ids": int((~D.is_test).sum()), "face_gender_p_male": u_pga, "flame_rms": fit["rms"], "n_seeds": len(a.seeds), "variants": {}}
    for st in voices:
        for nm in dict.fromkeys(r["variant"] for r in rows):
            rs = [r for r in rows if r["voice"] == st and r["variant"] == nm]
            summ["variants"][f"{st}|{nm}"] = {"rank_median": float(np.median([r["rank_of_41"] for r in rs])), "rank_min_max": [min(r["rank_of_41"] for r in rs), max(r["rank_of_41"] for r in rs)],
                                              "win_1to2_mean": float(np.mean([r["win_1to2"] for r in rs])), "p_male_voice_mean": float(np.mean([r["p_male_voice"] for r in rs]))}
            v = summ["variants"][f"{st}|{nm}"]
            print(f"{st} {nm:>14}: rank of own face among 41 median {v['rank_median']:.0f} [{v['rank_min_max'][0]}; {v['rank_min_max'][1]}], 1:2 vs the 40 others {v['win_1to2_mean']:.3f}, P(male | voice) {v['p_male_voice_mean']:.2f}")
    # ---- generation: ArcFace vector from the voice (one-way model + gender shift) -> Arc2Face; FLAME head from the voice
    cb = argparse.Namespace(model="base", hidden=512, depth=2, dim=128, batch=256, epochs=200, patience=2, drop=0.2, lr=1e-3, wd=1e-4, tau=0.1, cw=1.0, gw=0.5)
    Rb = I.train_eval(D, ~D.is_test, D.is_test, 0, cb)
    fi = np.flatnonzero(~D.is_test); d = I.l2n((D.cent[fi[D.gbin[fi] > 0.5]].mean(0) - D.cent[fi[D.gbin[fi] < 0.5]].mean(0))[None])[0]
    st0 = a.voice_stages.split(",")[0]; Vw = voices[st0]; pv = float(Rb.clf_v.predict_proba(Vw)[:, 1].mean())
    pred = I.l2n(I.l2n(Rb.predv(Vw).mean(0, keepdims=True)) + Rb.chosen["shift_spk"] * (2 * pv - 1) * d[None])[0]
    summ["generated"] = {"cos_pred_to_own_face": float(pred @ u_face), "cos_pred_to_test_faces_mean": float((D.cent[np.flatnonzero(D.is_test)] @ pred).mean()),
                         "rank_of_41_arcface_space": int(1 + ((D.cent[np.flatnonzero(D.is_test)] @ pred) > pred @ u_face).sum()), "p_male_voice": pv}
    print("generation vector:", summ["generated"], flush=True)
    import arc2face_synth as A
    pipe = A.load_pipeline(f"{V}/models", DEV)
    imgs = A.render(pipe, pred, 2, 25, 3.0, 0, DEV); ctrl = A.render(pipe, u_face, 1, 25, 3.0, 0, DEV)
    del pipe
    vm = np.zeros((len(D.ids), D.Xv.shape[1]), np.float32); np.add.at(vm, D.vy, D.Xv); vm = I.l2n(vm); tri = np.flatnonzero(tr)
    mx, sx = vm[tri].mean(0), vm[tri].std(0) + 1e-9
    gmean = np.stack([BE[tri[D.gbin[tri] < 0.5]].mean(0), BE[tri[D.gbin[tri] > 0.5]].mean(0)])
    m = RidgeCV(alphas=np.array([10.0, 100.0, 1000.0, 10000.0])).fit((vm[tri] - mx) / sx, (BE[tri] - gmean[(D.gbin[tri] > 0.5).astype(int)])[:, :30])
    gi = int(pv > 0.5); bp = gmean[gi].copy(); bp[:30] += m.predict(((B.l2n(Vw.mean(0)) - mx) / sx)[None])[0]
    vt, vp = flame.mesh(u_beta), flame.mesh(bp)
    summ["flame"] = {"voice_vs_video_mm": float(1000 * np.linalg.norm(vp - vt, axis=1).mean()), "male_mean_vs_video_mm": float(1000 * np.linalg.norm(flame.mesh(gmean[1]) - vt, axis=1).mean()),
                     "female_mean_vs_video_mm": float(1000 * np.linalg.norm(flame.mesh(gmean[0]) - vt, axis=1).mean()), "gender_used_for_voice_shape": "m" if gi else "f"}
    print("flame:", summ["flame"], flush=True)
    json.dump(summ, open(out / "summary.json", "w"), indent=1, ensure_ascii=False)
    X = f"\n(навчання: {int((~D.is_test).sum())} осіб, з VoxCeleb2)" if a.extra_voice else ""
    fig, axs = plt.subplots(1, 6, figsize=(17, 3.4), facecolor="white")
    photo = cv2.cvtColor(cv2.imread(str(fr[len(fr) // 2])), cv2.COLOR_BGR2RGB); h, w = photo.shape[:2]; s_ = min(h, w); photo = photo[(h - s_) // 2:(h + s_) // 2, (w - s_) // 2:(w + s_) // 2]
    for ax, im, t in zip(axs[:4], [photo, np.asarray(ctrl[0]), np.asarray(imgs[0]), np.asarray(imgs[1])],
                         ["кадр запису", "Arc2Face зі справжнього\nвектора ознак (контроль)", "Arc2Face з голосу, №1" + X, "Arc2Face з голосу, №2" + X]):
        ax.imshow(im); ax.axis("off"); ax.set_title(t, fontsize=9)
    FV.render(axs[4], vt, flame.faces, -25); axs[4].set_title("форма FLAME за відео", fontsize=9)
    FV.render(axs[5], vp, flame.faces, -25, base=(0.62, 0.72, 0.86)); axs[5].set_title(f"форма FLAME з голосу\n(відстань {summ['flame']['voice_vs_video_mm']:.2f} мм)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "panel.png", dpi=150); print("RUN_DONE", out / "panel.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prep", "run"]); ap.add_argument("--rec", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--extra-voice", default=""); ap.add_argument("--extra-face", default=""); ap.add_argument("--extra-meta", default="")
    ap.add_argument("--face-stage", default="A1"); ap.add_argument("--voice-stages", default="A1,A2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 6]); ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    {"prep": cmd_prep, "run": cmd_run}[a.cmd](a)
