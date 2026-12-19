import argparse, csv, json, random, re, time, unicodedata
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
from math import gcd

V = "data/target_speaker"
ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["phon", "synth", "score"])
ap.add_argument("--digits", default=f"{V}/digits")             # 1.wav .. 9.wav, 3to1.wav, 5to1.wav
ap.add_argument("--refs", default=f"{V}/refs16k/all")
ap.add_argument("--out", default=f"{V}/digit_challenge")
ap.add_argument("--res", default="results/digit_challenge")
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--ft", default="4,9")                          # fine-tune checkpoints (0-based epoch index)
ap.add_argument("--hf", default="patriotyk/styletts2_ukrainian_multispeaker_istftnet")
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
NAMES = ["", "один", "два", "три", "чотири", "п'ять", "шість", "сім", "вісім", "дев'ять"]
rng = np.random.default_rng(0)
prompts = [[int(d) for d in rng.integers(1, 10, a.k)] for _ in range(a.n)]
def text(pr): s = ", ".join(NAMES[d] for d in pr) + "."; return s[0].upper() + s[1:]
def read16(p):
    x, sr = sf.read(str(p), dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
    if sr != 16000: g = gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x
def trim(x, sr=16000, db=35):
    f = int(0.02 * sr); e = np.array([np.sqrt(np.mean(x[i:i + f] ** 2) + 1e-12) for i in range(0, len(x) - f, f)])
    on = np.where(20 * np.log10(e / e.max()) > -db)[0]
    return x[max(0, on[0] * f - f): (on[-1] + 2) * f] if len(on) else x
def norm(x, peak=0.5): return (x * peak / (np.abs(x).max() + 1e-9)).astype(np.float32)
refs = sorted(Path(a.refs).glob("*.wav")); random.Random(0).shuffle(refs)


def stage_phon():
    from ukrainian_word_stress import Stressifier, OnAmbiguity
    from ipa_uk import ipa
    st = Stressifier(on_ambiguity=OnAmbiguity.First); ACUTE = "́"
    def one_stress(s):
        def fix(m):
            w = m.group(0); i = w.find(ACUTE); return w if i < 0 else w[:i + 1] + w[i + 1:].replace(ACUTE, "")
        return re.sub(r"[^\s—,.!?…:;«»()\"]+", fix, s)
    phon = [unicodedata.normalize("NFC", ipa(one_stress(st(text(pr))))).replace("|", " ") for pr in prompts]
    json.dump(phon, open(OUT / "phon.json", "w"), ensure_ascii=False)
    print("example:", text(prompts[0]), "->", phon[0])


def stage_synth():
    import torch
    from styletts2_inference.models import StyleTTS2
    from huggingface_hub import hf_hub_download
    phon = json.load(open(OUT / "phon.json")); items = []
    def save(cond, k, pr, x16, secs=None):
        p = OUT / cond / f"{k}.wav"; p.parent.mkdir(exist_ok=True); sf.write(p, x16, 16000)
        items.append((cond, k, pr, str(p), secs))
    D = Path(a.digits)
    for k, (f, pr) in enumerate([("3to1.wav", [3, 2, 1]), ("5to1.wav", [5, 4, 3, 2, 1])]):
        save("real_natural", k, pr, norm(read16(D / f)))
    dig = {d: norm(trim(read16(D / f"{d}.wav"))) for d in range(1, 10)}    # quiet digit recordings are peak-normalised
    gap = np.zeros(int(0.3 * 16000), np.float32)
    for k, pr in enumerate(prompts):
        save("real_splice", k, pr, np.concatenate([gap] + sum([[dig[d], gap] for d in pr], [])))
    for k, pr in enumerate(prompts):
        save("replay", k, pr, norm(read16(refs[k])))
    def style_of(m):
        feats = []
        for f in refs:
            x = resample_poly(read16(f), 3, 2).astype(np.float32)
            if len(x) < 12000: continue
            with torch.no_grad():
                mel = m.preprocess(x); feats.append(torch.cat([m.style_encoder(mel), m.predictor_encoder(mel)], 1))
        return torch.stack(feats).mean(0)
    def synth(cond, m):
        s = style_of(m)
        for k, (pr, ph) in enumerate(zip(prompts, phon)):
            torch.cuda.synchronize(); t = time.time()
            w = m(torch.LongTensor(m.tokenizer.encode(ph)), speed=1.0, s_prev=s)
            torch.cuda.synchronize(); dt = time.time() - t
            save(cond, k, pr, resample_poly(w.squeeze().cpu().numpy().astype(np.float32), 2, 3).astype(np.float32), dt)
        print("synth done", cond, flush=True)
    m = StyleTTS2(hf_path=a.hf, device="cuda"); synth("st2", m); del m; torch.cuda.empty_cache()
    cfg = hf_hub_download(a.hf, "config.yml")
    for e in a.ft.split(","):
        m = StyleTTS2(config_path=cfg, weights_path=f"ft/out/epoch_2nd_{int(e):05d}.pth", device="cuda")
        synth(f"st2ft_e{int(e) + 1}", m); del m; torch.cuda.empty_cache()
    knn = torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True, device="cuda")
    ms = knn.get_matching_set([torch.from_numpy(x)[None] for x in (read16(f) for f in refs) if len(x) >= 8000], vad_trigger_level=0)
    for cond, k, pr, p, _ in [i for i in items if i[0] == "st2"]:
        torch.cuda.synchronize(); t = time.time()
        y = knn.match(knn.get_features(torch.from_numpy(read16(p))[None]), ms, topk=4).cpu().numpy().astype(np.float32)
        torch.cuda.synchronize(); save("knn", k, pr, y, time.time() - t)
    print("synth done knn", flush=True)
    json.dump(items, open(OUT / "items.json", "w"))


def stage_score():
    import bimodal as B, asr_challenge as AC
    from cm_model import CM
    items = json.load(open(OUT / "items.json"))
    cal = json.load(open("../results/llr_calib.json"))["conditions"]
    G = np.load("../live/gallery_conditions.npz", allow_pickle=True)["g"].item()
    enrol = B.l2n(G["enrol_live_8s"]["voice"])
    enc = B.Encoders("data/VoxCeleb/models", "cuda"); asr = AC.ASR(); cm = CM("../results/cm_model.npz")
    L = lambda c, s: round(cal[c]["a"] * s + cal[c]["b"], 2)
    rows = []
    for cond, k, pr, p, secs in items:
        x = read16(p); txt = asr.text(x); c = cm.score(x); s = float(enc.voice(x) @ enrol)
        rows.append(dict(cond=cond, k=k, prompt="".join(map(str, pr)), text=txt, digits_ok=bool(AC.passed(pr, txt, 1)),
                         cm=round(c, 3), cm_pass=bool(c >= cm.thr), cos=round(s, 4), llr_full=L("voice_full", s),
                         llr_2s=L("voice_2s", s), dur=round(len(x) / 16000, 2), synth_s=None if secs is None else round(secs, 3)))
        print(rows[-1], flush=True)
    Path(a.res).parent.mkdir(parents=True, exist_ok=True)
    with open(f"{a.res}_items.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    mean = lambda v: round(float(np.mean(v)), 3)
    summ = {}
    for cond in dict.fromkeys(r["cond"] for r in rows):
        R = [r for r in rows if r["cond"] == cond]
        summ[cond] = dict(n=len(R), digits_ok=mean([r["digits_ok"] for r in R]), cm_pass=mean([r["cm_pass"] for r in R]),
                          llr_ok=mean([r["llr_full"] >= 2.3 for r in R]), llr_median=round(float(np.median([r["llr_full"] for r in R])), 2),
                          llr2s_ok=mean([r["llr_2s"] >= 2.3 for r in R]),
                          accept_all=mean([r["digits_ok"] and r["cm_pass"] and r["llr_full"] >= 2.3 for r in R]),
                          accept_no_cm=mean([r["digits_ok"] and r["llr_full"] >= 2.3 for r in R]),
                          dur_median=round(float(np.median([r["dur"] for r in R])), 2),
                          synth_s_median=None if R[0]["synth_s"] is None else round(float(np.median([r["synth_s"] for r in R])), 3))
    json.dump(dict(prompts=["".join(map(str, p)) for p in prompts], cm_thr=cm.thr, llr_thr=2.3, conditions=summ),
              open(f"{a.res}.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(summ, indent=1, ensure_ascii=False))


{"phon": stage_phon, "synth": stage_synth, "score": stage_score}[a.stage]()
