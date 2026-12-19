#!/usr/bin/env python3
import argparse, csv, json, random, unicodedata, zlib
from pathlib import Path
import numpy as np

VOX = Path("data/VoxCeleb/vox1_test_wav/wav")


def gen(a):
    import soundfile as sf, torch
    from holos.models import HolosTTS, VoiceEncoder
    phs = [unicodedata.normalize("NFC", l.rstrip("\n").split("\t")[3]) for l in open(a.list, encoding="utf-8")]
    model = HolosTTS("patriotyk/HolosTTS", device="cuda"); enc = VoiceEncoder("patriotyk/HolosTTS", device="cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, spk in enumerate(sorted(p.name for p in VOX.iterdir())):
        refs = random.Random(spk).sample(sorted((VOX / spk).glob("*/*.wav")), 2)
        for r_i, ref in enumerate(refs):
            todo = [out / f"{spk}_r{r_i}_s{s}.wav" for s in range(len(phs))]
            if not all(t.exists() for t in todo):
                with torch.inference_mode():
                    v = enc(str(ref))
                    for s, t in enumerate(todo):
                        torch.manual_seed(zlib.crc32(f"{spk}_{r_i}_{s}".encode()))
                        sf.write(t, model.generate(phs[s], voice=v, speed=1.0).squeeze().cpu().numpy(), 24000)
            rows += [(spk, r_i, s, str(t)) for s, t in enumerate(todo)]
        print(f"{n} {spk}", flush=True)
    with open(out / "list.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["spk", "ref", "sent", "path"]); w.writerows(rows)
    print("GEN_DONE", len(rows))


def eval_(a):
    import bimodal as B
    from voice_short import make_encoder, l2n
    rows = list(csv.DictReader(open(Path(a.data) / "list.csv")))
    spk = np.array([r["spk"] for r in rows]); ref = np.array([int(r["ref"]) for r in rows]); snt = np.array([int(r["sent"]) for r in rows])
    audio = [B.read_audio(r["path"]) for r in rows]
    same_spk = spk[:, None] == spk[None]; same_txt = snt[:, None] == snt[None]; diff_ref = ref[:, None] != ref[None]
    iu = np.triu(np.ones((len(rows),) * 2, bool), 1)
    groups = {"impostor_same_text": iu & ~same_spk & same_txt, "impostor_diff_text": iu & ~same_spk & ~same_txt,
              "genuine_same_text": iu & same_spk & diff_ref & same_txt, "genuine_diff_text": iu & same_spk & diff_ref & ~same_txt}
    res = {}
    for e in a.encoders.split(","):
        f = make_encoder(e)
        name = Path(e).name
        for crop in ("full", "2s"):
            X = []
            for x in audio:
                if crop == "2s" and len(x) > 32000:
                    s = (len(x) - 32000) // 2; x = x[s:s + 32000]
                X.append(np.asarray(f(x), np.float32).reshape(-1))
            X = l2n(np.stack(X)); S = X @ X.T
            g = {k: S[m] for k, m in groups.items()}
            thr = np.percentile(np.concatenate([g["genuine_same_text"], g["genuine_diff_text"]]), 5)
            r = {k: {"n": int(v.size), "mean": round(float(v.mean()), 3), "pass_at_gen95": round(float(np.mean(v >= thr)), 4)} for k, v in g.items()}
            r["shift_impostor_same_minus_diff"] = round(r["impostor_same_text"]["mean"] - r["impostor_diff_text"]["mean"], 3)
            r["gap_genuine_minus_impostor_diff"] = round(r["genuine_diff_text"]["mean"] - r["impostor_diff_text"]["mean"], 3)
            res[f"{name}/{crop}"] = r
            print(name, crop, json.dumps(r), flush=True)
    json.dump(res, open(f"{a.out}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "eval"])
    ap.add_argument("--out"); ap.add_argument("--data"); ap.add_argument("--encoders")
    ap.add_argument("--list", default="list8.tsv")
    a = ap.parse_args()
    gen(a) if a.cmd == "gen" else eval_(a)
