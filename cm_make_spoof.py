#!/usr/bin/env python3
import argparse, csv, random, unicodedata
from pathlib import Path
import numpy as np, soundfile as sf, torch

VOX = Path("data/VoxCeleb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-train", type=int, default=600)
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--meta", default="data/tts/metadata.csv")
    a = ap.parse_args()
    rnd = random.Random(0)
    sents = [unicodedata.normalize("NFC", l.rstrip("\n").split("|")[2]) for l in open(a.meta, encoding="utf-8")]
    sents = [s for s in sents if 40 <= len(s) <= 160]
    dev = sorted(p.name for p in (VOX / "vox1_dev_wav" / "wav").iterdir())
    test = sorted(p.name for p in (VOX / "vox1_test_wav" / "wav").iterdir())
    rnd.shuffle(dev)
    splits = {"train": dev[:a.n_train], "val": dev[a.n_train:a.n_train + a.n_val], "test": test}
    from holos.models import HolosTTS, VoiceEncoder
    dev_ = "cuda"
    model = HolosTTS("patriotyk/HolosTTS", device=dev_)
    enc = VoiceEncoder("patriotyk/HolosTTS", device=dev_)
    out = Path(a.out)
    rows = []
    for split, spks in splits.items():
        root = VOX / ("vox1_test_wav" if split == "test" else "vox1_dev_wav") / "wav"
        (out / "spoof" / split).mkdir(parents=True, exist_ok=True)
        for n, spk in enumerate(spks):
            wavs = sorted((root / spk).glob("*/*.wav"))
            if len(wavs) < a.k + 1:
                continue
            r2 = random.Random(f"{split}/{spk}")
            pick = r2.sample(wavs, a.k + 1)
            ref, bona = pick[0], pick[1:]
            rows += [(split, "bona", spk, str(b)) for b in bona]
            todo = [out / "spoof" / split / f"{spk}_{i}.wav" for i in range(a.k)]
            if not all(t.exists() for t in todo):
                with torch.inference_mode():
                    v = enc(str(ref))
                    for t in todo:
                        au = model.generate(r2.choice(sents), voice=v, speed=r2.uniform(0.9, 1.1))
                        sf.write(t, au.squeeze().cpu().numpy(), 24000)
            rows += [(split, "spoof", spk, str(t)) for t in todo]
            if n % 50 == 0:
                print(f"{split} {n}/{len(spks)}", flush=True)
    with open(out / "list.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["split", "label", "spk", "path"]); w.writerows(rows)
    print("SPOOF_DONE", len(rows), flush=True)


if __name__ == "__main__":
    main()
