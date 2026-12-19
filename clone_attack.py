#!/usr/bin/env python3
import argparse, unicodedata
from pathlib import Path
import numpy as np, soundfile as sf, torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from holos.models import HolosTTS, VoiceEncoder
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = HolosTTS("patriotyk/HolosTTS", device=dev)
    enc = VoiceEncoder("patriotyk/HolosTTS", device=dev)
    phs = [unicodedata.normalize("NFC", l.rstrip("\n").split("\t")[3]) for l in open(a.list, encoding="utf-8")]
    refs = sorted(Path(a.refs).glob("*.wav"))
    # all references joined (more material for the clone)
    allp = Path(a.out) / "ref_all.wav"; allp.parent.mkdir(parents=True, exist_ok=True)
    sf.write(allp, np.concatenate([sf.read(r)[0] for r in refs]), 16000)
    for r in refs + [allp]:
        name = r.stem.replace("ref_", "")
        with torch.inference_mode():
            v = enc(str(r))
        d = Path(a.out) / f"holos_{name}"; d.mkdir(parents=True, exist_ok=True)
        np.save(d / "voice_vector.npy", v.squeeze().cpu().numpy())
        for k, ph in enumerate(phs):
            with torch.inference_mode():
                au = model.generate(ph, voice=v, speed=1.0)
            sf.write(d / f"{k}.wav", au.squeeze().cpu().numpy(), 24000)
        print("cloned", name, flush=True)
    print("CLONES_DONE")


if __name__ == "__main__":
    main()
