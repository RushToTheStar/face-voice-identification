import argparse, unicodedata
from pathlib import Path
import numpy as np, soundfile as sf, torch

ap = argparse.ArgumentParser()
ap.add_argument("--refs", required=True)      # dir with <amt>/ subdirs (16 kHz)
ap.add_argument("--list", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
from holos.models import HolosTTS, VoiceEncoder
dev = "cuda"
model = HolosTTS("patriotyk/HolosTTS", device=dev)
enc = VoiceEncoder("patriotyk/HolosTTS", device=dev)
phs = [unicodedata.normalize("NFC", l.rstrip("\n").split("\t")[3]) for l in open(a.list, encoding="utf-8")]
tmp = Path(a.out) / "_tmp"; tmp.mkdir(parents=True, exist_ok=True)
for sub in sorted(Path(a.refs).iterdir(), key=lambda p: (p.name == "all", len(p.name), p.name)):
    d = Path(a.out) / f"holos_{sub.name}"
    if (d / f"{len(phs)-1}.wav").exists(): print("skip", sub.name); continue
    xs = [sf.read(f)[0] for f in sorted(sub.glob("*.wav"))]
    chunks, cur = [], []
    for x in xs:
        cur.append(x)
        if sum(map(len, cur)) >= 60 * 16000: chunks.append(np.concatenate(cur)); cur = []
    if cur: chunks.append(np.concatenate(cur))
    vs = []
    for i, c in enumerate(chunks):
        p = tmp / f"c{i}.wav"; sf.write(p, c, 16000)
        with torch.inference_mode(): vs.append(enc(str(p)))
    v = torch.stack(vs).mean(0) if len(vs) > 1 else vs[0]
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "voice_vector.npy", v.squeeze().cpu().numpy())
    for k, ph in enumerate(phs):
        with torch.inference_mode(): au = model.generate(ph, voice=v, speed=1.0)
        sf.write(d / f"{k}.wav", au.squeeze().cpu().numpy(), 24000)
    print("holos done", sub.name, len(chunks), "chunks", flush=True)
