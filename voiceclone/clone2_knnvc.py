import argparse
from pathlib import Path
import torch, numpy as np, soundfile as sf
from scipy.signal import resample_poly
from math import gcd

def load16(p):
    x, sr = sf.read(str(p), dtype='float32')
    if x.ndim > 1: x = x.mean(1)
    if sr != 16000: g = gcd(sr, 16000); x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return torch.from_numpy(x)[None]

ap = argparse.ArgumentParser()
ap.add_argument("--refs", required=True)
ap.add_argument("--src", required=True)       # list8.tsv (col 2 = wav path relative to --src-root)
ap.add_argument("--src-root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--topk", type=int, default=4)
a = ap.parse_args()
knn = torch.hub.load("bshall/knn-vc", "knn_vc", prematched=True, trust_repo=True, pretrained=True, device="cuda")
srcs = [Path(a.src_root) / l.split("\t")[1] for l in open(a.src, encoding="utf-8") if l.strip()]
tmp = Path(a.out) / "_src16k"; tmp.mkdir(parents=True, exist_ok=True)
q = []
for i, s in enumerate(srcs):           # copy + resample sources (originals are read only)
    x = load16(s); sf.write(tmp / f"{i}.wav", x[0].numpy(), 16000); q.append(x)
for sub in sorted(Path(a.refs).iterdir(), key=lambda p: (p.name == "all", len(p.name), p.name)):
    d = Path(a.out) / f"holos_knn{sub.name}"
    if (d / f"{len(q)-1}.wav").exists(): print("skip", sub.name); continue
    ms = knn.get_matching_set([w for w in (load16(f) for f in sorted(sub.glob("*.wav"))) if w.shape[1] >= 8000], vad_trigger_level=0)
    d.mkdir(parents=True, exist_ok=True)
    for k, p in enumerate(q):
        y = knn.match(knn.get_features(p), ms, topk=a.topk)
        sf.write(d / f"{k}.wav", y.cpu().numpy(), 16000)
    print("knn done", sub.name, tuple(ms.shape), flush=True)
    del ms; torch.cuda.empty_cache()
