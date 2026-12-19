import glob, sys
import numpy as np, soundfile as sf
from scipy.signal import resample_poly, stft
def feats(f):
    x, sr = sf.read(f, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    clip = float(np.mean(np.abs(x) > 0.99))
    if sr != 16000: x = resample_poly(x, 16000, sr)
    fr, _, Z = stft(x, 16000, nperseg=512); P = np.abs(Z) ** 2
    e = P.sum(0); P = P[:, e > np.percentile(e, 30)]; S = P.sum(1)
    c = np.cumsum(S) / S.sum()
    flat = np.exp(np.mean(np.log(P + 1e-12), 0)) / (P.mean(0) + 1e-12)
    return [fr[np.searchsorted(c, 0.95)], S[fr >= 4000].sum() / S.sum() * 100, float(flat.mean()), clip * 100, S[fr < 300].sum() / S.sum() * 100]
print(f"{'set':28s} {'n':>3s} {'rolloff95Hz':>11s} {'hf4-8k%':>8s} {'flat':>6s} {'clip%':>6s} {'<300Hz%':>8s}")
for a in sys.argv[1:]:
    lab, g = a.split(":", 1); fs = sorted(glob.glob(g))
    if not fs: print(lab, "no files"); continue
    m = np.median([feats(f) for f in fs], 0)
    print(f"{lab:28s} {len(fs):3d} {m[0]:11.0f} {m[1]:8.2f} {m[2]:6.3f} {m[3]:6.2f} {m[4]:8.2f}")
