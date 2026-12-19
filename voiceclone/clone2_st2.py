import argparse, sys, unicodedata
from pathlib import Path
import numpy as np, soundfile as sf, torch
from scipy.signal import resample_poly

ap = argparse.ArgumentParser()
ap.add_argument("--refs", required=True)      # <amt>/ subdirs, 16 kHz
ap.add_argument("--list", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--hf", default="patriotyk/styletts2_ukrainian_multispeaker_istftnet")
ap.add_argument("--weights", default="")      # fine-tuned epoch_2nd_*.pth (config from --hf)
ap.add_argument("--tag", default="st2")
ap.add_argument("--only", default="")        # comma list of ref sets
ap.add_argument("--device", default="cuda")
ap.add_argument("--n", type=int, default=0)  # only the first n sentences (quick listening check)
a = ap.parse_args()
from styletts2_inference.models import StyleTTS2
if a.weights:
    from huggingface_hub import hf_hub_download
    m = StyleTTS2(config_path=hf_hub_download(a.hf, "config.yml"), weights_path=a.weights, device=a.device)
else:
    m = StyleTTS2(hf_path=a.hf, device=a.device)
phs = [unicodedata.normalize("NFC", l.rstrip("\n").split("\t")[3]) for l in open(a.list, encoding="utf-8")]
if a.n: phs = phs[:a.n]
for sub in sorted(Path(a.refs).iterdir(), key=lambda p: (p.name == "all", len(p.name), p.name)):
    if a.only and sub.name not in a.only.split(","): continue
    d = Path(a.out) / f"holos_{a.tag}{sub.name}"
    if (d / f"{len(phs)-1}.wav").exists(): print("skip", sub.name); continue
    feats = []
    for f in sorted(sub.glob("*.wav")):
        x, sr = sf.read(f, dtype="float32")
        x = resample_poly(x, 3, 2).astype(np.float32)          # 16 -> 24 kHz
        if len(x) < 12000: continue
        with torch.no_grad():
            mel = m.preprocess(x)
            feats.append(torch.cat([m.style_encoder(mel), m.predictor_encoder(mel)], 1))
    style = torch.stack(feats).mean(0)
    d.mkdir(parents=True, exist_ok=True); torch.save(style.cpu(), d / "style.pt")
    for k, ph in enumerate(phs):
        toks = torch.LongTensor(m.tokenizer.encode(ph))
        wav = m(toks, speed=1.0, s_prev=style)
        sf.write(d / f"{k}.wav", wav.squeeze().cpu().numpy().astype(np.float32), 24000)
    print(a.tag, "done", sub.name, len(feats), "utts", flush=True)
