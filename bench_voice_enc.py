#!/usr/bin/env python3
import argparse, csv, os, platform, time
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True); ap.add_argument("--models", required=True)
    ap.add_argument("--label", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--devices", default="cuda,cpu")
    ap.add_argument("--encoders", default="ecapa,ecapa-tdnn1024-LM,campplus-LM,resnet34-LM,gemini-DFresnet114-LM,resnet293-LM")
    a = ap.parse_args()
    import torch
    from voice_stage import read_audio, load_encoder
    from voice_embed_ws import WeSpeaker
    x = read_audio(a.wav)
    rows = []
    for dev in a.devices.split(","):
        for e in a.encoders.split(","):
            if e == "ecapa":
                enc = load_encoder(Path(a.models) / "ecapa", dev)

                def f(w):
                    with torch.no_grad():
                        r = enc.encode_batch(torch.from_numpy(w)[None].to(dev)).squeeze().cpu().numpy()
                    return r
            else:
                f = WeSpeaker(str(Path(a.models) / "wespeaker" / e), dev)
            for sec in (1, 2, 4):
                n = sec * 16000
                w = np.tile(x, int(np.ceil(n / len(x))))[:n].astype(np.float32)
                for _ in range(3):
                    f(w)
                ts = []
                for _ in range(a.reps):
                    t = time.perf_counter(); f(w); ts.append((time.perf_counter() - t) * 1000)
                r = {"label": a.label, "device": dev, "encoder": e, "seconds": sec, "ms_median": round(float(np.median(ts)), 1),
                     "ms_p95": round(float(np.percentile(ts, 95)), 1), "host": platform.node(),
                     "hw": torch.cuda.get_device_name(0) if dev == "cuda" else (platform.processor() or "cpu"),
                     "threads": torch.get_num_threads() if dev == "cpu" else ""}
                print(r, flush=True); rows.append(r)
            del f
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); new and w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
