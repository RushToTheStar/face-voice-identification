#!/usr/bin/env python3
import argparse, glob
import numpy as np
import voice_embed as VE


class WeSpeaker:
    def __init__(self, model_dir, device="cuda"):
        import torch  # noqa: F401  (loads the CUDA libraries that onnxruntime's CUDA provider needs)
        import onnxruntime as ort
        if device == "cuda" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()          # CUDA/cuDNN from the nvidia-* pip wheels (as in face_embed.py)
        prov = ([("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})] if device == "cuda" else []) + ["CPUExecutionProvider"]   # inputs vary in length: no exhaustive per-shape search
        so = ort.SessionOptions(); so.log_severity_level = 3
        self.s = ort.InferenceSession(glob.glob(f"{model_dir}/*.onnx")[0], so, providers=prov)
        self.inp = self.s.get_inputs()[0].name
        print('providers:', self.s.get_providers(), flush=True)

    def fbank(self, x, sr=16000):
        import torch, torchaudio.compliance.kaldi as K
        w = torch.from_numpy(np.asarray(x, np.float32) * (1 << 15))[None]
        f = K.fbank(w, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0, sample_frequency=sr, window_type="hamming")
        return (f - f.mean(0, keepdim=True)).numpy()

    floor_sec = False   # True: trim to whole seconds (onnxruntime re-tunes the convolutions for every new input length;
                        # with inputs sorted by length each length is tuned once: ~0.04 s instead of ~0.7 s per call)

    def __call__(self, x):
        if self.floor_sec and len(x) >= 16000:
            x = x[:len(x) // 16000 * 16000]
        out = self.s.run(None, {self.inp: self.fbank(x)[None].astype(np.float32)})[0]
        return np.asarray(out).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--utterances", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-sec", type=float, default=20.0)
    ap.add_argument("--crop-sec", type=float, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--fast", action="store_true", help="sort the utterances by length and trim to whole seconds")
    a = ap.parse_args()
    from voice_stage import read_audio
    m = WeSpeaker(a.model, a.device)
    if a.fast:
        import csv, os, tempfile
        m.floor_sec = True
        rows = list(csv.DictReader(open(a.utterances, newline="", encoding="utf-8")))
        rows.sort(key=lambda r: int(min(float(r["duration"]), a.max_sec)))
        fd, tmp = tempfile.mkstemp(suffix=".csv"); os.close(fd)
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
        a.utterances = tmp

    def encode(path):
        x = VE.crop(read_audio(path), a.max_sec)
        if a.crop_sec:
            x = VE.short_crop(x, a.crop_sec, path)
        return m(x), len(x) / 16000
    VE.run(a, encode=encode)


if __name__ == "__main__":
    main()
