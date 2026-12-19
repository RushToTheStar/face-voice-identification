#!/usr/bin/env python3
import argparse
import csv
import os
import platform
import time
from pathlib import Path

import numpy as np

import bimodal as B


def stats(ts):
    ts = 1000 * np.array(ts)
    return {"median_ms": float(np.median(ts)), "p95_ms": float(np.percentile(ts, 95)), "mean_ms": float(ts.mean()),
            "n": len(ts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--label", required=True)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    frames = [f for f in B.read_frames(a.clip, fps=5, max_frames=20) if f is not None]
    wav = B.read_audio(a.clip)
    t0 = time.perf_counter()
    enc = B.Encoders(a.models, a.device, a.threads)
    load_s = time.perf_counter() - t0
    rows = []
    for name, px in (("face_full", None), ("face_12px", 12), ("face_8px", 8)):
        for i in range(a.warmup):
            enc.face([frames[i % len(frames)]], px)
        ts = []
        for i in range(a.reps):
            t = time.perf_counter()
            enc.face([frames[i % len(frames)]], px)
            if a.device == "cuda":
                import torch
                torch.cuda.synchronize()
            ts.append(time.perf_counter() - t)
        rows.append({"task": name, **stats(ts)})
        print(a.label, rows[-1], flush=True)
    for sec in (1.0, 2.0, 3.0):
        for i in range(a.warmup):
            enc.voice(wav, sec)
        ts = []
        for i in range(a.reps):
            t = time.perf_counter()
            enc.voice(wav, sec)
            ts.append(time.perf_counter() - t)
        rows.append({"task": f"voice_{sec:.0f}s", **stats(ts)})
        print(a.label, rows[-1], flush=True)
    info = {"label": a.label, "device": a.device, "threads": a.threads, "host": platform.node(),
            "cpu": platform.processor() or platform.machine(), "load_s": round(load_s, 2), "frame": f"{frames[0].shape[1]}x{frames[0].shape[0]}"}
    info["gpu"], info["torch_peak_mb"] = "", ""
    if a.device == "cuda":
        import torch
        info["gpu"] = torch.cuda.get_device_name(0)
        info["torch_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    new = not Path(a.out).exists()
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(info) + ["task", "median_ms", "p95_ms", "mean_ms", "n"], extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({**info, **r})
    print(info)


if __name__ == "__main__":
    main()
