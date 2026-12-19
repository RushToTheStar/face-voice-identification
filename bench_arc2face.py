#!/usr/bin/env python3
import argparse, csv, platform, time
from pathlib import Path
import numpy as np, torch
import arc2face_synth as A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--dtype", default="fp16")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    dev = a.device
    sync = (lambda: torch.cuda.synchronize()) if dev == "cuda" else (lambda: None)
    if dev == "cpu":
        pipe = A.load_pipeline(a.models, "cpu")
    elif a.offload:      # build on the CPU (fp32 there) and let accelerate move one sub-model at a time to the GPU
        pipe = A.load_pipeline(a.models, "cpu")
        pipe = pipe.to(torch.float16) if a.dtype == "fp16" else pipe
        pipe.enable_model_cpu_offload()
    else:
        pipe = A.load_pipeline(a.models, "cuda")
        if a.dtype == "fp32":
            pipe = pipe.to(torch.float32)
    pipe.enable_attention_slicing()
    load_s = time.time() - t0
    e = np.random.default_rng(0).standard_normal(512).astype(np.float32)
    A.render(pipe, e, 1, a.steps, 3.0, 0, dev if not a.offload else "cuda")            # warm-up
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    ts = []
    for i in range(a.reps):
        sync(); t = time.time()
        A.render(pipe, e, 1, a.steps, 3.0, i, dev if not a.offload else "cuda")[0].save(f"/tmp/a2f_bench_{a.label}_{i}.png")
        sync(); ts.append(time.time() - t)
    row = {"label": a.label, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else platform.processor() or "cpu", "dtype": "fp32" if dev == "cpu" else a.dtype, "offload": a.offload, "steps": a.steps,
           "load_s": round(load_s, 1), "s_per_image_median": round(float(np.median(ts)), 2), "s_min": round(min(ts), 2),
           "s_max": round(max(ts), 2), "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20) if dev == "cuda" else 0, "host": platform.node()}
    new = not Path(a.out).exists()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row)); new and w.writeheader(); w.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
