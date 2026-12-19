#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np

BASE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
A2F = "FoivosPar/Arc2Face"
REPO = Path(__file__).resolve().parent / "third_party" / "Arc2Face"


def download(models):
    from huggingface_hub import hf_hub_download, snapshot_download
    m = Path(models)
    for f in ["arc2face/config.json", "arc2face/diffusion_pytorch_model.safetensors",
              "encoder/config.json", "encoder/pytorch_model.bin"]:
        hf_hub_download(A2F, f, local_dir=m / "arc2face")
    hf_hub_download(A2F, "arcface.onnx", local_dir=m / "insightface" / "models" / "antelopev2")
    # only the parts of SD-1.5 Arc2Face does not replace (UNet and text encoder come from Arc2Face)
    snapshot_download(BASE, local_dir=m / "sd15", allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*",
                                                                 "feature_extractor/*", "vae/config.json",
                                                                 "vae/diffusion_pytorch_model.safetensors"])
    print(f"weights -> {m}; Arc2Face code: git clone https://github.com/foivospar/Arc2Face {REPO}")


def load_pipeline(models, device):
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel
    sys.path.insert(0, str(REPO))
    from arc2face import CLIPTextModelWrapper
    dt = torch.float16 if device == "cuda" else torch.float32
    m = Path(models)
    enc = CLIPTextModelWrapper.from_pretrained(m / "arc2face", subfolder="encoder", torch_dtype=dt)
    unet = UNet2DConditionModel.from_pretrained(m / "arc2face", subfolder="arc2face", torch_dtype=dt)
    pipe = StableDiffusionPipeline.from_pretrained(m / "sd15", text_encoder=enc, unet=unet, torch_dtype=dt,
                                                   safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe.to(device)


def render(pipe, emb, n, steps, guidance, seed, device):
    import torch
    from arc2face import project_face_embs
    e = torch.tensor(np.asarray(emb, np.float32)[None], dtype=pipe.unet.dtype, device=device)
    e = e / torch.norm(e, dim=1, keepdim=True)
    pe = project_face_embs(pipe, e)
    g = torch.Generator(device=device).manual_seed(seed)
    return pipe(prompt_embeds=pe, num_inference_steps=steps, guidance_scale=guidance, num_images_per_prompt=n,
                generator=g).images


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="render one random embedding, few steps")
    ap.add_argument("--emb")
    ap.add_argument("--keys", nargs="*")
    ap.add_argument("--out", default="synth")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num", type=int, default=4)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--guidance", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.download:
        return download(a.models)
    import torch
    torch.set_num_threads(a.threads)
    pipe = load_pipeline(a.models, a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        import time
        t = time.time()
        img = render(pipe, np.random.default_rng(0).normal(size=512), 1, 4, a.guidance, 0, a.device)[0]
        img.save(out / "smoke.png")
        print(f"smoke ok: {img.size} in {time.time() - t:.0f} s -> {out / 'smoke.png'}")
        return
    z = np.load(a.emb)
    keys = list(z["key"])
    sel = a.keys or keys
    for k in sel:
        i = keys.index(k)
        stem = str(k).replace("/", "__")
        if (out / f"{stem}__{a.num - 1}.png").exists():
            continue
        for j, img in enumerate(render(pipe, z["emb"][i], a.num, a.steps, a.guidance, a.seed, a.device)):
            img.save(out / f"{stem}__{j}.png")
        print(f"{k}: {a.num} images", flush=True)


if __name__ == "__main__":
    main()
