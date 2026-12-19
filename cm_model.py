#!/usr/bin/env python3
import argparse, csv, json
import numpy as np

SR, WIN = 16000, 64000


def windows(x, n=3):
    if len(x) < WIN:
        x = np.tile(x, int(np.ceil(WIN / max(len(x), 1))))[:WIN]
    starts = list(range(0, len(x) - WIN + 1, WIN))[:n] or [0]
    return [x[s:s + WIN] for s in starts]


class CM:
    def __init__(self, path, device="cuda", name="microsoft/wavlm-base-plus"):
        import torch
        from transformers import AutoFeatureExtractor, WavLMModel
        z = np.load(path)
        self.layer, self.thr = int(z["layer"]), float(z["thr"])
        self.mean, self.scale, self.coef, self.b = z["mean"], z["scale"], z["coef"], float(z["intercept"])
        self.torch, self.device = torch, device
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.m = WavLMModel.from_pretrained(name).to(device).eval()

    def score(self, wav):
        inp = self.fe(windows(np.asarray(wav, np.float32)), sampling_rate=SR, return_tensors="pt", padding=True)
        with self.torch.no_grad():
            h = self.m(inp["input_values"].to(self.device), output_hidden_states=True).hidden_states[self.layer]
        f = h.mean(1).mean(0).cpu().numpy()
        return float(((f - self.mean) / self.scale) @ self.coef + self.b)


def fit(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    res = json.load(open(a.res))
    L = int(res["layer"])
    F = np.load(a.cache, allow_pickle=True)["f"].item()
    items = [r for r in csv.DictReader(open(a.list)) if r["split"] == "train"]
    X = np.stack([F[(r["path"], k)][L] for r in items for k in ("deg", "clean")]).astype(np.float32)
    y = np.array([r["label"] == "bona" for r in items for k in ("deg", "clean")], int)
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(C=0.1, max_iter=3000).fit(sc.transform(X), y)
    np.savez(a.out, layer=L, thr=float(res["thr_eer"]), mean=sc.mean_.astype(np.float32), scale=sc.scale_.astype(np.float32),
             coef=lr.coef_[0].astype(np.float32), intercept=float(lr.intercept_[0]))
    print(f"saved {a.out}: layer {L}, threshold {res['thr_eer']:.3f} (val EER point)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit"])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    fit(ap.parse_args())
