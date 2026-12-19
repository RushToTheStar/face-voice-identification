import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def _l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def load_face(d, min_id_sim=0.3):
    """d: directory, or several directories separated by commas (e.g. face_dev,face_extra)."""
    cols = defaultdict(list)
    files = [f for x in str(d).split(",") for f in sorted(Path(x).glob("*.npz"))]
    for f in files:
        z = np.load(f)
        keep = z["ok"] & (np.nan_to_num(z["id_sim"], nan=-1) >= min_id_sim)
        n = int(keep.sum())
        cols["spk"].append(np.array([f.stem] * n))
        for k in ("yt", "utt", "emb", "yaw", "pitch", "roll", "id_sim", "face_px"):
            cols[k].append(z[k][keep])
    if not cols:
        raise FileNotFoundError(f"no face npz in {d}")
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["emb"] = _l2n(out["emb"].astype(np.float32))
    return out


def load_voice(path):
    """path: npz, or several npz separated by commas (concatenated)."""
    parts = []
    for p in str(path).split(","):
        z = np.load(p)
        key = z["key"]
        parts.append({"spk": z["spk"], "yt": z["yt"], "utt": np.array([k.split("/")[-1] for k in key]),
                      "gender": z["gender"], "emb": _l2n(z["emb"].astype(np.float32))})
    return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}


def load_parts(path, scheme, seed):
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["spk"], r["yt"]): r["part"] for r in csv.DictReader(f)
                if r["scheme"] == scheme and int(r["seed"]) == int(seed)}


def assign(data, parts):
    return np.array([parts.get((s, y), "") for s, y in zip(data["spk"], data["yt"])])


def by_utt(data):
    g = defaultdict(list)
    for i, k in enumerate(zip(data["spk"], data["yt"], data["utt"])):
        g[k].append(i)
    keys = sorted(g)
    out = {"spk": np.array([k[0] for k in keys]), "yt": np.array([k[1] for k in keys]),
           "utt": np.array([k[2] for k in keys]),
           "emb": _l2n(np.stack([data["emb"][g[k]].mean(0) for k in keys]))}
    if "yaw" in data:
        out["yaw"] = np.array([np.nanmean(np.abs(data["yaw"][g[k]])) for k in keys])
    return out
