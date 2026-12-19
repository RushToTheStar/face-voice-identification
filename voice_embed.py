#!/usr/bin/env python3
import os
import argparse
import csv
import time
from pathlib import Path

import numpy as np


def load_done(path):
    if not Path(path).exists():
        return {}
    z = np.load(path, allow_pickle=False)
    cols = {f: z[f] for f in ("spk", "yt", "gender", "emb", "seconds")}   # read each array ONCE (z[f] re-reads the zip)
    return {k: {f: c[i] for f, c in cols.items()} for i, k in enumerate(z["key"])}


def save(path, done):
    keys = sorted(done)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp.npz"
    np.savez(tmp, key=np.array(keys), spk=np.array([done[k]["spk"] for k in keys]),
             yt=np.array([done[k]["yt"] for k in keys]), gender=np.array([done[k]["gender"] for k in keys]),
             emb=np.stack([done[k]["emb"] for k in keys]).astype(np.float32) if keys else np.zeros((0, 192), np.float32),
             seconds=np.array([done[k]["seconds"] for k in keys], dtype=np.float32))
    with open(tmp, "rb") as f:                  # flush to disk before the swap, so that an interrupted
        os.fsync(f.fileno())                     # save cannot corrupt the output file
    Path(tmp).replace(path)
    dfd = os.open(str(Path(path).parent), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def crop(x, max_sec, sr=16000):
    """Keep the middle max_sec seconds (bounds CPU time; VoxCeleb utterances are 4-20 s, a few are longer)."""
    n = int(max_sec * sr)
    if len(x) <= n:
        return x
    s = (len(x) - n) // 2
    return x[s:s + n]


def short_crop(x, sec, key, sr=16000):
    """Incomplete-voice scenario: a random (but reproducible per file) window of `sec` seconds."""
    import zlib
    n = int(sec * sr)
    if len(x) <= n:
        return x
    s = np.random.default_rng(zlib.crc32(str(key).encode())).integers(0, len(x) - n + 1)
    return x[s:s + n]


def run(a, encode=None):
    with open(a.utterances, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = load_done(a.out)
    todo = [r for r in rows if f"{r['spk']}/{r['yt']}/{r['utt']}" not in done]
    print(f"{len(rows)} utterances, {len(done)} already embedded, {len(todo)} to do", flush=True)
    if encode is None:
        import torch
        from voice_stage import load_encoder, read_audio
        torch.set_num_threads(a.threads)
        dev = getattr(a, "device", "cpu")
        enc = load_encoder(a.cache, dev)

        def encode(path):
            x = crop(read_audio(path), a.max_sec)
            if getattr(a, "crop_sec", 0):
                x = short_crop(x, a.crop_sec, path)
            with torch.no_grad():
                e = enc.encode_batch(torch.from_numpy(x)[None].to(dev)).squeeze().cpu().numpy()
            return e, len(x) / 16000
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        try:
            e, sec = encode(r["wav"])
        except Exception as ex:
            print(f"!! {r['wav']}: {ex}", flush=True)
            continue
        e = np.asarray(e, np.float32)
        done[f"{r['spk']}/{r['yt']}/{r['utt']}"] = {"spk": r["spk"], "yt": r["yt"], "gender": r.get("gender", ""),
                                                    "emb": e / (np.linalg.norm(e) + 1e-9), "seconds": sec}
        if i % a.save_every == 0:
            save(a.out, done)
            print(f"[{i}/{len(todo)}] {(time.time() - t0) / i:.2f} s/utt -> {a.out}", flush=True)
    save(a.out, done)
    print(f"done: {len(done)} embeddings, {len({d['spk'] for d in done.values()})} speakers -> {a.out}")


def selftest():
    import tempfile
    rng = np.random.default_rng(0)
    assert len(crop(np.zeros(16000 * 30), 20)) == 16000 * 20 and len(crop(np.zeros(100), 20)) == 100
    with tempfile.TemporaryDirectory() as d:
        utt = Path(d) / "u.csv"
        with open(utt, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["spk", "gender", "set", "yt", "utt", "wav"])
            w.writeheader()
            for s in range(3):
                for u in range(4):
                    w.writerow({"spk": f"id{s}", "gender": "m", "set": "dev", "yt": f"y{s}", "utt": f"{u:05d}",
                                "wav": f"{d}/id{s}_{u}.wav"})
        calls = []

        def fake(path):
            calls.append(path)
            if path.endswith("id2_3.wav"):
                raise IOError("broken file")
            return rng.normal(size=192), 5.0
        a = argparse.Namespace(utterances=str(utt), out=f"{d}/v.npz", save_every=5, max_sec=20)
        run(a, encode=fake)
        z = np.load(a.out)
        assert len(z["key"]) == 11 and z["emb"].shape == (11, 192)
        assert np.allclose(np.linalg.norm(z["emb"], axis=1), 1, atol=1e-5)
        calls.clear()
        run(a, encode=fake)  # resume: only the broken one is retried
        assert len(calls) == 1, calls
    x = np.arange(16000 * 10, dtype=np.float32)
    a1, a2, b = short_crop(x, 1.0, "f1"), short_crop(x, 1.0, "f1"), short_crop(x, 1.0, "f2")
    assert len(a1) == 16000 and np.array_equal(a1, a2) and not np.array_equal(a1, b)
    assert len(short_crop(x[:8000], 1.0, "f")) == 8000
    print("selftest ok: resumable, normalised, broken files skipped, reproducible short crops")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--utterances", default="utterances.csv")
    ap.add_argument("--out", default="voice.npz")
    ap.add_argument("--cache", default="pretrained_ecapa")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-sec", type=float, default=20.0)
    ap.add_argument("--crop-sec", type=float, default=0, help="random window of this length (short-voice scenario)")
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    ap.add_argument("--save-every", type=int, default=500)
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    run(a)


if __name__ == "__main__":
    main()
