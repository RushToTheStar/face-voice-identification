import argparse, csv, glob, os
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfiltfilt, resample_poly

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--prompts", required=True)       # tsv: id, ..., text
ap.add_argument("--src", nargs="+", required=True, help="TAG=DIR[:PREFIX] under --root; PREFIX is added to the file ids")
ap.add_argument("--fix-ids", default="", help="ids whose text must be checked by hand")
ap.add_argument("--out", required=True)
a = ap.parse_args()

text = {}
for l in open(a.prompts, encoding="utf-8"):
    p = l.rstrip("\n").split("\t")
    if len(p) >= 3: text[p[0]] = p[2]
FIX = set(x for x in a.fix_ids.split(",") if x)
SOS = butter(4, 80, "hp", fs=48000, output="sos")

def proc(x, sr):
    assert sr == 48000
    x = x - x.mean()
    y = sosfiltfilt(SOS, x)
    hop = 480; fr = np.lib.stride_tricks.sliding_window_view(y, 960)[::hop]
    db = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    thr = max(np.percentile(db, 10) + 12, db.max() - 40)
    on = np.where(db > thr)[0]
    if len(on) == 0: return None, 0, 0
    s = max(0, on[0] * hop - 9600); e = min(len(y), on[-1] * hop + 960 + 9600)
    y = y[s:e]
    sp = db[on]; rms_db = 10 * np.log10(np.mean(10 ** (sp / 10)))
    g = 10 ** ((-23 - rms_db) / 20)
    g = min(g, 10 ** (-1 / 20) / (np.abs(y).max() + 1e-9))
    y = resample_poly(y * g, 1, 2)
    snr = np.percentile(db, 95) - np.percentile(db, 10)
    return y.astype(np.float32), rms_db, snr

rows = []
srcs = []
for s in a.src:
    tag, rest = s.split("=", 1); rel, _, pfx = rest.partition(":"); srcs.append((tag, rel, pfx))
for tag, rel, pfx in srcs:
    base = os.path.join(a.root, rel)
    for f in sorted(glob.glob(base + "/**/*.wav", recursive=True)):
        name = os.path.relpath(f, base)[:-4]
        rid = pfx + name
        x, sr = sf.read(f)
        y, lvl, snr = proc(x, sr)
        if y is None: print("EMPTY", f); continue
        o = os.path.join(a.out, tag, name + ".wav"); os.makedirs(os.path.dirname(o), exist_ok=True)
        sf.write(o, y, 24000, subtype="PCM_16")
        rows.append(dict(path=os.path.relpath(o, a.out), id=rid, block=rid[0], source=tag,
                         dur=round(len(y) / 24000, 2), in_level_db=round(lvl, 1), snr_db=round(snr, 1),
                         text_check=int(rid in FIX), text=text.get(rid, "")))
with open(os.path.join(a.out, "manifest.tsv"), "w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys(), delimiter="\t"); w.writeheader(); w.writerows(rows)
import collections
agg = collections.defaultdict(lambda: [0, 0.0])
for r in rows: agg[(r["source"], r["block"])][0] += 1; agg[(r["source"], r["block"])][1] += r["dur"]
for k, (n, d) in sorted(agg.items()): print(k, n, "files", round(d / 60, 1), "min")
print("total", len(rows), round(sum(r["dur"] for r in rows) / 60, 1), "min;",
      "no text:", sum(1 for r in rows if not r["text"]), "; text_check:", sum(r["text_check"] for r in rows))
snrs = np.array([r["snr_db"] for r in rows]); print("snr p5/50", np.percentile(snrs, [5, 50]).round(1))
