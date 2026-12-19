import argparse, csv, os, random
import soundfile as sf
from scipy.signal import resample_poly

ap = argparse.ArgumentParser()
ap.add_argument("--prep", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--amounts", default="10,30,60,180,600,0")   # seconds, 0 = all
a = ap.parse_args()
rows = [r for r in csv.DictReader(open(os.path.join(a.prep, "manifest.tsv"), encoding="utf-8"), delimiter="\t")
        if r["block"] in ("B", "V")]
random.Random(0).shuffle(rows)
for amt in map(int, a.amounts.split(",")):
    name = "all" if amt == 0 else f"{amt}s"
    d = os.path.join(a.out, name); os.makedirs(d, exist_ok=True)
    tot, used = 0.0, []
    for r in rows:
        if amt and tot >= amt: break
        x, sr = sf.read(os.path.join(a.prep, r["path"]))
        sf.write(os.path.join(d, f"{r['source']}_{r['id']}.wav"), resample_poly(x, 2, 3), 16000)
        tot += len(x) / sr; used.append(r["path"])
    open(os.path.join(d, "list.txt"), "w").write("\n".join(used) + "\n")
    print(name, len(used), "files", round(tot, 1), "s", flush=True)
