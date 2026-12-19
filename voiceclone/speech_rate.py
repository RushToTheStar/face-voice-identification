import csv, glob, re, sys, numpy as np, soundfile as sf
V = "data/target_speaker"; VOW = re.compile(r"[аеєиіїоуюяАЕЄИІЇОУЮЯ]")
def speech_dur(f):
    x, sr = sf.read(f, dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
    h = int(sr * 0.02); e = np.array([np.sqrt(np.mean(x[i:i+h]**2) + 1e-12) for i in range(0, len(x) - h, h)])
    db = 20 * np.log10(e); on = np.where(db > db.max() - 40)[0]
    return (on[-1] - on[0] + 1) * h / sr
rows = list(csv.DictReader(open(f"{V}/prep_24k/manifest.tsv", encoding="utf-8"), delimiter="\t"))
r = [len(VOW.findall(w["text"])) / speech_dur(f"{V}/prep_24k/{w['path']}") for w in rows if w["block"] == "B" and w["text"]]
print(f"user_B  n={len(r)} median={np.median(r):.2f} p25={np.percentile(r,25):.2f} p75={np.percentile(r,75):.2f} syl/s")
txt = [l.split("\t")[2] for l in open("../list8.tsv", encoding="utf-8")]
for d in sorted(glob.glob(f"{V}/clones2/*/holos_*all")) + sorted(glob.glob(f"{V}/clones2/*/holos_*speed*")) + sorted(glob.glob(f"{V}/clones2/st2ft_quick/holos_*")):
    rr = [len(VOW.findall(txt[k])) / speech_dur(f"{d}/{k}.wav") for k in range(len(txt)) if __import__("os").path.exists(f"{d}/{k}.wav")]
    print(f"{d.split('clones2/')[1]:32s} median={np.median(rr):.2f} syl/s")
