#!/usr/bin/env python3
import csv, os
W = "data/VoxCeleb/vox1_dev_wav/wav"
have = set()
for f in ("utterances.csv", "utterances_extra.csv", "utterances_extra2.csv", "utterances_extra3.csv"):
    have |= {(r["spk"], r["yt"], r["utt"]) for r in csv.DictReader(open(f, newline="", encoding="utf-8"))}
gender = {r[0]: r[2] for r in csv.reader(open("data/VoxCeleb/vox1_meta.csv", encoding="utf-8"), delimiter="\t") if r and r[0].startswith("id")}
rows = []
for spk in sorted(os.listdir(W)):
    for yt in sorted(os.listdir(f"{W}/{spk}")):
        for e in os.scandir(f"{W}/{spk}/{yt}"):
            utt = e.name[:-4]
            if e.name.endswith(".wav") and (spk, yt, utt) not in have:
                rows.append({"spk": spk, "gender": gender.get(spk, ""), "set": "dev", "yt": yt, "utt": utt, "wav": e.path,
                             "offset": "", "duration": f"{max(0.0, (e.stat().st_size - 44) / 32000):.3f}", "score": "",
                             "frame0": "", "frame1": "", "av_offset": ""})
rows.sort(key=lambda r: (r["spk"], r["yt"], r["utt"]))
with open("utterances_rest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
d = [float(r["duration"]) for r in rows]
print(f"{len(rows)} utterances, {len({(r['spk'], r['yt']) for r in rows})} videos, {len({r['spk'] for r in rows})} speakers, "
      f"{sum(d) / 3600:.1f} h, median {sorted(d)[len(d) // 2]:.1f} s; already listed {len(have)}")
