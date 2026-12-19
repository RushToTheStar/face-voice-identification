#!/usr/bin/env python3
import argparse
import csv
import random
import subprocess
import sys
import time
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

SR = 16000


# ---------------------------------------------------------------- csv helpers
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_meta(path):
    """vox1_meta.csv is tab separated: VoxCeleb1 ID, VGGFace1 ID, Gender, Nationality, Set."""
    meta = {}
    with open(path, newline="", encoding="utf-8") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = "\t" if "\t" in sample else ","
        for r in csv.reader(f, delimiter=delim):
            if not r or not r[0].strip().startswith("id"):
                continue
            r = [c.strip() for c in r]
            meta[r[0]] = {"name": r[1], "gender": r[2].lower(), "nat": r[3], "set": r[4].lower()}
    return meta


# ---------------------------------------------------------------- scan
def cmd_scan(a):
    meta = read_meta(a.meta)
    rows = []
    for root in a.wav:
        for spk in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            m = meta.get(spk.name, {"name": "?", "gender": "?", "set": "?"})
            for yt in sorted(p for p in spk.iterdir() if p.is_dir()):
                n = len(list(yt.glob("*.wav")))
                rows.append({"spk": spk.name, "set": m["set"], "gender": m["gender"], "name": m["name"],
                             "yt": yt.name, "n_utt": n, "wav_dir": str(yt).replace("\\", "/")})
    write_csv(a.out, rows, ["spk", "set", "gender", "name", "yt", "n_utt", "wav_dir"])
    spk = {(r["spk"], r["set"], r["gender"]) for r in rows}
    by = defaultdict(int)
    for _, s, g in spk:
        by[(s, g)] += 1
    print(f"{len(spk)} speakers, {len(rows)} videos, {sum(r['n_utt'] for r in rows)} utterances -> {a.out}")
    for k in sorted(by):
        print(f"  set={k[0]} gender={k[1]}: {by[k]} speakers")


# ---------------------------------------------------------------- check
def probe(yt, cookies):
    """-> dict(status, duration, height). status: ok | dead | error:<msg>"""
    import yt_dlp
    opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    if cookies:
        opts["cookiesfrombrowser"] = (cookies,)
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            info = y.extract_info(f"https://www.youtube.com/watch?v={yt}", download=False)
        hs = [f.get("height") or 0 for f in info.get("formats", []) if f.get("vcodec") not in (None, "none")]
        return {"status": "ok", "duration": info.get("duration") or 0, "height": max(hs) if hs else 0}
    except Exception as e:
        msg = str(e).lower()
        dead = any(k in msg for k in ("unavailable", "private", "removed", "terminated", "copyright",
                                      "does not exist", "not available"))
        return {"status": "dead" if dead else "error:" + str(e).splitlines()[0][:120], "duration": 0, "height": 0}


def load_alive(path):
    return {r["yt"]: r for r in read_csv(path)} if Path(path).exists() else {}


def speakers_of(inv, set_name):
    spk = defaultdict(list)
    for r in inv:
        if set_name in ("all", r["set"]):
            spk[(r["spk"], r["gender"])].append(r["yt"])
    return spk


def n_alive(vids, alive):
    return sum(1 for v in vids if alive.get(v, {}).get("status") == "ok")


def cmd_check(a):
    inv = read_csv(a.inventory)
    alive = load_alive(a.alive)
    spk = speakers_of(inv, a.set)
    order = sorted(spk.items())
    random.Random(a.seed).shuffle(order)
    need = a.per_gender + a.reserve
    got = defaultdict(int)
    fields = ["yt", "status", "duration", "height"]
    for (s, g), vids in order:
        if not a.all and got[g] >= need and all(got[x] >= need for x in ("m", "f")):
            break
        if not a.all and got[g] >= need:
            continue
        for v in vids:
            if v in alive and not alive[v]["status"].startswith("error"):
                continue
            alive[v] = {"yt": v, **probe(v, a.cookies)}
            print(f"{s} {g} {v}: {alive[v]['status']}", flush=True)
            time.sleep(a.sleep)
        write_csv(a.alive, alive.values(), fields)  # save after every speaker (resumable)
        k = n_alive(vids, alive)
        if k >= a.min_alive:
            got[g] += 1
        print(f"== {s} ({g}): {k}/{len(vids)} alive; qualified m={got['m']} f={got['f']} (need {need})", flush=True)
    st = defaultdict(int)
    for r in alive.values():
        st[r["status"].split(":")[0]] += 1
    print(f"alive cache: {dict(st)} -> {a.alive}")


# ---------------------------------------------------------------- pick
def cmd_pick(a):
    inv = read_csv(a.inventory)
    alive = load_alive(a.alive)
    spk = speakers_of(inv, a.set)
    ok = defaultdict(list)
    for (s, g), vids in spk.items():
        k = n_alive(vids, alive)
        if k >= a.min_alive:
            ok[g].append((s, k))
    chosen = []
    for g in ("m", "f"):
        cand = sorted(ok[g])
        random.Random(a.seed).shuffle(cand)
        take = cand if a.per_gender <= 0 else cand[:a.per_gender]
        if a.per_gender > 0 and len(take) < a.per_gender:
            print(f"!! only {len(take)} '{g}' speakers with >= {a.min_alive} live videos (run check further)")
        chosen += [(s, g) for s, _ in take]
    chosen_set = {s for s, _ in chosen}
    rows = [r for r in inv if r["spk"] in chosen_set and alive.get(r["yt"], {}).get("status") == "ok"]
    write_csv(a.out, rows, list(inv[0].keys()))
    print(f"picked {len(chosen_set)} speakers "
          f"(m={sum(g == 'm' for _, g in chosen)}, f={sum(g == 'f' for _, g in chosen)}), "
          f"{len(rows)} live videos, {sum(int(r['n_utt']) for r in rows)} utterances -> {a.out}")


# ---------------------------------------------------------------- download
def video_path(videos, yt):
    hits = sorted(Path(videos).glob(f"{yt}.*"))
    hits = [h for h in hits if h.suffix in (".mp4", ".mkv", ".webm")]
    return hits[0] if hits else None


def cmd_download(a):
    import yt_dlp
    rows = read_csv(a.selection)
    Path(a.videos).mkdir(parents=True, exist_ok=True)
    h = a.max_height
    opts = {"quiet": True, "no_warnings": True, "outtmpl": str(Path(a.videos) / "%(id)s.%(ext)s"),
            "format": f"bv*[height<={h}]+ba/b[height<={h}]/b", "merge_output_format": "mp4"}
    if a.cookies:
        opts["cookiesfrombrowser"] = (a.cookies,)
    fail = 0
    for i, r in enumerate(rows, 1):
        if video_path(a.videos, r["yt"]):
            continue
        try:
            with yt_dlp.YoutubeDL(opts) as y:
                y.download([f"https://www.youtube.com/watch?v={r['yt']}"])
            print(f"[{i}/{len(rows)}] {r['spk']} {r['yt']} ok", flush=True)
        except Exception as e:
            fail += 1
            print(f"[{i}/{len(rows)}] {r['spk']} {r['yt']} FAILED: {str(e).splitlines()[0][:120]}", flush=True)
        time.sleep(a.sleep)
    print(f"done, {fail} failed")


# ---------------------------------------------------------------- align
def read_wav(path):
    with wave.open(str(path)) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1, f"{path}: expected 16-bit mono"
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        if w.getframerate() != SR:
            raise ValueError(f"{path}: {w.getframerate()} Hz, expected {SR}")
    return x


def video_audio(path):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768


def locate(track, utt, chunk=1 << 22):
    """Normalised cross-correlation of utt against track; -> (offset_samples, score in [-1, 1]).
    Overlap-save in chunks so hour-long videos fit in memory."""
    n = len(utt)
    u = utt - utt.mean()
    un = np.linalg.norm(u) + 1e-9
    if len(track) < n:
        return 0, 0.0
    L = max(chunk, 1 << int(np.ceil(np.log2(2 * n))))
    U = np.conj(np.fft.rfft(u, L))
    best, best_off = -2.0, 0
    step = L - n + 1
    for s in range(0, len(track) - n + 1, step):
        seg = track[s:s + L]
        if len(seg) < n:
            break
        c = np.fft.irfft(np.fft.rfft(seg, L) * U, L)[:len(seg) - n + 1]
        cs = np.concatenate([[0.0], np.cumsum(seg.astype(np.float64))])
        cs2 = np.concatenate([[0.0], np.cumsum(seg.astype(np.float64) ** 2)])
        m = len(seg) - n + 1
        ssum = cs[n:n + m] - cs[:m]
        ssq = cs2[n:n + m] - cs2[:m]
        sn = np.sqrt(np.maximum(ssq - ssum ** 2 / n, 1e-12))
        r = c / (un * sn)
        k = int(np.argmax(r))
        if r[k] > best:
            best, best_off = float(r[k]), s + k
    return best_off, best


def cmd_align(a):
    rows = read_csv(a.selection)
    done = {(r["yt"], r["utt"]) for r in read_csv(a.out)} if Path(a.out).exists() else set()
    out = read_csv(a.out) if Path(a.out).exists() else []
    fields = ["spk", "gender", "set", "yt", "utt", "wav", "offset", "duration", "score"]
    for i, r in enumerate(rows, 1):
        wavs = sorted(Path(r["wav_dir"]).glob("*.wav"))
        todo = [w for w in wavs if (r["yt"], w.stem) not in done]
        if not todo:
            continue
        vp = video_path(a.videos, r["yt"])
        if vp is None:
            print(f"[{i}/{len(rows)}] {r['yt']}: no video, skipped")
            continue
        try:
            track = video_audio(vp)
        except subprocess.CalledProcessError as e:
            print(f"[{i}/{len(rows)}] {r['yt']}: ffmpeg failed {e.stderr[:120]!r}")
            continue
        for w in todo:
            x = read_wav(w)
            off, sc = locate(track, x)
            out.append({"spk": r["spk"], "gender": r["gender"], "set": r["set"], "yt": r["yt"], "utt": w.stem,
                        "wav": str(w).replace("\\", "/"), "offset": f"{off / SR:.3f}",
                        "duration": f"{len(x) / SR:.3f}", "score": f"{sc:.3f}"})
        write_csv(a.out, out, fields)
        sc = [float(o["score"]) for o in out if o["yt"] == r["yt"]]
        print(f"[{i}/{len(rows)}] {r['spk']} {r['yt']}: {len(sc)} utt, score min {min(sc):.2f} "
              f"median {np.median(sc):.2f}", flush=True)
    sc = np.array([float(o["score"]) for o in out]) if out else np.zeros(0)
    print(f"{len(out)} utterances; score >= {a.min_score}: {(sc >= a.min_score).sum()} -> {a.out}")


# ---------------------------------------------------------------- txt (official VoxCeleb1 face tracks)
FPS_TXT = 25.0


def parse_track(text):
    """VoxCeleb1 txt -> (av_offset, [(frame, x, y, w, h), ...])."""
    off, rows, body = 0, [], False
    for line in text.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "Offset":
            off = int(float(t[-1]))
        elif t[0] == "FRAME":
            body = True
        elif body and t[0].isdigit():
            rows.append(tuple(int(float(v)) for v in t[:5]))
    return off, rows


def cmd_txt(a):
    import zipfile
    sel = read_csv(a.selection)
    want = {(r["spk"], r["yt"]): r for r in sel}
    out, tracks = [], []
    zips = [zipfile.ZipFile(z) for z in a.zip]
    for z in zips:
        for name in z.namelist():
            parts = name.replace("\\", "/").split("/")
            if len(parts) < 3 or not parts[-1].endswith(".txt"):
                continue
            spk, yt, utt = parts[-3], parts[-2], parts[-1][:-4]
            r = want.get((spk, yt))
            if r is None:
                continue
            av, rows = parse_track(z.read(name).decode("utf-8", "replace"))
            if not rows:
                continue
            f0, f1 = rows[0][0], rows[-1][0]
            out.append({"spk": spk, "gender": r["gender"], "set": r["set"], "yt": yt, "utt": utt,
                        "wav": f"{r['wav_dir']}/{utt}.wav", "offset": f"{f0 / FPS_TXT:.3f}",
                        "duration": f"{(f1 - f0 + 1) / FPS_TXT:.3f}", "score": "1.000",
                        "frame0": f0, "frame1": f1, "av_offset": av})
            tracks += [{"spk": spk, "yt": yt, "utt": utt, "frame": fr, "x": x, "y": y, "w": w, "h": h}
                       for fr, x, y, w, h in rows[::a.every]]
    out.sort(key=lambda o: (o["spk"], o["yt"], o["utt"]))
    write_csv(a.out, out, ["spk", "gender", "set", "yt", "utt", "wav", "offset", "duration", "score",
                           "frame0", "frame1", "av_offset"])
    write_csv(a.tracks, tracks, ["spk", "yt", "utt", "frame", "x", "y", "w", "h"])
    miss = {k for k in want} - {(o["spk"], o["yt"]) for o in out}
    print(f"{len(out)} utterances of {len({o['spk'] for o in out})} speakers -> {a.out}; "
          f"{len(tracks)} boxes -> {a.tracks}; selected videos without txt: {len(miss)}")
    print("note: boxes are in the pixel grid of the video VoxCeleb processed; if the downloaded resolution "
          "differs, rescale them by (downloaded width / original width); boxes.csv keeps raw values")


# ---------------------------------------------------------------- frames
def video_size(path):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
           "-of", "csv=p=0", str(path)]
    w, h = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip().split(",")[:2]
    return int(w), int(h)


def cmd_frames(a):
    rows = [r for r in read_csv(a.utterances) if float(r["score"]) >= a.min_score]
    tr = defaultdict(list)
    if a.tracks and Path(a.tracks).exists():
        for t in read_csv(a.tracks):
            tr[(t["yt"], t["utt"])].append((int(t["frame"]), *(int(t[k]) for k in "xywh")))
    boxes = []
    n = 0
    for i, r in enumerate(rows, 1):
        d = Path(a.out) / r["spk"]
        d.mkdir(parents=True, exist_ok=True)
        stem = f"{r['yt']}__{r['utt']}__"
        if any(d.glob(stem + "*.jpg")):
            continue
        vp = video_path(a.videos, r["yt"])
        if vp is None:
            continue
        cmd = ["ffmpeg", "-v", "error", "-ss", r["offset"], "-i", str(vp), "-t", r["duration"],
               "-vf", f"fps={a.fps}", "-q:v", "2", str(d / (stem + "%03d.jpg"))]
        subprocess.run(cmd, check=False, stdin=subprocess.DEVNULL)
        n += 1
        tk = tr.get((r["yt"], r["utt"]))
        if tk:
            fr = np.array([t[0] for t in tk])
            for k, img in enumerate(sorted(d.glob(stem + "*.jpg"))):
                f = (float(r["offset"]) + k / a.fps) * FPS_TXT
                j = int(np.argmin(np.abs(fr - f)))
                boxes.append({"file": f"{r['spk']}/{img.name}", "frame": round(f),
                              "x": tk[j][1], "y": tk[j][2], "w": tk[j][3], "h": tk[j][4]})
        if i % 50 == 0:
            print(f"[{i}/{len(rows)}]", flush=True)
    if boxes:
        bp = Path(a.out) / "boxes.csv"
        old = read_csv(bp) if bp.exists() else []
        write_csv(bp, old + boxes, ["file", "frame", "x", "y", "w", "h"])
        print(f"{len(boxes)} target-face boxes (VoxCeleb grid) -> {bp}")
    print(f"cut frames for {n} utterances (score >= {a.min_score}) -> {a.out}")


# ---------------------------------------------------------------- selftest
def selftest():
    rng = np.random.default_rng(0)
    track = rng.standard_normal(SR * 300).astype(np.float32) * 0.1
    for off_s, dur_s in [(0.0, 4.0), (123.456, 6.2), (296.0, 4.0)]:
        o, d = int(off_s * SR), int(dur_s * SR)
        utt = 0.7 * track[o:o + d] + 0.01 * rng.standard_normal(d).astype(np.float32)  # gain + re-encode noise
        got, sc = locate(track, utt, chunk=1 << 20)  # small chunk to exercise overlap-save boundaries
        assert abs(got - o) <= 1 and sc > 0.95, (off_s, got / SR, sc)
    _, sc = locate(track, rng.standard_normal(SR * 4).astype(np.float32))
    assert sc < 0.2, sc
    # pick: gender balance + min_alive
    inv = [{"spk": f"id{s}", "set": "dev", "gender": "m" if s % 2 else "f", "yt": f"v{s}_{k}"}
           for s in range(20) for k in range(5)]
    alive = {r["yt"]: {"status": "ok" if int(r["yt"].split("_")[1]) < (int(r["spk"][2:]) % 6) else "dead"}
             for r in inv}
    spk = speakers_of(inv, "dev")
    q = {s: n_alive(v, alive) for (s, _), v in spk.items()}
    assert q["id5"] == 5 and q["id6"] == 0 and q["id3"] == 3
    off, rows = parse_track("Identity  : \tid10001\nReference : \t1zcIwhmdeo4\nOffset    : \t-5\n"
                            "FV Conf   : \t15.224\nASD Conf  : \t7.857\n\nFRAME \tX \tY \tW \tH \n"
                            "000368 \t47 \t48 \t269 \t268 \n000369 \t47 \t48 \t270 \t268 \n")
    assert off == -5 and rows == [(368, 47, 48, 269, 268), (369, 47, 48, 270, 268)], (off, rows)
    print("selftest ok: alignment exact to 1 sample across chunk borders, random audio rejected; pick counts ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("scan")
    p.add_argument("--wav", nargs="+", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--out", default="inventory.csv")

    p = sub.add_parser("check")
    p.add_argument("--inventory", default="inventory.csv")
    p.add_argument("--alive", default="alive.csv")
    p.add_argument("--set", default="dev", choices=["dev", "test", "all"])
    p.add_argument("--per-gender", type=int, default=25)
    p.add_argument("--reserve", type=int, default=5)
    p.add_argument("--min-alive", type=int, default=4)
    p.add_argument("--all", action="store_true", help="check every video of the set (slow: hours)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sleep", type=float, default=1.0)
    p.add_argument("--cookies", help="browser to take YouTube cookies from, e.g. firefox")

    p = sub.add_parser("pick")
    p.add_argument("--inventory", default="inventory.csv")
    p.add_argument("--alive", default="alive.csv")
    p.add_argument("--set", default="dev", choices=["dev", "test", "all"])
    p.add_argument("--per-gender", type=int, default=25, help="0 = take every qualifying speaker")
    p.add_argument("--min-alive", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="selection.csv")

    p = sub.add_parser("download")
    p.add_argument("--selection", default="selection.csv")
    p.add_argument("--videos", required=True)
    p.add_argument("--max-height", type=int, default=480)
    p.add_argument("--sleep", type=float, default=2.0)
    p.add_argument("--cookies")

    p = sub.add_parser("txt")
    p.add_argument("--selection", default="selection.csv")
    p.add_argument("--zip", nargs="+", required=True, help="vox1_dev_txt.zip [vox1_test_txt.zip]")
    p.add_argument("--out", default="utterances.csv")
    p.add_argument("--tracks", default="tracks.csv")
    p.add_argument("--every", type=int, default=5, help="keep every N-th box (25 fps -> 5 per second)")

    p = sub.add_parser("align")
    p.add_argument("--selection", default="selection.csv")
    p.add_argument("--videos", required=True)
    p.add_argument("--out", default="utterances.csv")
    p.add_argument("--min-score", type=float, default=0.6)

    p = sub.add_parser("frames")
    p.add_argument("--utterances", default="utterances.csv")
    p.add_argument("--videos", required=True)
    p.add_argument("--out", default="dataset/vox_frames")
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--tracks", default="tracks.csv", help="boxes from `txt`; skipped if missing")
    p.add_argument("--min-score", type=float, default=0.6)

    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.cmd:
        ap.print_help()
        sys.exit(1)
    {"scan": cmd_scan, "check": cmd_check, "pick": cmd_pick, "download": cmd_download,
     "align": cmd_align, "txt": cmd_txt, "frames": cmd_frames}[a.cmd](a)


if __name__ == "__main__":
    main()
