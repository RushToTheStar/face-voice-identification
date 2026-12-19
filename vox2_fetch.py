#!/usr/bin/env python3
import argparse, csv, io, os, re, struct, subprocess, sys, tempfile, threading, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

V = "data/VoxCeleb"
# --tag dev : gated mirror (needs HF_TOKEN), dev identities = training data of the WeSpeaker encoders
# --tag test: open mirror of the official test part (118 identities, unseen by ResNet-293 and ECAPA-TDNN), no token
SRC = {"dev": ("https://huggingface.co/datasets/ProgramComputer/voxceleb/resolve/main/vox2", [f"vox2_mp4_{i}.zip" for i in range(1, 7)], "vox2", "vox2"),
       "test": ("https://huggingface.co/datasets/mortal9826/VoxCeleb2-test-data/resolve/main", ["vox2_test_mp4.zip"], "vox2_test", "vox2test")}
D = Path(f"{V}/vox2"); REPO, ZIPS, SUF = SRC["dev"][0], SRC["dev"][1], "vox2"


def set_tag(tag):
    global D, REPO, ZIPS, SUF
    REPO, ZIPS, d, SUF = SRC[tag]; D = Path(f"{V}/{d}")
RX = re.compile(r"(id\d{5})/([^/]+)/(\d{5})\.mp4$")


class Remote(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (HF resolve URL -> signed CDN URL, re-resolved on expiry)."""
    def __init__(self, url, token):
        import requests
        self.s = requests.Session(); self.url, self.tok = url, token; self.pos = 0; self.lock = threading.Lock(); self._resolve()

    def _resolve(self):
        r = self.s.get(self.url, headers={**({"Authorization": f"Bearer {self.tok}"} if self.tok else {}), "Range": "bytes=0-0"}, allow_redirects=False, timeout=60)
        if r.status_code in (301, 302, 303, 307, 308):
            self.cdn = r.headers["Location"]
            if self.cdn.startswith("/"):
                self.cdn = "https://huggingface.co" + self.cdn
        elif r.status_code in (200, 206):
            self.cdn = self.url
        else:
            raise RuntimeError(f"HTTP {r.status_code} for {self.url.split('/')[-1]}: {r.text[:200]}")
        h = self.s.get(self.cdn, headers={"Range": "bytes=0-0", **self._auth()}, timeout=60)
        self.size = int(h.headers["Content-Range"].split("/")[-1])

    def _auth(self):
        return {"Authorization": f"Bearer {self.tok}"} if self.tok and self.cdn.startswith("https://huggingface.co") else {}

    def get(self, start, n):
        for t in range(8):
            try:
                r = self.s.get(self.cdn, headers={"Range": f"bytes={start}-{start + n - 1}", **self._auth()}, timeout=120)
                if r.status_code == 206 and len(r.content) == n:
                    return r.content
                if r.status_code in (401, 403):
                    with self.lock:
                        self._resolve()
                    continue
                if r.status_code == 429:
                    time.sleep(30 * (t + 1)); continue
            except Exception as ex:
                print("  http retry", t, type(ex).__name__, flush=True)
            time.sleep(3 * (t + 1))
        raise RuntimeError(f"range {start}+{n} failed")

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = self.get(self.pos, n); b[:n] = data; self.pos += n
        return n


def token():
    t = os.environ.get("HF_TOKEN", "").strip()
    if not t and SUF == "vox2test":
        return None
    if not t:
        sys.exit("HF_TOKEN is not set")
    return t


def cmd_index(a):
    D.mkdir(parents=True, exist_ok=True); out = D / "index.csv"
    if out.exists():
        print("index exists", out); return
    rows = []
    for z in ZIPS:
        R = Remote(f"{REPO}/{z}", token()); print(z, f"{R.size / 1e9:.1f} GB", flush=True)
        zf = zipfile.ZipFile(io.BufferedReader(R, buffer_size=1 << 20))
        n0 = len(rows)
        for zi in zf.infolist():
            m = RX.search(zi.filename)
            if m:
                rows.append((z, zi.filename, zi.header_offset, zi.compress_size, zi.compress_type, *m.groups()))
        print(f"  {len(rows) - n0} clips", flush=True)
    with open(f"{out}.tmp", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["zip", "name", "off", "size", "method", "spk", "yt", "utt"]); w.writerows(rows)
    os.replace(f"{out}.tmp", out); print("INDEX_DONE", len(rows), "clips,", len({r[5] for r in rows}), "identities")


def member(R, off, size, method):
    head = R.get(off, 30)
    sig, _, _, _, _, _, _, _, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", head)
    assert sig == 0x04034B50, "bad local header"
    data = R.get(off + 30 + nlen + xlen, size)
    if method == 0:
        return data
    import zlib
    return zlib.decompress(data, -15)


def cmd_fetch(a):
    import cv2
    sys.path.insert(0, os.getcwd())
    import face_embed as FE
    from voice_embed_ws import WeSpeaker
    from collections import defaultdict
    (D / "parts").mkdir(parents=True, exist_ok=True)
    idx = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(D / "index.csv")):
        idx[r["spk"]][r["yt"]].append(r)
    meta = {r[0]: r[2] for r in csv.reader(open(a.meta)) if r}
    rng = np.random.default_rng(0); jobs = []
    for s in sorted(idx):
        if s not in meta or (D / "parts" / f"{s}.npz").exists():
            continue
        yts = sorted(idx[s]); yts = [yts[i] for i in rng.permutation(len(yts))[: a.videos]]
        jobs.append((s, [c for y in yts for c in sorted(idx[s][y], key=lambda r: r["utt"])[: a.utts]]))
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"{len(jobs)} identities to fetch ({len(idx)} in the index)", flush=True)
    R = {z: Remote(f"{REPO}/{z}", token()) for z in ZIPS}
    app = FE.load_app("antelopev2", f"{V}/models/insightface", 640, 4, a.device)
    enc = WeSpeaker(f"{V}/models/wespeaker/resnet293-LM", a.device)

    def download(c):
        try:
            return c, member(R[c["zip"]], int(c["off"]), int(c["size"]), int(c["method"]))
        except Exception as ex:
            print("  !! fetch", c["name"], ex, flush=True); return c, None

    def decode(blob):
        with tempfile.TemporaryDirectory() as td:
            p = f"{td}/c.mp4"; open(p, "wb").write(blob)
            au = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", p, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"], capture_output=True).stdout
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", p, "-vf", "fps=1", "-frames:v", "4", "-q:v", "2", f"{td}/%02d.jpg"], check=True)
            fr = [cv2.imread(str(q)) for q in sorted(Path(td).glob("*.jpg"))]
        return np.frombuffer(au, np.float32).copy(), fr
    t0 = time.time(); pool = ThreadPoolExecutor(a.workers)
    for j, (s, clips) in enumerate(jobs, 1):
        F = defaultdict(list); VV = defaultdict(list)
        for c, blob in pool.map(download, clips):
            if blob is None:
                continue
            try:
                wav, frs = decode(blob)
            except Exception as ex:
                print("  !! decode", c["name"], ex, flush=True); continue
            if len(wav) >= 16000:
                e = np.asarray(enc(wav[: 20 * 16000]), np.float32); e /= np.linalg.norm(e) + 1e-9
                VV["key"].append(f"{s}/{c['yt']}/{c['utt']}"); VV["yt"].append(c["yt"]); VV["emb"].append(e); VV["seconds"].append(len(wav) / 16000)
            for img in frs:
                big = cv2.copyMakeBorder(img, 112, 112, 112, 112, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                fs = app.get(big)
                if not fs:
                    continue
                f = max(fs, key=lambda q: (q.bbox[2] - q.bbox[0]) * (q.bbox[3] - q.bbox[1]))
                e = f.embedding / (np.linalg.norm(f.embedding) + 1e-9)
                F["yt"].append(c["yt"]); F["utt"].append(c["utt"]); F["emb"].append(e.astype(np.float32)); F["face_px"].append(float(f.bbox[2] - f.bbox[0]))
        if not F["emb"] or not VV["emb"]:
            np.savez(D / "parts" / f"{s}.npz", empty=True); continue
        E = np.stack(F["emb"]); m = E.mean(0); m /= np.linalg.norm(m) + 1e-9; sim = E @ m
        np.savez(D / "parts" / f"{s}.npz", f_yt=np.array(F["yt"]), f_utt=np.array(F["utt"]), f_emb=E, f_px=np.array(F["face_px"], np.float32), f_sim=sim.astype(np.float32),
                 v_key=np.array(VV["key"]), v_yt=np.array(VV["yt"]), v_emb=np.stack(VV["emb"]), v_sec=np.array(VV["seconds"], np.float32), gender=meta[s])
        if j % 25 == 0:
            el = time.time() - t0; print(f"[{j}/{len(jobs)}] {el / j:.1f} s/identity, ETA {(len(jobs) - j) * el / j / 3600:.1f} h", flush=True)
    print("FETCH_DONE")


def cmd_pack(a):
    fo = Path(f"{V}/emb/face_{SUF}"); fo.mkdir(parents=True, exist_ok=True); K, S, Y, G, EM, SEC = [], [], [], [], [], []
    for p in sorted((D / "parts").glob("*.npz")):
        z = np.load(p)
        if "empty" in z.files:
            continue
        s = p.stem; n = len(z["f_emb"])
        np.savez(fo / f"{s}.npz", ok=np.ones(n, bool), id_sim=z["f_sim"], yt=z["f_yt"], utt=z["f_utt"], emb=z["f_emb"], yaw=np.zeros(n, np.float32),
                 pitch=np.zeros(n, np.float32), roll=np.zeros(n, np.float32), face_px=z["f_px"])
        k = len(z["v_emb"]); K += list(z["v_key"]); S += [s] * k; Y += list(z["v_yt"]); G += [str(z["gender"])] * k; EM.append(z["v_emb"]); SEC += list(z["v_sec"])
    np.savez(f"{V}/emb/ws_resnet293-LM/voice_{SUF}.npz", key=np.array(K), spk=np.array(S), yt=np.array(Y), gender=np.array(G), emb=np.concatenate(EM), seconds=np.array(SEC, np.float32))
    print("PACK_DONE", len(set(S)), "identities,", len(K), "voice clips")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["index", "fetch", "pack"])
    ap.add_argument("--device", default="cuda"); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--videos", type=int, default=4)
    ap.add_argument("--utts", type=int, default=2); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--meta", default="results/vox2_meta_clean.csv"); ap.add_argument("--tag", choices=["dev", "test"], default="dev")
    a = ap.parse_args(); set_tag(a.tag); {"index": cmd_index, "fetch": cmd_fetch, "pack": cmd_pack}[a.cmd](a)
