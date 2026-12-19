#!/usr/bin/env python3
import argparse, json, time
from pathlib import Path
import numpy as np
import live_client as LC
import asr_challenge as AC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--only", default=""); ap.add_argument("--mic", default=""); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--chal-stages", default="A2,A8"); ap.add_argument("--chal-at", type=float, default=7.0)
    ap.add_argument("--chal-sec", type=float, default=6.0); ap.add_argument("--chal-digits", type=int, default=5)
    a = ap.parse_args()
    import cv2
    SC = [x for x in LC.ATTACK if not a.only or x[0].split()[0] in a.only.split(",")]
    root = Path(a.out).expanduser() / time.strftime("%Y%m%d_%H%M%S"); root.mkdir(parents=True)
    mic = LC.Mic(seconds=a.seconds + 5, source=a.mic or None)
    cam = cv2.VideoCapture(a.camera); cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    rng = np.random.default_rng(); i, t0, frames, prompt, t_last = 0, None, [], None, 0.0
    while i < len(SC):
        ok, fr = cam.read()
        if not ok:
            continue
        now = time.time(); disp = fr.copy(); tag = SC[i][0].split()[0]
        if t0 is None:
            cv2.putText(disp, "NEXT: " + SC[i][0], (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(disp, f"get ready, then press SPACE ({a.seconds:.0f} s)   q = quit", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            el = now - t0
            if now - t_last >= 0.25:
                d = root / tag / "frames"; d.mkdir(parents=True, exist_ok=True)
                (d / f"{len(frames):04d}.jpg").write_bytes(LC.jpeg(fr)); frames.append(round(el, 3)); t_last = now
            cv2.putText(disp, f"REC {SC[i][0]}  ({a.seconds - el:.0f}s)", (10, disp.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if prompt and a.chal_at <= el < a.chal_at + a.chal_sec:
                cv2.putText(disp, "SAY: " + " ".join(map(str, prompt)) + f"   ({a.chal_at + a.chal_sec - el:.0f}s)", (10, disp.shape[0] // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
            if el >= a.seconds:
                wav = mic.last(el); (root / tag / "audio.f32").write_bytes(wav.astype(np.float32).tobytes())
                json.dump({"stage": SC[i][0], "seconds": el, "frame_t": frames, "prompt": prompt, "chal_at": a.chal_at, "chal_sec": a.chal_sec,
                           "recorded": time.strftime("%F %T"), "audio_rms": float(np.sqrt(np.mean(wav ** 2)))}, open(root / tag / "meta.json", "w"))
                print(f"{tag}: {len(frames)} frames, audio {el:.1f} s rms {np.sqrt(np.mean(wav ** 2)):.3f}, prompt {prompt}", flush=True)
                i += 1; t0 = None
        cv2.imshow("bimodal", disp)
        k = cv2.waitKey(1 if t0 else 30) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" ") and t0 is None:
            t0, frames, t_last = time.time(), [], 0.0
            prompt = AC.new_prompt(rng, a.chal_digits) if tag in a.chal_stages.split(",") else None
    print("recorded ->", root)


if __name__ == "__main__":
    main()
