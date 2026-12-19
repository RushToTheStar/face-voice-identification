#!/usr/bin/env python3
import argparse, json, math
from collections import defaultdict
import numpy as np

TH = math.log(10)
CAPS = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0]
VETO = [None, 0.0, 0.5, 1.0, 2.0, 3.0]
MODES = [("lr8", "1s"), ("lr8", "full"), ("clean", "full")]
SCEN = ["gen", "ze", "tg", "vs", "fs"]


def acc(lf, lv, cf, cv, m):
    ok = np.minimum(lf, cf) + np.minimum(lv, cv) >= TH
    return ok if m is None else ok & (lf >= -m)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", default="results/attack_trials.npz"); ap.add_argument("--out", default="results/hybrid_lr8.json")
    a = ap.parse_args(); Z = np.load(a.trials); seeds = sorted({int(k.split("|")[0][1:]) for k in Z.files})
    out = {"theta": TH, "modes": {}}
    for fc, vc in MODES:
        mode = f"{fc}|{vc}"; out["modes"][mode] = {}
        for budget in (0.01, 0.02, 0.05, 0.10):
            R = defaultdict(list); chosen = []
            for sd in seeds:
                k = f"s{sd}|{fc}|{vc}|"
                vf, vv = Z[k + "val_f"], Z[k + "val_v"]; base = np.mean(vf + vv >= TH)
                cand = [(cv, cf, -1 if m is None else m, m) for cv in CAPS for cf in CAPS for m in VETO
                        if np.mean(acc(vf, vv, cf, cv, m)) >= base - budget]
                cv, cf, _, m = min(cand, key=lambda t: t[:3]) if cand else (CAPS[-1], CAPS[-1], -1, None)
                c1 = next((c for c in CAPS if np.mean(acc(vf, vv, c, c, None)) >= base - budget), CAPS[-1])
                chosen.append({"cf": cf, "cv": cv, "veto": m, "single_cap": c1})
                for sc in SCEN:
                    lf, lv = Z[k + sc + "_f"], Z[k + sc + "_v"]
                    R[f"{sc}|sum"].append(float(np.mean(lf + lv >= TH)))
                    R[f"{sc}|single_cap"].append(float(np.mean(acc(lf, lv, c1, c1, None))))
                    R[f"{sc}|cap2+veto"].append(float(np.mean(acc(lf, lv, cf, cv, m))))
            out["modes"][mode][f"budget_{budget}"] = {"chosen": chosen, **{k: {"mean": float(np.mean(v)), "std": float(np.std(v))} for k, v in R.items()}}
            r = out["modes"][mode][f"budget_{budget}"]
            print(f"{mode} budget {budget}: owner sum {r['gen|sum']['mean']:.3f} cap {r['gen|single_cap']['mean']:.3f} cap2 {r['gen|cap2+veto']['mean']:.3f} | "
                  f"stolen voice sum {r['vs|sum']['mean']:.3f} cap {r['vs|single_cap']['mean']:.3f} cap2 {r['vs|cap2+veto']['mean']:.3f} | "
                  f"stolen face cap2 {r['fs|cap2+veto']['mean']:.3f} | chosen {chosen[0]}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1); print("HYBRID_LR8_DONE ->", a.out)


if __name__ == "__main__":
    main()
