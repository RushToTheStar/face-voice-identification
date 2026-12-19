#!/usr/bin/env python3
import argparse, json, math
from collections import defaultdict
import numpy as np

TH = math.log(10)
MODES = [("clean", "full", "чисте обличчя + повний голос"), ("lr8", "1s", "обличчя 8 пікс. + голос 1 с"), ("lr8", "full", "обличчя 8 пікс. + повний голос")]
SCEN = [("gen", "свій"), ("ze", "чужий без зусиль"), ("tg", "двійник"), ("vs", "викрадений голос + обличчя нападника"), ("fs", "викрадене обличчя + голос нападника")]
M_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
C_GRID = [2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0]


def rule(name, par, lf, lv, cons=None, g=None):
    s = lf + lv
    if name == "sum":
        ok = s >= TH
    elif name == "and":
        ok = (s >= TH) & (lf >= 0) & (lv >= 0)
    elif name == "veto":
        ok = (s >= TH) & (np.minimum(lf, lv) >= -par)
    elif name == "cap":
        ok = np.minimum(lf, par) + np.minimum(lv, par) >= TH
    if cons is not None:
        ok = ok & ((np.minimum(lf, lv) >= g) | cons)
    return ok


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", default="results/attack_trials.npz"); ap.add_argument("--out", default="results/hybrid")
    ap.add_argument("--budget", type=float, default=0.01); ap.add_argument("--grey", type=float, default=1.0); a = ap.parse_args()
    Z = np.load(a.trials); seeds = sorted({int(k.split("|")[0][1:]) for k in Z.files})
    res = defaultdict(lambda: defaultdict(list)); chosen = defaultdict(list); curves = defaultdict(lambda: defaultdict(list))
    for fc, vc, mode in MODES:
        for sd in seeds:
            k = f"s{sd}|{fc}|{vc}|"; G = lambda n: Z[k + n]
            has_c = k + "gen_c" in Z.files
            vf, vv = G("val_f"), G("val_v"); base = np.mean(rule("sum", None, vf, vv))
            # strictest parameter within the owner-acceptance budget on VAL
            m = next((x for x in M_GRID if np.mean(rule("veto", x, vf, vv)) >= base - a.budget), M_GRID[-1])
            c = next((x for x in C_GRID if np.mean(rule("cap", x, vf, vv)) >= base - a.budget), C_GRID[-1])
            chosen[(mode, "veto")].append(m); chosen[(mode, "cap")].append(c)
            thr_c = np.percentile(G("val_c"), 10) if has_c else None
            n_row = len(G("gen_f")); rep = len(G("ze_f")) // n_row
            cons = {}
            if has_c:
                gc = G("gen_c") >= thr_c
                cons = {"gen": gc, "ze": np.repeat(gc, rep), "tg": gc, "vs": G("vs_c") >= thr_c, "fs": G("fs_c") >= thr_c}
            for sc, _ in SCEN:
                lf, lv = G(sc + "_f"), G(sc + "_v")
                for nm, par in (("sum", None), ("and", None), ("veto", m), ("cap", c)):
                    res[(mode, sc)][nm].append(float(np.mean(rule(nm, par, lf, lv))))
                    if cons:
                        res[(mode, sc)][nm + "+cons"].append(float(np.mean(rule(nm, par, lf, lv, cons[sc], a.grey))))
                for x in M_GRID:
                    curves[(mode, sc)][f"veto{x}"].append(float(np.mean(rule("veto", x, lf, lv))))
                for x in C_GRID:
                    curves[(mode, sc)][f"cap{x}"].append(float(np.mean(rule("cap", x, lf, lv))))
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    out = {"theta": TH, "budget": a.budget, "grey": a.grey, "chosen": {f"{k[0]}|{k[1]}": {"mean": float(np.mean(v)), "per_seed": v} for k, v in chosen.items()},
           "both_present": [], "curves": [], "single": []}
    names = ["sum", "and", "veto", "cap", "veto+cons", "cap+cons"]
    print("both modalities present, accepted share (mean ± std over splits)")
    for fc, vc, mode in MODES:
        print(f"\n== {mode}: veto m = {np.mean(chosen[(mode, 'veto')]):.2f} {chosen[(mode, 'veto')]}, cap c = {np.mean(chosen[(mode, 'cap')]):.2f} {chosen[(mode, 'cap')]}")
        print(f"{'':>40} | " + " | ".join(f"{n:>13}" for n in names))
        for sc, lab in SCEN:
            r = res[(mode, sc)]
            print(f"{lab:>40} | " + " | ".join(f"{ms(r[n]) if n in r else '':>13}" for n in names))
            out["both_present"].append({"mode": mode, "scenario": sc, "label": lab, **{n: ms(r[n]) for n in names if n in r}})
            out["curves"].append({"mode": mode, "scenario": sc, **{n: float(np.mean(v)) for n, v in curves[(mode, sc)].items()}})
    # one modality present: thresholds
    print("\none modality present: accepted share at threshold theta1 (owner / zero-effort impostor / targeted impostor)")
    for kind, key, mode_k in (("голос повний", "v", ("clean", "full")), ("голос 1 с", "v", ("lr8", "1s")), ("обличчя чисте", "f", ("clean", "full")), ("обличчя 8 пікс.", "f", ("lr8", "1s"))):
        for t1 in (TH, 4.6, 6.9, 9.2):
            row = {"modality": kind, "theta1": round(t1, 2)}
            for sc in ("gen", "ze", "tg"):
                row[sc] = ms([float(np.mean(Z[f"s{sd}|{mode_k[0]}|{mode_k[1]}|{sc}_{key}"] >= t1)) for sd in seeds])
            out["single"].append(row)
            print(f"{kind:>16} theta1 {t1:4.1f}: свій {row['gen']} | чужий {row['ze']} | двійник {row['tg']}")
    json.dump(out, open(f"{a.out}.json", "w"), indent=1, ensure_ascii=False)
    print("->", f"{a.out}.json")


if __name__ == "__main__":
    main()
