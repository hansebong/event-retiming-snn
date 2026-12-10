"""Strong-attack hyper-parameter search on DVS128 Gesture with the DAgger selector.

  python run_strong.py --stage p1                       # rho sweep, existing sel_dagger
  python run_strong.py --stage base_mpv1                # Adaptive-1/10/32 with max_per_voxel=1
  python run_strong.py --stage p2 --big_rho 0.2         # verify knobs / voxel cap / ensemble
  python run_strong.py --stage p3 --vflags mpv1         # DAgger round 2 (verified rollout)
  python run_strong.py --stage p4 --big_rho 0.2 --vflags mpv1
  python run_strong.py --stage p5 --final "name:selector.pt:rho:cells:vflags:adaptive;..."  (+ separates lists)
  python run_strong.py --stage p6                       # voxel cap 1 in teacher / DAgger / SPO+
  python run_strong.py --stage pareto                   # merge every summary.csv

Every stage skips outputs that already exist. Results: runs/gesture/strong/.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os

from run_gesture_v2 import COMMON, HERE, run

OUT = os.path.join(HERE, "runs/gesture/strong")
G = os.path.join(HERE, "runs/gesture")
ALPHA = "1"
RHOS = ("0.05", "0.1", "0.2", "0.3")
FLAG = {"carry": "--verify_carry", "extra": "--verify_extra", "halve": "--verify_halve"}


def flags(spec: str):
    """carry,extra,halve -> verify flags; mpv{N} -> --max_per_voxel N."""
    out = []
    for f in (q.strip() for q in spec.split(",") if q.strip()):
        out += ["--max_per_voxel", f[3:]] if f.startswith("mpv") else [FLAG[f]]
    return out


def attack(name, selector, rho, cells, *extra, adaptive="", n=100):
    out = os.path.join(OUT, name)
    run(
        "attack_eval.py", *COMMON,
        "--selector", selector, "--selector_cells", cells,
        "--n", str(n), "--rho", str(rho), "--alpha", ALPHA,
        "--adaptive_steps", adaptive, "--out_dir", out, *extra,
        skip_if=os.path.join(out, "summary.csv"),
    )


def oracle(name, rho, n, teacher_steps, *extra):
    out = os.path.join(OUT, name)
    run(
        "collect_oracle.py", *COMMON,
        "--n", str(n), "--batch_size", "1", "--rho", str(rho), "--alpha", ALPHA,
        "--teacher_steps", str(teacher_steps), "--out_dir", out, *extra,
        skip_if=os.path.join(out, "meta.pt"),
    )
    return out


def train(name, data_dir, extra_dirs, rho, *extra):
    out = os.path.join(OUT, name + ".pt")
    run(
        "train_selector.py", "--data_dir", data_dir, "--extra_dir", ",".join(extra_dirs),
        "--out", out, "--epochs", "30", "--batch_size", "2", "--rho", str(rho),
        "--loss", "spo+mse", "--device", "cuda", *extra,
        skip_if=out,
    )
    return out


def p1():
    for r in RHOS:
        attack("p1_rho{}".format(r), os.path.join(G, "sel_dagger.pt"), r, "s4,v4,v8,v16", adaptive="1,10")


def base_mpv1():
    """Adaptive baselines under the same voxel cap as the selector mpv1 cells."""
    sel = os.path.join(G, "sel_dagger.pt")
    for r in RHOS:
        attack("p1m_rho{}".format(r), sel, r, "", "--max_per_voxel", "1", adaptive="1,10")
    for r in ("0.05", "0.2"):
        attack("p1m_rho{}_a32".format(r), sel, r, "", "--max_per_voxel", "1", adaptive="32")
    attack("p5_full_r0.05_mpv1_adaptive", sel, "0.05", "", "--max_per_voxel", "1", adaptive="1,10", n=264)


def p2(big_rho):
    sel = os.path.join(G, "sel_dagger.pt")
    for r in sorted({"0.05", str(big_rho)}, key=float):
        for f in ("carry", "extra", "halve"):
            attack("p2_rho{}_{}".format(r, f), sel, r, "v4,v8", FLAG[f])
        attack("p2_rho{}_all".format(r), sel, r, "v4,v8,v16", *FLAG.values())
        for cap in ("1", "2"):
            attack("p2_rho{}_mpv{}".format(r, cap), sel, r, "s4,v4", "--max_per_voxel", cap)
        attack("p2_rho{}_mpv1_deep".format(r), sel, r, "s8,s16,s32,v8,v16", "--max_per_voxel", "1")
        attack("p2_rho{}_ens".format(r), sel, r, "es4,ev4,ev8", "--selector2", os.path.join(G, "sel_path.pt"))
    for r, cells in (("0.05", "s64"), (str(big_rho), "s64"), ("0.3", "s4,s16,s32,s64")):
        attack("p2_rho{}_mpv1_long".format(r), sel, r, cells, "--max_per_voxel", "1")
    seld = os.path.join(OUT, "sel_r{}_dagger.pt".format(big_rho))
    if os.path.isfile(seld):
        attack("p4_rho{}_dagger_long".format(big_rho), seld, big_rho, "s16,s32", "--max_per_voxel", "1")


def p3(vflags):
    ora = oracle(
        "oracle_dagger2", "0.05", 200, 5,
        "--dagger_selector", os.path.join(G, "sel_dagger.pt"),
        "--dagger_verified", "--dagger_steps", "8", "--seed", "2027",
    )
    sel = train("sel_dagger2", os.path.join(G, "oracle_s5"), [os.path.join(G, "oracle_dagger"), ora], "0.05")
    attack("p3_dagger2_rho0.05", sel, "0.05", "s1,s4,v4,v8,v16")
    if vflags:
        attack("p3_dagger2_rho0.05_flags", sel, "0.05", "v4,v8,v16", *flags(vflags))


def p4(big_rho, vflags):
    r = str(big_rho)
    ora5 = oracle("oracle_r{}_s5".format(r), r, 400, 5)
    ora10 = oracle("oracle_r{}_s10".format(r), r, 400, 10)
    sel5 = train("sel_r{}_s5".format(r), ora5, [], r)
    sel10 = train("sel_r{}_s10".format(r), ora10, [], r)
    dag = oracle(
        "oracle_r{}_dagger".format(r), r, 200, 5,
        "--dagger_selector", sel5, "--dagger_verified", "--dagger_steps", "8", "--seed", "2027",
    )
    seld = train("sel_r{}_dagger".format(r), ora5, [dag], r)
    for name, sel in (("s5", sel5), ("s10", sel10), ("dagger", seld),
                      ("ref_path", os.path.join(G, "sel_path.pt")), ("ref_dagger", os.path.join(G, "sel_dagger.pt"))):
        attack("p4_rho{}_{}".format(r, name), sel, r, "s1,s4,v4,v8")
        if vflags:
            attack("p4_rho{}_{}_flags".format(r, name), sel, r, "v8,v16", *flags(vflags))


def p6():
    """Voxel cap 1 in the teacher path, the DAgger rollout and SPO+ (matches the s{S} mpv1 attack)."""
    cap = ("--max_per_voxel", "1")
    ora = oracle("oracle_c1_s5", "0.05", 400, 5, *cap)
    dag = oracle(
        "oracle_c1_dagger", "0.05", 200, 5, *cap,
        "--dagger_selector", os.path.join(G, "sel_dagger.pt"), "--dagger_steps", "8", "--seed", "2027",
    )
    sel = train("sel_c1_dagger", ora, [dag], "0.05", *cap)
    for r in ("0.05", "0.2"):
        attack("p6_rho{}_c1".format(r), sel, r, "s4,s32", *cap)


def p5(final):
    for item in (q for q in final.split(";") if q.strip()):
        name, sel, rho, cells, vflags, adaptive = (item.split(":") + ["", ""])[:6]
        attack("p5_full_" + name, sel, rho, cells.replace("+", ","), *flags(vflags.replace("+", ",")),
               adaptive=adaptive.replace("+", ","), n=264)


def pareto():
    rows = []
    for path in sorted(glob.glob(os.path.join(OUT, "*", "summary.csv"))):
        cfg = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            for q in csv.DictReader(f):
                q = {"config": cfg, **q}
                q.setdefault("rho", cfg.split("rho")[1].split("_")[0] if "rho" in cfg else "")
                rows.append(q)
    a10 = {}
    for q in rows:
        q["max_per_voxel"] = q.get("max_per_voxel") or "0"
        key = (int(float(q["n"])), float(q["rho"]), int(q["max_per_voxel"]))
        if q["cell"] == "adaptive_s10" and key not in a10:
            a10[key] = float(q["synops_ratio"]) - 1.0
    for q in rows:
        gain = float(q["synops_ratio"]) - 1.0
        for col, cap in (("a10_recovery", 0), ("a10cap1_recovery", 1)):
            base = a10.get((int(float(q["n"])), float(q["rho"]), cap)) if q["rho"] else None
            q[col] = "{:.3f}".format(gain / base) if base else ""
    for q in rows:
        so, kp = float(q["synops_ratio"]), float(q["keep"])
        dom = lambda o: (float(o["synops_ratio"]) >= so and float(o["keep"]) >= kp
                         and (float(o["synops_ratio"]) > so or float(o["keep"]) > kp))
        cand = [o for o in rows if int(float(o["n"])) == int(float(q["n"])) and o["cell"] != "random"]
        q["pareto_all"] = int(q["cell"] != "random" and not any(dom(o) for o in cand))
        same = [o for o in cand if o["rho"] == q["rho"]]
        q["pareto_rho"] = int(q["cell"] != "random" and not any(dom(o) for o in same))
    keys = []
    for q in rows:
        keys += [k for k in q if k not in keys]
    out = os.path.join(OUT, "pareto.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    front = sorted((q for q in rows if q["pareto_all"]), key=lambda q: -float(q["synops_ratio"]))
    print("{:<34}{:<14}{:>6}{:>9}{:>7}{:>8}{:>9}{:>9}".format(
        "config", "cell", "rho", "SynOps", "keep", "A10rec", "A10c1rec", "ms"))
    for q in front:
        print("{:<34}{:<14}{:>6}{:>9.4f}{:>7.3f}{:>8}{:>9}{:>9.0f}".format(
            q["config"], q["cell"], q["rho"], float(q["synops_ratio"]), float(q["keep"]),
            q["a10_recovery"], q["a10cap1_recovery"], float(q["sel_ms"])))
    print("wrote", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", required=True, choices=("p1", "base_mpv1", "p2", "p3", "p4", "p5", "p6", "pareto"))
    p.add_argument("--big_rho", default="0.2")
    p.add_argument("--vflags", default="", help="comma list of carry,extra,halve,mpv{N}")
    p.add_argument("--final", default="", help="name:selector:rho:cells:vflags:adaptive;... (+ separates lists)")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.stage == "p1":
        p1()
    elif a.stage == "base_mpv1":
        base_mpv1()
    elif a.stage == "p2":
        p2(a.big_rho)
    elif a.stage == "p3":
        p3(a.vflags)
    elif a.stage == "p4":
        p4(a.big_rho, a.vflags)
    elif a.stage == "p5":
        p5(a.final)
    elif a.stage == "p6":
        p6()
    pareto()


if __name__ == "__main__":
    main()
