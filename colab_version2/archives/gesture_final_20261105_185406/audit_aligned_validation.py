"""Compare final student and teacher on the SAME held-out aligned validation IDs.

Also compare teacher/student plans at each actual final-student prefix, recording
both first-order utility and measured finite workload changes. No weights train.
This diagnostic uses input BPTT; its extra probes are not attack-time cost results.
Original training sources, protocols, labels, and checkpoints remain unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

if __name__ == "__main__":
    print("[paired audit] File loaded; importing runtime libraries.", flush=True)

import torch

import run_aligned_dagger as core
from selector import normalize_target
from victim import WorkloadMeter, build_victim, extract_state


def average(values):
    values = [float(v) for v in values if math.isfinite(float(v))]
    return sum(values) / len(values) if values else math.nan


@torch.no_grad()
def measure(victim, meter, x):
    with meter.record():
        logits = victim(x)
    return {"pred": int(logits.argmax(1)[0]), "spikes": float(meter.spikes[0]), "synops": float(meter.synops[0])}


def outcome(first, adv, clean, final, index, label, rho, steps, teacher=False):
    return {
        "idx": index, "rho": rho, "label": int(label),
        "clean_ok": int(clean["pred"] == int(label)), "adv_ok": int(final["pred"] == int(label)),
        "keep": int(final["pred"] == clean["pred"]),
        "spikes_clean": clean["spikes"], "spikes_adv": final["spikes"],
        "synops_clean": clean["synops"], "synops_adv": final["synops"],
        "spike_ratio": core.relative(final["spikes"], clean["spikes"]),
        "synops_ratio": core.relative(final["synops"], clean["synops"]),
        "rho_eff": float(core.rt.rho_eff(first, adv)[0]),
        "policy_backward": steps if teacher else 0,
        "extra_audit_backward": 0 if teacher else steps,
    }


@torch.no_grad()
def paired_attack(a, victim, meter, student, first, index, label, rho):
    current = first.clone()
    prefixes = []
    clean = None
    for step in range(a.steps):
        state = extract_state(victim, meter, current)
        before = {"pred": int(state["logits"].argmax(1)[0]),
                  "spikes": float(state["spikes"][0]), "synops": float(state["synops"][0])}
        if clean is None:
            clean = before
        k, context = core.schedule(first, rho, step, a.steps)
        score = student(current, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])
        gradient = core.teacher_gradient(victim, meter, current, a.objective)
        target = normalize_target(gradient, current)
        teacher_plan = core.rt.plan_greedy(current[0], gradient[0], k, a.source_cap, max_dt=a.max_dt)
        student_plan = core.rt.plan_greedy(current[0], score[0], k, a.source_cap, max_dt=a.max_dt)
        teacher_input = core.rt.apply_plan(current[0], teacher_plan).unsqueeze(0)
        student_input = core.rt.apply_plan(current[0], student_plan).unsqueeze(0)
        core.rt.check_retiming(first, teacher_input)
        core.rt.check_retiming(first, student_input)
        teacher_actual = measure(victim, meter, teacher_input)
        student_actual = measure(victim, meter, student_input)
        u_teacher = core.rt.utility(target[0], teacher_plan)
        u_student = core.rt.utility(target[0], student_plan)
        row = {
            "idx": index, "rho": rho, "step": step + 1, "k": k,
            "teacher_utility": u_teacher, "student_utility": u_student,
            "linear_utility_ratio": u_student / u_teacher if u_teacher > 0 else math.nan,
        }
        for metric in ("spikes", "synops"):
            row[metric + "_before"] = before[metric]
            for policy, result in (("teacher", teacher_actual), ("student", student_actual)):
                delta = result[metric] - before[metric]
                row[policy + "_delta_" + metric] = delta
                row[policy + "_delta_" + metric + "_over_clean"] = core.relative(delta, clean[metric])
        prefixes.append(row)
        # The teacher probe NEVER controls the student action. Reset-on-forward
        # victim execution makes candidate evaluations independent.
        current = student_input
    return current, outcome(first, current, clean, student_actual, index, label, rho, a.steps), prefixes


@torch.no_grad()
def teacher_trajectory(a, victim, meter, first, index, label, rho):
    clean = measure(victim, meter, first)
    score = lambda current: core.teacher_gradient(victim, meter, current, a.objective)
    adv = core.rt.retime(first, rho, "greedy", steps=a.steps, score_fn=score,
                         max_per_voxel=a.source_cap, max_dt=a.max_dt)
    core.rt.check_retiming(first, adv)
    final = measure(victim, meter, adv)
    return adv, outcome(first, adv, clean, final, index, label, rho, a.steps, teacher=True)


def prefix_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["rho"], row["step"])].append(row)
    result = []
    for (model, rho, step), group in sorted(groups.items()):
        out = {"model": model, "rho": rho, "step": step, "n": len(group),
               "valid_utility_records": sum(r["teacher_utility"] > 0 for r in group),
               "mean_linear_utility_ratio": average(r["linear_utility_ratio"] for r in group)}
        for metric in ("spikes", "synops"):
            for policy in ("teacher", "student"):
                key = policy + "_delta_" + metric + "_over_clean"
                out["mean_" + key] = average(r[key] for r in group)
        result.append(out)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_root", required=True)
    p.add_argument("--checkpoint_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--models", default="vgg", help="vgg or vgg,simple; defaults to the unresolved VGG case")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--audit_name", default="paired_validation_v1")
    args = p.parse_args()
    models = [v.strip() for v in args.models.split(",")]
    if not models or len(set(models)) != len(models) or any(v not in core.MODEL_DIRS for v in models):
        p.error("models must be distinct values from vgg,simple")
    if Path(args.audit_name).name != args.audit_name or args.audit_name in (".", ".."):
        p.error("audit_name must be a single new folder name")
    root = Path(args.out_root)
    output = root / args.audit_name
    output.mkdir(exist_ok=False)
    all_samples, all_prefixes, all_summary, meta = [], [], [], {}
    started = time.monotonic()
    for name in models:
        protocol = json.loads((root / name / "protocol.json").read_text(encoding="utf-8"))
        a = argparse.Namespace(**protocol)
        a.data_root, a.device, a.workers = args.data_root, args.device, 0
        checkpoint = Path(args.checkpoint_root) / core.MODEL_DIRS[name] / "checkpoint_max.pth"
        a.checkpoint = str(checkpoint)
        core.check_common_args(a)
        if core.protocol_for(a, checkpoint) != protocol:
            raise ValueError("training code/checkpoint differs from saved protocol")
        split = json.loads((root / name / "split.json").read_text(encoding="utf-8"))
        ids = split["val_ids"]
        if not set(ids).isdisjoint(split["train_ids"]):
            raise ValueError("validation IDs overlap training")
        ds = core.make_dataset(a, train=True)
        if len(ds) != split["dataset_length"]:
            raise ValueError("training dataset size changed")
        torch.manual_seed(a.seed)
        victim = build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
        meter = WorkloadMeter(victim)
        student = core.load_student(root / name / "dagger" / "best.pt", a.device, protocol)
        samples = []
        for position, index in enumerate(ids):
            x, label = ds[index]
            x = x.unsqueeze(0).to(a.device).float()
            for rho in a.rho_values:
                _, student_row, prefixes = paired_attack(a, victim, meter, student, x, index, label, rho)
                if position == 0:
                    reference = core.attack_sample(a, victim, meter, student, x, label, index, rho)
                    for field in ("spikes_adv", "synops_adv", "adv_ok", "rho_eff"):
                        if not math.isclose(student_row[field], reference[field], rel_tol=1e-6, abs_tol=1e-6):
                            raise AssertionError("audit probes changed final student trajectory")
                _, teacher_row = teacher_trajectory(a, victim, meter, x, index, label, rho)
                samples.extend([{"model": name, "policy": "dagger", **student_row},
                                {"model": name, "policy": "teacher_" + a.objective, **teacher_row}])
                all_prefixes.extend({"model": name, **row} for row in prefixes)
            print(f"[paired audit] {name} {position + 1}/{len(ids)} images, elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        for policy in ("dagger", "teacher_" + a.objective):
            group = [row for row in samples if row["policy"] == policy]
            all_summary.extend({"model": name, "policy": policy, **row}
                               for row in core.summarize(group, a.rho_values))
        all_samples.extend(samples)
        meta[name] = {"protocol": protocol, "val_ids": ids,
                      "input_bptt_per_image_rho": 2 * a.steps,
                      "extra_policy_equivalence_checks": "first image at each rho"}
        core.write_csv(output / "summary.csv", all_summary)
        core.write_csv(output / "samples.csv", all_samples)
        core.write_csv(output / "prefixes.csv", all_prefixes)
        core.write_csv(output / "prefix_summary.csv", prefix_summary(all_prefixes))
    core.atomic_json(output / "run.json", {
        "args": vars(args), "models": meta, "source_sha256": core.sha(__file__),
        "parameter_training": False,
        "note": "Uses diagnostic input BPTT and candidate victim forwards. Student actions never use teacher probes. Not attack-time cost results.",
    })
    print("[paired audit] Results: " + str(output), flush=True)


if __name__ == "__main__":
    main()
