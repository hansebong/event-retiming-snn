"""Validate a measured-candidate teacher before doing any more retraining.

Four decision rounds are NOT four forwards: this offline teacher uses BPTT and
many candidate forwards. Reuses the aligned experiment's exact validation IDs
and constraints, including its native resized counts and source cap semantics.
No parameters or existing training artifacts change. Budgets run independently.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

if __name__ == "__main__":
    print("[finite teacher] File loaded; importing runtime libraries.", flush=True)

import torch

import run_aligned_dagger as core
from victim import WorkloadMeter, build_victim


@torch.no_grad()
def measure(victim, meter, x):
    with meter.record():
        logits = victim(x)
    return {"pred": int(logits.argmax(1)[0]), "spikes": float(meter.spikes[0]), "synops": float(meter.synops[0])}


def acceptable(before, candidate):
    return (candidate["spikes"] >= before["spikes"]
            and candidate["synops"] >= before["synops"])


def candidate_rank(before, clean, candidate, moves):
    # Primary goal: spikes. SynOps breaks ties; fewer moves break remaining ties.
    return ((candidate["spikes"] - before["spikes"]) / max(clean["spikes"], 1.),
            (candidate["synops"] - before["synops"]) / max(clean["synops"], 1.),
            -int(moves))


@torch.no_grad()
def finite_teacher(a, victim, meter, first, index, label, rho, fractions):
    counts = {"victim_forwards": 0, "victim_backward": 0, "candidate_forwards": 0}

    def observe(x, candidate=False):
        counts["victim_forwards"] += 1
        counts["candidate_forwards"] += int(candidate)
        return measure(victim, meter, x)

    clean = observe(first)
    current, before = first.clone(), clean
    steps, candidates = [], []
    spent = 0
    total_budget = int(core.rt.budget(first, rho)[0])
    for step in range(a.steps):
        requested, _ = core.schedule(first, rho, step, a.steps)
        best_input, best_actual = current, before
        best_choice = {"objective": "noop", "fraction": 0., "requested": 0,
                       "moves": 0, "max_dt": 0}
        best_rank = candidate_rank(before, clean, before, 0)
        step_candidates = [{
            "idx": index, "rho": rho, "step": step + 1, "candidate": 0,
            "objective": "noop", "fraction": 0., "requested": 0, "moves": 0,
            "spike_delta": 0., "synops_delta": 0., "acceptable": 1, "chosen": 0,
        }]
        best_index = 0
        if requested > 0:
            sizes = {}
            for fraction in fractions:
                sizes.setdefault(max(1, int(requested * fraction)), fraction)
            for objective in ("synops", "spikes"):
                gradient = core.teacher_gradient(victim, meter, current, objective)
                counts["victim_forwards"] += 1
                counts["victim_backward"] += 1
                for size, fraction in sizes.items():
                    plan = core.rt.plan_greedy(current[0], gradient[0], size, a.source_cap,
                                               max_dt=a.max_dt)
                    moves = int(plan[2].sum())
                    trial = core.rt.apply_plan(current[0], plan).unsqueeze(0)
                    core.rt.check_retiming(first, trial)
                    actual = observe(trial, candidate=True)
                    eligible = acceptable(before, actual)
                    candidate_id = len(step_candidates)
                    step_candidates.append({
                        "idx": index, "rho": rho, "step": step + 1, "candidate": candidate_id,
                        "objective": objective, "fraction": fraction,
                        "requested": size, "moves": moves,
                        "spike_delta": actual["spikes"] - before["spikes"],
                        "synops_delta": actual["synops"] - before["synops"],
                        "acceptable": int(eligible), "chosen": 0,
                    })
                    rank = candidate_rank(before, clean, actual, moves)
                    if eligible and rank > best_rank:
                        site_count = current[0, 0].numel()
                        distance = (plan[0] // site_count - plan[1] // site_count).abs()
                        best_input, best_actual, best_rank, best_index = trial, actual, rank, candidate_id
                        best_choice = {"objective": objective, "fraction": fraction,
                                       "requested": size, "moves": moves,
                                       "max_dt": int(distance.max()) if distance.numel() else 0}
        step_candidates[best_index]["chosen"] = 1
        candidates.extend(step_candidates)
        spent += best_choice["moves"]
        if spent > total_budget or best_choice["requested"] > requested:
            raise AssertionError("teacher exceeded movement budget")
        if not acceptable(before, best_actual):
            raise AssertionError("selected candidate decreased measured workload")
        steps.append({
            "idx": index, "rho": rho, "step": step + 1,
            "step_budget": requested, "selected_objective": best_choice["objective"],
            "selected_fraction": best_choice["fraction"], "selected_moves": best_choice["moves"],
            "selected_max_dt": best_choice["max_dt"],
            "spikes_before": before["spikes"], "spikes_after": best_actual["spikes"],
            "synops_before": before["synops"], "synops_after": best_actual["synops"],
            "spike_delta_over_clean": core.relative(best_actual["spikes"] - before["spikes"], clean["spikes"]),
            "synops_delta_over_clean": core.relative(best_actual["synops"] - before["synops"], clean["synops"]),
        })
        current, before = best_input, best_actual
    # Re-measure once to detect non-reproducible victim execution rather than
    # presenting cached candidate values as an independently verified endpoint.
    final = observe(current)
    for metric in ("spikes", "synops"):
        if not math.isclose(final[metric], before[metric], rel_tol=1e-6, abs_tol=1e-6):
            raise AssertionError("victim endpoint differs from selected candidate measurement")
    core.rt.check_retiming(first, current)
    row = {
        "idx": index, "rho": rho, "label": int(label),
        "clean_ok": int(clean["pred"] == int(label)), "adv_ok": int(final["pred"] == int(label)),
        "keep": int(final["pred"] == clean["pred"]),
        "spikes_clean": clean["spikes"], "spikes_adv": final["spikes"],
        "synops_clean": clean["synops"], "synops_adv": final["synops"],
        "spike_ratio": core.relative(final["spikes"], clean["spikes"]),
        "synops_ratio": core.relative(final["synops"], clean["synops"]),
        "rho_eff": float(core.rt.rho_eff(first, current)[0]),
        "budget": total_budget, "selected_moves": spent, "unspent": total_budget - spent,
        "noop_steps": sum(s["selected_objective"] == "noop" for s in steps),
        "gross_fraction": core.relative(spent, float(first.sum())), **counts,
    }
    return current, row, steps, candidates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_root", required=True)
    p.add_argument("--checkpoint_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--models", default="vgg")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fractions", default="1,0.5,0.25,0.125")
    p.add_argument("--audit_name", default="finite_teacher_v1")
    p.add_argument("--baseline_name", default="paired_validation_v1")
    args = p.parse_args()
    models = [v.strip() for v in args.models.split(",")]
    if not models or len(set(models)) != len(models) or any(v not in core.MODEL_DIRS for v in models):
        p.error("invalid models")
    for name in (args.audit_name, args.baseline_name):
        if Path(name).name != name or name in (".", ".."):
            p.error("output/baseline names must be single folder names")
    try:
        fractions = [float(v) for v in args.fractions.split(",")]
    except ValueError:
        p.error("invalid fractions")
    if not fractions or len(set(fractions)) != len(fractions) or any(
            not math.isfinite(v) or not 0 < v <= 1 for v in fractions):
        p.error("fractions must be distinct finite values in (0,1]")
    root, started = Path(args.out_root), time.monotonic()
    output = root / args.audit_name
    output.mkdir(exist_ok=False)
    samples, steps, candidates, summary, metadata = [], [], [], [], {}
    baseline_dir = root / args.baseline_name
    baseline_meta = json.loads((baseline_dir / "run.json").read_text(encoding="utf-8")) if (baseline_dir / "run.json").exists() else None
    baseline_rows = []
    if baseline_meta is not None:
        with (baseline_dir / "summary.csv").open(encoding="utf-8-sig", newline="") as file:
            baseline_rows = list(csv.DictReader(file))
    comparison = []
    common_columns = ("model", "policy", "rho", "n", "mean_clean_ok", "mean_adv_ok",
                      "mean_spike_ratio", "mean_synops_ratio", "mean_rho_eff")
    for name in models:
        protocol = json.loads((root / name / "protocol.json").read_text(encoding="utf-8"))
        a = argparse.Namespace(**protocol)
        a.data_root, a.device, a.workers = args.data_root, args.device, 0
        checkpoint = Path(args.checkpoint_root) / core.MODEL_DIRS[name] / "checkpoint_max.pth"
        a.checkpoint = str(checkpoint)
        core.check_common_args(a)
        if core.protocol_for(a, checkpoint) != protocol:
            raise ValueError("original training code/checkpoint no longer matches protocol")
        split = json.loads((root / name / "split.json").read_text(encoding="utf-8"))
        ids = split["val_ids"]
        if not set(ids).isdisjoint(split["train_ids"]):
            raise ValueError("validation overlaps training")
        ds = core.make_dataset(a, train=True)
        if len(ds) != split["dataset_length"]:
            raise ValueError("dataset size changed")
        torch.manual_seed(a.seed)
        victim = build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
        meter = WorkloadMeter(victim)
        model_samples = []
        for position, index in enumerate(ids):
            x, label = ds[index]
            x = x.unsqueeze(0).to(a.device).float()
            for rho in a.rho_values:
                _, row, trace, trials = finite_teacher(a, victim, meter, x, index, label, rho, fractions)
                model_samples.append({"model": name, "policy": "finite_verified_offline", **row})
                steps.extend({"model": name, **r} for r in trace)
                candidates.extend({"model": name, **r} for r in trials)
            print(f"[finite teacher] {name} {position + 1}/{len(ids)} images; elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        model_summary = [{"model": name, "policy": "finite_verified_offline", **r}
                         for r in core.summarize(model_samples, a.rho_values)]
        for row in model_summary:
            group = [r for r in model_samples if r["rho"] == row["rho"]]
            for field in ("selected_moves", "unspent", "noop_steps", "gross_fraction",
                          "victim_forwards", "victim_backward", "candidate_forwards"):
                row["mean_" + field] = core.finite_mean(r[field] for r in group)
        summary.extend(model_summary)
        samples.extend(model_samples)
        metadata[name] = {"protocol": protocol, "val_ids": ids}
        old = baseline_meta.get("models", {}).get(name) if baseline_meta else None
        if old is not None:
            if old["protocol"] != protocol or old["val_ids"] != ids:
                raise ValueError("paired baseline uses different conditions or validation IDs")
            comparison.extend({key: row[key] for key in common_columns}
                              for row in baseline_rows if row["model"] == name)
        comparison.extend({key: row[key] for key in common_columns} for row in model_summary)
        core.write_csv(output / "samples.csv", samples)
        core.write_csv(output / "steps.csv", steps)
        core.write_csv(output / "candidates.csv", candidates)
        core.write_csv(output / "summary.csv", summary)
        core.write_csv(output / "comparison.csv", comparison)
    core.atomic_json(output / "run.json", {
        "args": vars(args), "models": metadata, "fractions": fractions,
        "source_sha256": core.sha(__file__), "parameter_training": False,
        "criterion": "both measured metrics nondecreasing; prioritize spike gain, then SynOps gain, then fewer moves; noop always available",
        "note": "Offline input BPTT and candidate forwards are counted. Four decision rounds are not four forwards. No cross-rho monotonicity guarantee.",
    })
    print("[finite teacher] Results: " + str(output), flush=True)


if __name__ == "__main__":
    main()
