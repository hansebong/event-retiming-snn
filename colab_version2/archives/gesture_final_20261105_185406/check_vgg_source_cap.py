"""One-variable control: matched validation SynOps teacher, source cap 0 vs 1.

Reuses cap-0 samples from paired_validation_v1 and computes only cap 1. Validates
protocol, IDs and clean workload agreement. No retraining, student changes or
candidate selection. A source cap is NOT a destination-inflow constraint.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

if __name__ == "__main__":
    print("[cap control] File loaded; importing runtime libraries.", flush=True)

import torch

import run_aligned_dagger as core
from victim import WorkloadMeter, build_victim

FIELDS = ("idx", "rho", "label", "clean_ok", "adv_ok", "keep", "spikes_clean", "spikes_adv",
          "synops_clean", "synops_adv", "spike_ratio", "synops_ratio", "rho_eff")
INT_FIELDS = {"idx", "label", "clean_ok", "adv_ok", "keep"}


def load_baseline(folder, model, protocol, ids):
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    saved = meta["models"][model]
    if saved["protocol"] != protocol or saved["val_ids"] != ids:
        raise ValueError("cached cap-0 baseline has different protocol or validation IDs")
    with (folder / "samples.csv").open(encoding="utf-8-sig", newline="") as file:
        selected = [row for row in csv.DictReader(file)
                    if row["model"] == model and row["policy"] == "teacher_synops"]
    rows = [{key: int(row[key]) if key in INT_FIELDS else float(row[key]) for key in FIELDS}
            for row in selected]
    expected = {(index, rho) for index in ids for rho in protocol["rho_values"]}
    by_key = {(row["idx"], row["rho"]): row for row in rows}
    if len(rows) != len(expected) or set(by_key) != expected:
        raise ValueError("cached teacher rows are incomplete or duplicated")
    return by_key


@torch.no_grad()
def teacher_attack(a, victim, meter, first, index, label, rho, source_cap):
    def measure(x):
        with meter.record():
            logits = victim(x)
        return int(logits.argmax(1)[0]), float(meter.spikes[0]), float(meter.synops[0])

    clean = measure(first)
    current, traces, selected_total = first.clone(), [], 0
    for step in range(a.steps):
        gradient = core.teacher_gradient(victim, meter, current, "synops")
        requested, _ = core.schedule(first, rho, step, a.steps)
        capacity = current.round().long()
        if source_cap:
            capacity = capacity.clamp(max=source_cap)
        capacity = int(capacity.sum())
        plan = core.rt.plan_greedy(current[0], gradient[0], requested, source_cap, max_dt=a.max_dt)
        selected = int(plan[2].sum())
        if selected != min(requested, capacity):
            raise AssertionError("planner differs from expected finite-score source capacity")
        selected_total += selected
        current = core.rt.apply_plan(current[0], plan).unsqueeze(0)
        core.rt.check_retiming(first, current)
        traces.append({"idx": index, "rho": rho, "source_cap": source_cap, "step": step + 1,
                       "requested": requested, "source_capacity": capacity,
                       "selected": selected, "unspent": requested - selected})
    final = measure(current)
    row = {
        "idx": index, "rho": rho, "label": int(label),
        "clean_ok": int(clean[0] == int(label)), "adv_ok": int(final[0] == int(label)),
        "keep": int(final[0] == clean[0]),
        "spikes_clean": clean[1], "spikes_adv": final[1],
        "synops_clean": clean[2], "synops_adv": final[2],
        "spike_ratio": core.relative(final[1], clean[1]),
        "synops_ratio": core.relative(final[2], clean[2]),
        "rho_eff": float(core.rt.rho_eff(first, current)[0]),
    }
    return current, row, traces


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_root", required=True)
    p.add_argument("--checkpoint_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--baseline_name", default="paired_validation_v1")
    p.add_argument("--audit_name", default="vgg_source_cap_control_v1")
    args = p.parse_args()
    for name in (args.baseline_name, args.audit_name):
        if Path(name).name != name or name in (".", ".."):
            p.error("baseline/audit names must be single folder names")
    root, model = Path(args.out_root), "vgg"
    protocol = json.loads((root / model / "protocol.json").read_text(encoding="utf-8"))
    if protocol["source_cap"] != 0 or protocol["objective"] != "synops":
        p.error("this control expects the saved source-cap-0, SynOps-teacher experiment")
    a = argparse.Namespace(**protocol)
    a.device, a.data_root, a.workers = args.device, args.data_root, 0
    checkpoint = Path(args.checkpoint_root) / core.MODEL_DIRS[model] / "checkpoint_max.pth"
    a.checkpoint = str(checkpoint)
    core.check_common_args(a)
    if core.protocol_for(a, checkpoint) != protocol:
        raise ValueError("original training code or victim checkpoint changed")
    split = json.loads((root / model / "split.json").read_text(encoding="utf-8"))
    ids = split["val_ids"]
    if not set(ids).isdisjoint(split["train_ids"]):
        raise ValueError("validation IDs overlap training")
    baseline = load_baseline(root / args.baseline_name, model, protocol, ids)
    ds = core.make_dataset(a, train=True)
    if len(ds) != split["dataset_length"]:
        raise ValueError("dataset size changed")
    torch.manual_seed(a.seed)
    victim = build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = WorkloadMeter(victim)
    output = root / args.audit_name
    output.mkdir(exist_ok=False)
    rows, traces, pairs = [], [], []
    started = time.monotonic()
    for position, index in enumerate(ids):
        x, label = ds[index]
        x = x.unsqueeze(0).to(a.device).float()
        for rho in a.rho_values:
            _, fresh, trace = teacher_attack(a, victim, meter, x, index, label, rho, 1)
            cached = baseline[(index, rho)]
            if cached["label"] != int(label) or cached["clean_ok"] != fresh["clean_ok"]:
                raise ValueError("baseline clean labels/predictions differ")
            for metric in ("spikes_clean", "synops_clean"):
                if not math.isclose(cached[metric], fresh[metric], rel_tol=1e-6, abs_tol=1e-6):
                    raise ValueError("baseline clean workload differs; input/preprocessing may have changed")
            rows.extend([{"source_cap": 0, "origin": "cached_matched_baseline", **cached},
                         {"source_cap": 1, "origin": "fresh_teacher", **fresh}])
            traces.extend(trace)
            pairs.append({"idx": index, "rho": rho,
                          "spike_ratio_cap0": cached["spike_ratio"], "spike_ratio_cap1": fresh["spike_ratio"],
                          "synops_ratio_cap0": cached["synops_ratio"], "synops_ratio_cap1": fresh["synops_ratio"],
                          "rho_eff_cap0": cached["rho_eff"], "rho_eff_cap1": fresh["rho_eff"]})
        core.write_csv(output / "samples.csv", rows)
        core.write_csv(output / "cap1_steps.csv", traces)
        core.write_csv(output / "paired.csv", pairs)
        print(f"[cap control] cap 1: {position + 1}/{len(ids)} images; elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
    summary = []
    for cap in (0, 1):
        group = [row for row in rows if row["source_cap"] == cap]
        summary.extend({"model": model, "policy": "teacher_synops", "source_cap": cap, **row}
                       for row in core.summarize(group, a.rho_values))
    core.write_csv(output / "summary.csv", summary)
    core.atomic_json(output / "run.json", {
        "args": vars(args), "original_protocol": protocol, "val_ids": ids,
        "source_sha256": core.sha(__file__), "parameter_training": False,
        "cached_cap0": str(root / args.baseline_name),
        "fresh_cap1_victim_backward_per_image_rho": a.steps,
        "fresh_cap1_victim_forwards_per_image_rho": a.steps + 2,
        "only_intervention": "per-plan outgoing source cap changes from 0 to 1; not a destination cap",
    })
    print("[cap control] Results: " + str(output / "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
