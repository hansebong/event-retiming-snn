"""Validate a model-independent minimal-capacity source-cap rule.

At each step choose the smallest positive integer c such that
sum(min(current_count, c)) >= requested_moves. This preserves cap 1 when
possible and increases it only to make the requested gross plan feasible.
Net movement, workload gain, and cross-budget monotonicity are not guaranteed.
Native resized counts/current-time max_dt are inherited from the experiment;
this is not an original-event destination-cap implementation.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

if __name__ == "__main__":
    print("[capacity cap] File loaded; importing runtime libraries.", flush=True)

import torch

import run_aligned_dagger as core
from victim import WorkloadMeter, build_victim

FIELDS = ("idx", "rho", "label", "clean_ok", "adv_ok", "keep", "spikes_clean", "spikes_adv",
          "synops_clean", "synops_adv", "spike_ratio", "synops_ratio", "rho_eff")
INT_FIELDS = {"idx", "label", "clean_ok", "adv_ok", "keep"}


@torch.no_grad()
def minimum_capacity_cap(x, requested):
    """Source capacity only; returns no information about actual victim benefit."""
    requested = int(requested)
    if requested <= 0:
        return 1
    counts = x.round().long()
    if bool((counts < 0).any()) or requested > int(counts.sum()):
        raise ValueError("requested plan exceeds available source events")
    if int((counts > 0).sum()) >= requested:
        return 1
    low, high = 2, int(counts.max())
    while low < high:
        mid = (low + high) // 2
        if int(counts.clamp(max=mid).sum()) >= requested:
            high = mid
        else:
            low = mid + 1
    return low


@torch.no_grad()
def trajectory(a, victim, meter, first, index, label, rho, policy):
    core.rt.check_retiming(first, first)
    def measure(x):
        with meter.record():
            logits = victim(x)
        return int(logits.argmax(1)[0]), float(meter.spikes[0]), float(meter.synops[0])

    clean = measure(first)
    current, traces = first.clone(), []
    for step in range(a.steps):
        gradient = core.teacher_gradient(victim, meter, current, "synops")
        k, _ = core.schedule(first, rho, step, a.steps)
        cap = minimum_capacity_cap(current, k) if policy == "capacity" else int(policy)
        plan = core.rt.plan_greedy(current[0], gradient[0], k, cap, max_dt=a.max_dt)
        selected = int(plan[2].sum())
        if policy == "capacity" and selected != k:
            raise AssertionError("adaptive capacity failed to accommodate requested gross plan")
        traces.append({"idx": index, "rho": rho, "step": step + 1, "policy": policy,
                       "source_cap": cap, "requested": k, "selected": selected,
                       "unspent": k - selected})
        current = core.rt.apply_plan(current[0], plan).unsqueeze(0)
        core.rt.check_retiming(first, current)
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


def cached_vgg(root, protocol, ids):
    """Reuse the just-completed same-ID cap-0/cap-1 VGG control."""
    directory = root / "vgg_source_cap_control_v1"
    meta_path = directory / "run.json"
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["original_protocol"] != protocol or meta["val_ids"] != ids:
        raise ValueError("VGG cap-control cache uses different validation conditions")
    result = {"0": [], "1": []}
    with (directory / "samples.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            cap = str(int(row["source_cap"]))
            result[cap].append({key: int(row[key]) if key in INT_FIELDS else float(row[key])
                                for key in FIELDS})
    expected = {(index, rho) for index in ids for rho in protocol["rho_values"]}
    for rows in result.values():
        if len(rows) != len(expected) or {(r["idx"], r["rho"]) for r in rows} != expected:
            raise ValueError("incomplete VGG cap-control cache")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_root", required=True)
    p.add_argument("--checkpoint_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--models", default="vgg,simple")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--audit_name", default="capacity_cap_v1")
    args = p.parse_args()
    models = [v.strip() for v in args.models.split(",")]
    if not models or len(set(models)) != len(models) or any(v not in core.MODEL_DIRS for v in models):
        p.error("invalid models")
    if Path(args.audit_name).name != args.audit_name or args.audit_name in (".", ".."):
        p.error("audit_name must be a new single folder name")
    root = Path(args.out_root)
    output = root / args.audit_name
    output.mkdir(exist_ok=False)
    all_samples, all_steps, summary, metadata = [], [], [], {}
    shared_ids = None
    started = time.monotonic()
    for name in models:
        protocol = json.loads((root / name / "protocol.json").read_text(encoding="utf-8"))
        if protocol["objective"] != "synops":
            raise ValueError("this control expects the same SynOps teacher for both models")
        a = argparse.Namespace(**protocol)
        a.device, a.data_root, a.workers = args.device, args.data_root, 0
        checkpoint = Path(args.checkpoint_root) / core.MODEL_DIRS[name] / "checkpoint_max.pth"
        a.checkpoint = str(checkpoint)
        core.check_common_args(a)
        if core.protocol_for(a, checkpoint) != protocol:
            raise ValueError("training sources/checkpoint no longer match saved protocol")
        split = json.loads((root / name / "split.json").read_text(encoding="utf-8"))
        ids = split["val_ids"]
        if shared_ids is None:
            shared_ids = ids
        elif ids != shared_ids:
            raise ValueError("models do not use the same validation IDs")
        if not set(ids).isdisjoint(split["train_ids"]):
            raise ValueError("validation overlaps training")
        ds = core.make_dataset(a, train=True)
        if len(ds) != split["dataset_length"]:
            raise ValueError("dataset changed")
        cache = cached_vgg(root, protocol, ids) if name == "vgg" else {}
        # VGG baselines are reused. For SimpleNet, obtain its matched cap-0
        # baseline; cap 1 is also measured to characterize the same-ID tradeoff.
        policies = ("0", "1", "capacity")
        fresh = [policy for policy in policies if policy not in cache]
        torch.manual_seed(a.seed)
        victim = build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
        meter = WorkloadMeter(victim)
        model_rows = [{"model": name, "policy": policy, "origin": "cached_cap_control", **row}
                      for policy, rows in cache.items() for row in rows]
        cached_by_key = {(row["idx"], row["rho"]): row for row in cache.get("0", [])}
        for position, index in enumerate(ids):
            x, label = ds[index]
            x = x.unsqueeze(0).to(a.device).float()
            for rho in a.rho_values:
                for policy in fresh:
                    _, row, trace = trajectory(a, victim, meter, x, index, label, rho, policy)
                    if cached_by_key:
                        old = cached_by_key[(index, rho)]
                        if old["label"] != int(label):
                            raise ValueError("cached input label changed")
                        for metric in ("spikes_clean", "synops_clean"):
                            if not math.isclose(row[metric], old[metric], rel_tol=1e-6, abs_tol=1e-6):
                                raise ValueError("cached input clean workload changed")
                    model_rows.append({"model": name, "policy": policy, "origin": "fresh", **row})
                    all_steps.extend({"model": name, **r} for r in trace)
            print(f"[capacity cap] {name}: {position + 1}/{len(ids)} images; elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        for policy in policies:
            rows = [row for row in model_rows if row["policy"] == policy]
            summary.extend({"model": name, "policy": policy, **row} for row in core.summarize(rows, a.rho_values))
        all_samples.extend(model_rows)
        metadata[name] = {"original_protocol": protocol, "val_ids": ids,
                          "reused_policies": list(cache), "fresh_policies": fresh,
                          "victim_backward_per_fresh_image_rho_policy": a.steps}
        core.write_csv(output / "samples.csv", all_samples)
        core.write_csv(output / "steps.csv", all_steps)
        core.write_csv(output / "summary.csv", summary)
    core.atomic_json(output / "run.json", {
        "args": vars(args), "models": metadata, "source_sha256": core.sha(__file__),
        "parameter_training": False,
        "rule": "smallest integer c >= 1 such that sum(min(current integer count, c)) >= requested chunk",
        "note": "Same rule for both models; no model-ID selection. No workload/net-movement/monotonicity guarantee. Still native-frame outgoing caps, not original-event destination caps.",
    })
    print("[capacity cap] Results: " + str(output / "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
