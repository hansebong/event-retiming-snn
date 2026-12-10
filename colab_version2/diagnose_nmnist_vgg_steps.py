"""Replay the saved N-MNIST VGG SynOps teacher with finite step measurements.

No training or planner change. Instrument the original capacity trajectory and
require final outputs/traces to match its cached probe. Additional victim
forwards measure each step, but there are still only `steps` victim backwards.
This is a diagnostic, not the deployed zero-backward selector attack.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    print("[VGG step audit] Loading diagnostic libraries.", flush=True)

import continue_nmnist_measured as bridge

nm, core, torch = bridge.original, bridge.core, bridge.torch
capacity = nm.capacity
VERSION = "nmnist-vgg-finite-step-audit-v1"


@torch.no_grad()
def observed_trajectory(a, victim, meter, first, index, label, rho):
    original_plan, original_apply = core.rt.plan_greedy, core.rt.apply_plan
    observed = []
    clean = None

    def plan(x, score, k, max_per_voxel=0, dest_rank=0, max_dt=0):
        nonlocal clean
        result = original_plan(x, score, k, max_per_voxel, dest_rank, max_dt)
        before_sp, before_so = float(meter.spikes[0].detach()), float(meter.synops[0].detach())
        if clean is None:
            clean = before_sp, before_so
        src, dst, amount = result
        score_flat = score.flatten().float()
        gain = score_flat[dst] - score_flat[src]
        selected = int(amount.sum())
        negative = int(amount[gain < 0].sum())
        observed.append({"idx": index, "rho": rho, "step": len(observed) + 1,
                         "requested": int(k), "selected": selected, "unspent": int(k) - selected,
                         "source_cap": int(max_per_voxel), "spikes_before": before_sp, "synops_before": before_so,
                         "linear_utility": core.rt.utility(score, result),
                         "selected_pred_negative_fraction": negative / selected if selected else math.nan})
        return result

    def apply(x, move):
        after = original_apply(x, move)
        with meter.record():
            victim(after.unsqueeze(0))
        sp, so = float(meter.spikes[0]), float(meter.synops[0])
        row = observed[-1]
        row.update(spikes_after=sp, synops_after=so,
                   actual_delta_spikes_pct_clean=100 * core.relative(sp - row["spikes_before"], clean[0]),
                   actual_delta_synops_pct_clean=100 * core.relative(so - row["synops_before"], clean[1]),
                   spike_increase_after_pct=100 * (core.relative(sp, clean[0]) - 1),
                   synops_increase_after_pct=100 * (core.relative(so, clean[1]) - 1),
                   rho_eff_after=float(core.rt.rho_eff(first, after.unsqueeze(0))[0]))
        return after

    with patch.object(core.rt, "plan_greedy", plan), patch.object(core.rt, "apply_plan", apply):
        adv, row, trace = capacity.trajectory(a, victim, meter, first, index, label, rho, "capacity")
    if len(observed) != a.steps:
        raise AssertionError("unexpected diagnostic step count")
    row.update(victim_backward=a.steps, selector_forwards=0, victim_forwards=2 * a.steps + 2)
    return adv, row, trace, observed


def publish(out, records, rhos):
    rows = [r for record in records for r in record["rows"]]
    steps = [r for record in records for r in record["steps"]]
    keys = ("requested", "selected", "unspent", "source_cap", "linear_utility",
            "selected_pred_negative_fraction", "actual_delta_spikes_pct_clean", "actual_delta_synops_pct_clean",
            "spike_increase_after_pct", "synops_increase_after_pct", "rho_eff_after")
    summary = []
    for rho in rhos:
        for step in sorted({row["step"] for row in steps}):
            group = [row for row in steps if row["rho"] == rho and row["step"] == step]
            summary.append({"model": "vgg", "rho": rho, "step": step, "n": len(group),
                            **{"mean_" + key: core.finite_mean(row[key] for row in group) for key in keys}})
    core.write_csv(out / "samples.csv", rows)
    core.write_csv(out / "steps.csv", steps)
    core.write_csv(out / "step_summary.csv", summary)
    core.write_csv(out / "summary.csv", core.summarize(rows, rhos))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    bridge.configure_numeric()
    root, out = Path(args.experiment_root), Path(args.out_dir)
    experiment = nm.read_json(root / "experiment.json")
    policy = experiment["measured_baseline_continuation"]
    bridge.validate_adoption(argparse.Namespace(out_root=str(root)), policy)
    for path, digest in ((nm.__file__, experiment["adapter_sha256"]),
                         (bridge.__file__, policy["continuation_sha256"]),
                         (nm.shared.__file__, experiment["shared_helpers_sha256"]),
                         (capacity.__file__, experiment["capacity_reference"]["planner_sha256"])):
        if core.sha(path) != digest:
            raise ValueError("original source changed: " + str(path))
    nm.shared.check_sources(experiment["capacity_reference"])
    if (experiment["torch_version"] != str(torch.__version__) or experiment["device"] != args.device or
            experiment["tonic_version"] != nm.package_version("tonic")):
        raise ValueError("runtime differs from cached probe")
    profile = next(p for p in experiment["profiles"] if p["model"] == "vgg")
    nm.check_victim(profile)
    directory = root / "probe" / "vgg"
    split, done = nm.read_json(directory / "split.json"), nm.read_json(directory / "done.json")
    if split["val_ids"] != done["val_ids"] or done["checkpoint_sha256"] != profile["checkpoint_sha256"]:
        raise ValueError("probe validation/checkpoint differs")
    record_paths = [directory / f"sample{index:05d}.json" for index in split["val_ids"]]
    manifest = {"format": VERSION, "source_sha256": core.sha(__file__), "experiment_sha256": core.sha(root / "experiment.json"),
                "checkpoint_sha256": profile["checkpoint_sha256"], "split_sha256": core.sha(directory / "split.json"),
                "cached_records_sha256": [core.sha(path) for path in record_paths],
                "victim_backward": experiment["capacity_reference"]["steps"],
                "victim_forwards": 2 * experiment["capacity_reference"]["steps"] + 2,
                "selector_forwards": 0, "parameter_training": False}
    meta = out / "run.json"
    if meta.exists():
        if nm.read_json(meta) != manifest:
            raise ValueError("diagnostic inputs changed")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("diagnostic output is nonempty without its manifest")
        out.mkdir(parents=True, exist_ok=True)
        core.atomic_json(meta, manifest)
    if (out / "done.json").exists():
        print("[VGG step audit] Already complete: " + str(out / "step_summary.csv"), flush=True)
        return
    local = argparse.Namespace(device=args.device, data_root=experiment["data_root"],
                               checkpoint_root=str(Path(profile["checkpoint"]).parent.parent))
    a = nm.config(local, experiment["capacity_reference"], profile)
    dataset = core.make_dataset(a, train=True)
    if nm.split_for(a, dataset) != split:
        raise ValueError("training dataset split changed")
    victim = nm.heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = nm.heads.WorkloadMeter(victim)
    records = []
    for position, (index, reference) in enumerate(zip(split["val_ids"], record_paths), 1):
        path = out / f"sample{index:05d}.json"
        cached = nm.read_json(reference)
        x, label = dataset[index]
        digest = hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
        if cached["input_sha256"] != digest or cached["label"] != int(label):
            raise ValueError("cached probe input changed")
        if path.exists():
            record = nm.read_json(path)
        else:
            rows, observed = [], []
            x = x.unsqueeze(0).to(a.device).float()
            for rho in a.rho_values:
                _, row, trace, steps = observed_trajectory(a, victim, meter, x, index, label, rho)
                old = next(r for r in cached["rows"] if r["rho"] == rho)
                if any(row[key] != old[key] for key in capacity.FIELDS):
                    raise ValueError("diagnostic replay differs from cached teacher results")
                if trace != [r for r in cached["traces"] if r["rho"] == rho]:
                    raise ValueError("diagnostic planner differs from cached teacher trace")
                rows.append(row)
                observed.extend(steps)
            record = {"idx": index, "rows": rows, "steps": observed}
            core.atomic_json(path, record)
        records.append(record)
        publish(out, records, a.rho_values)
        print(f"[VGG step audit] {position}/{len(split['val_ids'])} saved; replay matched", flush=True)
    nm.check_victim(profile)
    core.atomic_json(out / "done.json", {"manifest": manifest, "cached_probe_parity_verified": True})
    print("[VGG step audit] Complete: " + str(out / "step_summary.csv"), flush=True)


if __name__ == "__main__":
    main()
