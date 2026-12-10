"""Evaluate frozen DAgger weights with the shared capacity-based planner.

No training or teacher BPTT. The original score/state pipeline is reused; only
plan_greedy's outgoing cap is replaced by the minimum feasible source cap.
This is an inference-planner intervention on weights trained with cap 0, not
a claim that the old training protocol already used capacity-based plans.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    print("[selector capacity] File loaded; importing runtime libraries.", flush=True)

import torch

import run_aligned_dagger as core
import check_capacity_cap as capacity
from victim import WorkloadMeter, build_victim


@torch.no_grad()
def selector_sample(a, victim, meter, student, x, label, index, rho, policy):
    if policy not in ("original", "capacity"):
        raise ValueError("unknown selector planner")
    original_plan = core.rt.plan_greedy
    trace = []

    def observed_plan(current, score, k, max_per_voxel=0, dest_rank=0, max_dt=0):
        if not bool(torch.isfinite(score).all()):
            raise ValueError("non-finite selector scores")
        cap = capacity.minimum_capacity_cap(current, k) if policy == "capacity" else max_per_voxel
        plan = original_plan(current, score, k, cap, dest_rank, max_dt)
        moved = int(plan[2].sum())
        if policy == "capacity" and moved != k:
            raise AssertionError("capacity rule did not accommodate requested gross moves")
        trace.append({"idx": index, "rho": rho, "policy": policy,
                      "plan_call": len(trace) + 1, "source_cap": cap,
                      "requested": k, "selected": moved, "unspent": k - moved})
        return plan

    # Reuse attack_sample itself, including budget context and workload recording.
    # The observer is restored even if an exception occurs.
    with patch.object(core.rt, "plan_greedy", observed_plan):
        row = core.attack_sample(a, victim, meter, student, x, label, index, rho)
    if row["victim_backward"] != 0 or row["selector_forwards"] != a.steps:
        raise AssertionError("unexpected frozen-selector execution cost")
    return row, trace


def teacher_reference(root, folder_name, name, protocol, ids):
    folder = root / folder_name
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    saved = meta["models"][name]
    if saved["original_protocol"] != protocol or saved["val_ids"] != ids:
        raise ValueError("capacity teacher uses different validation conditions")
    if meta["source_sha256"] != core.sha(capacity.__file__):
        raise ValueError("capacity rule differs from the already measured teacher rule")
    with (folder / "samples.csv").open(encoding="utf-8-sig", newline="") as file:
        selected = [r for r in csv.DictReader(file) if r["model"] == name and r["policy"] == "capacity"]
    fields = ("idx", "rho", "label", "clean_ok", "adv_ok", "keep", "spikes_clean", "spikes_adv",
              "synops_clean", "synops_adv", "spike_ratio", "synops_ratio", "rho_eff")
    ints = {"idx", "label", "clean_ok", "adv_ok", "keep"}
    rows = [{key: int(row[key]) if key in ints else float(row[key]) for key in fields} for row in selected]
    expected = {(i, rho) for i in ids for rho in protocol["rho_values"]}
    result = {(r["idx"], r["rho"]): r for r in rows}
    if len(rows) != len(expected) or set(result) != expected:
        raise ValueError("capacity teacher reference is incomplete")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_root", required=True)
    p.add_argument("--checkpoint_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--models", default="vgg,simple")
    p.add_argument("--policies", default="original,capacity")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n_test", type=int, default=264)
    p.add_argument("--audit_name", default="")
    p.add_argument("--teacher_name", default="capacity_cap_v1")
    p.add_argument("--val_reference", default="capacity_selector_val_v1")
    args = p.parse_args()
    models, policies = [v.strip() for v in args.models.split(",")], [v.strip() for v in args.policies.split(",")]
    if not models or len(set(models)) != len(models) or any(v not in core.MODEL_DIRS for v in models):
        p.error("invalid models")
    if not policies or len(set(policies)) != len(policies) or any(v not in ("original", "capacity") for v in policies):
        p.error("invalid policies")
    if args.n_test < 1:
        p.error("n_test must be positive")
    audit_name = args.audit_name or ("capacity_selector_val_v1" if args.split == "val" else "capacity_selector_test_v1")
    for name in (audit_name, args.teacher_name, args.val_reference):
        if Path(name).name != name or name in (".", ".."):
            p.error("audit/reference names must be single folder names")
    root, started = Path(args.out_root), time.monotonic()
    frozen_val = None
    if args.split == "test":
        frozen_val = json.loads((root / args.val_reference / "run.json").read_text(encoding="utf-8"))
        if frozen_val["planner_sha256"] != core.sha(capacity.__file__) or frozen_val["eval_sha256"] != core.sha(__file__):
            raise ValueError("evaluation/planner source changed since validation")
        if not set(policies).issubset(v.strip() for v in frozen_val["args"]["policies"].split(",")):
            raise ValueError("requested policy was not evaluated on validation")
    output = root / audit_name
    output.mkdir(exist_ok=False)
    all_samples, all_steps, all_summary, comparison, metadata = [], [], [], [], {}
    shared_ids = None
    for name in models:
        protocol = json.loads((root / name / "protocol.json").read_text(encoding="utf-8"))
        if protocol["source_cap"] != 0:
            raise ValueError("this intervention is scoped to the cap-0-trained experiment")
        a = argparse.Namespace(**protocol)
        a.data_root, a.device, a.workers = args.data_root, args.device, 0
        checkpoint = Path(args.checkpoint_root) / core.MODEL_DIRS[name] / "checkpoint_max.pth"
        a.checkpoint = str(checkpoint)
        core.check_common_args(a)
        if core.protocol_for(a, checkpoint) != protocol:
            raise ValueError("training sources or victim checkpoint changed")
        student_path = root / name / "dagger" / "best.pt"
        student_sha = core.sha(student_path)
        split = json.loads((root / name / "split.json").read_text(encoding="utf-8"))
        if args.split == "val":
            ids = split["val_ids"]
            if not set(ids).isdisjoint(split["train_ids"]):
                raise ValueError("validation overlaps training")
        else:
            old = frozen_val["models"][name]
            if old["original_protocol"] != protocol or old["student_sha256"] != student_sha:
                raise ValueError("protocol or student changed since validation")
            ids = None
        ds = core.make_dataset(a, train=args.split == "val")
        if args.split == "val" and len(ds) != split["dataset_length"]:
            raise ValueError("validation dataset changed")
        if ids is None:
            ids = list(range(min(args.n_test, len(ds))))
        if shared_ids is None:
            shared_ids = ids
        elif ids != shared_ids:
            raise ValueError("models use different evaluation IDs")
        teacher = teacher_reference(root, args.teacher_name, name, protocol, ids) if args.split == "val" else {}
        torch.manual_seed(a.seed)
        victim = build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
        meter = WorkloadMeter(victim)
        student = core.load_student(student_path, a.device, protocol)
        model_rows = []
        for position, index in enumerate(ids):
            x, label = ds[index]
            x = x.unsqueeze(0).to(a.device).float()
            for rho in a.rho_values:
                for policy in policies:
                    row, trace = selector_sample(a, victim, meter, student, x, label, index, rho, policy)
                    if teacher:
                        old = teacher[(index, rho)]
                        if old["label"] != int(label):
                            raise ValueError("teacher reference label changed")
                        for metric in ("spikes_clean", "synops_clean"):
                            if not math.isclose(old[metric], row[metric], rel_tol=1e-6, abs_tol=1e-6):
                                raise ValueError("teacher reference clean workload changed")
                    model_rows.append({"model": name, "policy": policy, **row})
                    all_steps.extend({"model": name, **r} for r in trace)
            print(f"[selector capacity] {name}: {position + 1}/{len(ids)} images; elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        for policy in policies:
            group = [r for r in model_rows if r["policy"] == policy]
            summaries = [{"model": name, "policy": policy, "victim_backward": 0,
                          "selector_forwards": a.steps, **r} for r in core.summarize(group, a.rho_values)]
            all_summary.extend(summaries)
            comparison.extend({"model": name, "actor": "frozen_selector_" + policy,
                               "rho": r["rho"], "n": r["n"],
                               "mean_spike_ratio": r["mean_spike_ratio"], "mean_synops_ratio": r["mean_synops_ratio"],
                               "mean_rho_eff": r["mean_rho_eff"], "victim_backward": 0} for r in summaries)
        if teacher:
            for row in core.summarize(list(teacher.values()), a.rho_values):
                comparison.append({"model": name, "actor": "offline_teacher_capacity", "rho": row["rho"], "n": row["n"],
                                   "mean_spike_ratio": row["mean_spike_ratio"], "mean_synops_ratio": row["mean_synops_ratio"],
                                   "mean_rho_eff": row["mean_rho_eff"], "victim_backward": a.steps})
        all_samples.extend(model_rows)
        metadata[name] = {"original_protocol": protocol, "student_sha256": student_sha, "evaluation_ids": ids}
        core.write_csv(output / "summary.csv", all_summary)
        core.write_csv(output / "samples.csv", all_samples)
        core.write_csv(output / "steps.csv", all_steps)
        core.write_csv(output / "teacher_comparison.csv", comparison)
    core.atomic_json(output / "run.json", {
        "args": vars(args), "models": metadata, "parameter_training": False,
        "victim_backward": 0, "planner_sha256": core.sha(capacity.__file__), "eval_sha256": core.sha(__file__),
        "note": "Frozen cap-0-trained weights. Planner intervention only. Final metric measurement adds one victim forward. Teacher reference is cached offline BPTT, not part of selector execution.",
    })
    print("[selector capacity] Results: " + str(output / "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
