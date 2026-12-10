"""Read-only audit of learned decisions against saved aligned DAgger targets.

No victim model, raw dataset, teacher BPTT, or retraining is used. Linear utility
agreement is a proxy: it is not a measured spike or SynOps increase. Training
code/checkpoints/records remain unchanged; only a new audit directory is written.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

if __name__ == "__main__":
    print("[audit] File loaded; importing runtime libraries.", flush=True)

import torch

import run_aligned_dagger as core
from selector import masked_mse


def mean(values):
    values = [float(v) for v in values if math.isfinite(float(v))]
    return sum(values) / len(values) if values else math.nan


def summarize(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for group, records in sorted(groups.items()):
        result.append({
            **dict(zip(keys, group)), "records": len(records),
            "valid_utility_records": sum(r["teacher_utility"] > 0 for r in records),
            "mean_masked_mse": mean(r["masked_mse"] for r in records),
            "mean_linear_utility_ratio": mean(r["linear_utility_ratio"] for r in records),
            "mean_teacher_utility": mean(r["teacher_utility"] for r in records),
            "mean_student_utility": mean(r["student_utility"] for r in records),
            "negative_student_utility_fraction": mean(int(r["student_utility"] < 0) for r in records),
        })
    return result


@torch.no_grad()
def audit_model(root, model_name, device, sample_count):
    directory = root / model_name
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    for name, expected in protocol.get("source_sha256", {}).items():
        if core.sha(Path(core.__file__).with_name(name)) != expected:
            raise ValueError("training source changed: " + name)
    policies = {name: core.load_student(directory / name / "best.pt", device, protocol)
                for name in ("base", "dagger")}
    result = []
    for phase in ("oracle", "visited"):
        record_dir = directory / phase
        done = json.loads((record_dir / "done.json").read_text(encoding="utf-8"))
        if done["protocol"] != protocol:
            raise ValueError("record protocol differs from trained selector")
        paths = sorted(record_dir.glob("sample*_step*.pt"))
        if len(paths) != done["records"]:
            raise ValueError("record collection is incomplete")
        # Fixed random subset; the audit is descriptive, not checkpoint selection.
        order = torch.randperm(len(paths), generator=torch.Generator().manual_seed(protocol["seed"]))
        selected = [paths[i] for i in order[:min(sample_count, len(paths))].tolist()]
        print(f"[audit] {model_name}/{phase}: {len(selected)} saved states", flush=True)
        for position, path in enumerate(selected):
            record = torch.load(path, map_location="cpu", weights_only=False)
            if record["protocol"] != protocol:
                raise ValueError("record protocol mismatch: " + str(path))
            x, stem, glob, deep, target = [record[key].unsqueeze(0).to(device).float()
                                         for key in ("x", "stem", "glob", "deep", "target")]
            glob = core.conditioned_glob(glob, record["context"])
            k = int(record["k"])
            teacher_plan = core.rt.plan_greedy(x[0], target[0], k, protocol["source_cap"],
                                               max_dt=protocol["max_dt"])
            teacher_utility = core.rt.utility(target[0], teacher_plan)
            for policy_name, policy in policies.items():
                prediction = policy(x, stem, glob, deep)
                if not bool(torch.isfinite(prediction).all()):
                    raise ValueError("non-finite selector scores")
                plan = core.rt.plan_greedy(x[0], prediction[0], k, protocol["source_cap"],
                                          max_dt=protocol["max_dt"])
                utility = core.rt.utility(target[0], plan)
                result.append({
                    "model": model_name, "policy": policy_name, "phase": phase,
                    "idx": record["idx"], "rho": record["rho"], "step": record["step"],
                    "k": k, "masked_mse": float(masked_mse(prediction, target, x)),
                    "teacher_utility": teacher_utility, "student_utility": utility,
                    "linear_utility_ratio": utility / teacher_utility if teacher_utility > 0 else math.nan,
                })
            if (position + 1) % 16 == 0 or position + 1 == len(selected):
                print(f"[audit] {model_name}/{phase}: {position + 1}/{len(selected)}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_root", required=True, help="existing aligned training output")
    p.add_argument("--models", default="vgg,simple")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--samples", type=int, default=64, help="saved states per model per collection phase")
    p.add_argument("--audit_name", default="imitation_audit_v1")
    a = p.parse_args()
    models = [name.strip() for name in a.models.split(",")]
    if not models or len(set(models)) != len(models) or any(name not in core.MODEL_DIRS for name in models):
        p.error("models must be distinct values from vgg,simple")
    if a.samples < 1 or Path(a.audit_name).name != a.audit_name or a.audit_name in (".", ".."):
        p.error("samples must be positive and audit_name must be a single new folder name")
    root = Path(a.out_root)
    output = root / a.audit_name
    output.mkdir(exist_ok=False)
    rows = []
    for name in models:
        rows.extend(audit_model(root, name, a.device, a.samples))
    core.write_csv(output / "records.csv", rows)
    core.write_csv(output / "summary.csv", summarize(rows, ("model", "policy", "phase")))
    core.write_csv(output / "by_budget_step.csv", summarize(rows, ("model", "policy", "phase", "rho", "step")))
    core.atomic_json(output / "run.json", {
        "args": vars(a), "audit_source_sha256": core.sha(__file__),
        "victim_backward": 0, "parameter_training": False,
        "meaning": "agreement with stored first-order teacher utilities on sampled training/visited states; not actual attack gains",
    })
    print("[audit] Saved: " + str(output / "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
