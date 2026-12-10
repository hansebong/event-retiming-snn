"""Capacity-aligned DAgger, with optional verified warm start from prior weights.

Wraps the existing aligned runner without editing its source. All collection,
SPO+ plans, DAgger visits, validation and frozen evaluation use the SAME minimal
source-cap rule. A separate output/protocol is mandatory. No old target shards
are imported. This remains the native-count-frame experiment, not an original-
event destination-cap implementation.

Extra argument: --warm_start_root /path/to/prior/aligned/outputs
All other flags, including --stage fit/evaluate, are those of run_aligned_dagger.
"""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    print("[capacity DAgger] File loaded; importing runtime libraries.", flush=True)

import torch

import run_aligned_dagger as core
import check_capacity_cap as capacity

VERSION = "capacity-dagger-v1"


@contextmanager
def capacity_planning():
    """One planner implementation for every stage, including reflected SPO+ plans."""
    original = core.rt.plan_greedy

    def plan(x, score, k, max_per_voxel=0, dest_rank=0, max_dt=0):
        if int(max_per_voxel) != 0:
            raise ValueError("capacity driver requires source_cap=0 as its allowed outgoing space")
        cap = capacity.minimum_capacity_cap(x, k)
        return original(x, score, k, cap, dest_rank, max_dt)

    with patch.object(core.rt, "plan_greedy", plan):
        yield


def main():
    extra = argparse.ArgumentParser(add_help=False)
    extra.add_argument("--warm_start_root", default="")
    options, remaining = extra.parse_known_args()
    if "--help" in remaining or "-h" in remaining:
        print(__doc__, flush=True)
    warm_root = Path(options.warm_start_root) if options.warm_start_root else None
    original_protocol = core.protocol_for
    original_load = core.load_student
    original_train = core.train
    original_dataset = core.make_dataset
    warm_info = {}
    reverse_names = {folder: name for name, folder in core.MODEL_DIRS.items()}

    def model_name(checkpoint):
        return reverse_names[Path(checkpoint).parent.name]

    def augmented_protocol(a, checkpoint):
        if a.source_cap != 0:
            raise ValueError("pass --source_cap 0; per-plan capacity throttling is applied internally")
        result = original_protocol(a, checkpoint)
        name = model_name(checkpoint)
        result.update({
            "version": VERSION, "planner_policy": "minimum_feasible_source_cap",
            "planner_sha256": core.sha(capacity.__file__), "driver_sha256": core.sha(__file__),
            "constraints": "native resized counts; unbounded allowed outgoing space with minimal-capacity planning throttle; current-time per-step max_dt; destination inflow unbounded",
            "warm_start": None,
        })
        if warm_root is not None:
            path = warm_root / name / "dagger" / "best.pt"
            split_path = warm_root / name / "split.json"
            blob = torch.load(path, map_location="cpu", weights_only=False)
            old = blob.get("protocol", {})
            for key in ("dataset", "T", "seed", "rho_values", "steps", "max_dt", "objective", "n_val"):
                if old.get(key) != result[key]:
                    raise ValueError("warm-start semantic mismatch: " + key)
            if old.get("checkpoint_sha256") != result["checkpoint_sha256"]:
                raise ValueError("warm-start weights belong to a different victim")
            if old.get("source_sha256") != result["source_sha256"] or blob.get("context_channels") != list(core.CONTEXT):
                raise ValueError("warm-start feature/context code differs")
            old_split = json.loads(split_path.read_text(encoding="utf-8"))
            signature = {"path": str(path.absolute()), "sha256": core.sha(path),
                         "split_sha256": core.sha(split_path), "source_protocol_version": old.get("version")}
            result["warm_start"] = signature
            warm_info[name] = {"split": old_split, "signature": signature}
        return result

    def checked_dataset(a, train):
        dataset = original_dataset(a, train=train)
        if warm_root is not None and train:
            name = model_name(a.checkpoint)
            old_split = warm_info[name]["split"]
            if len(dataset) != old_split["dataset_length"]:
                raise ValueError("warm-start dataset length changed")
            ids = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(a.seed)).tolist()[:a.n_val]
            if ids != old_split["val_ids"] or not set(ids).isdisjoint(old_split["train_ids"]):
                raise ValueError("warm-start validation split is not held out")
        return dataset

    def load_with_warm_start(path, device, protocol):
        warm = protocol.get("warm_start")
        if warm and Path(path).absolute() == Path(warm["path"]):
            if core.sha(path) != warm["sha256"]:
                raise ValueError("warm-start weights changed after protocol capture")
            return core.load_selector(str(path), device)
        return original_load(path, device, protocol)

    def train_with_warm_start(a, victim, meter, ds, val_ids, directories, output, protocol, initialize=None):
        if initialize is None and Path(output).name == "base" and protocol.get("warm_start"):
            initialize = Path(protocol["warm_start"]["path"])
            print("[capacity DAgger] Warm start: " + str(initialize), flush=True)
            print("[capacity DAgger] Keeping the initial capacity-policy validation as epoch 0 candidate.", flush=True)
        return original_train(a, victim, meter, ds, val_ids, directories, output, protocol, initialize)

    saved_argv = sys.argv
    try:
        sys.argv = [saved_argv[0], *remaining]
        print("[capacity DAgger] Every planner uses the minimum feasible source cap. No model-ID cap choices.", flush=True)
        with capacity_planning(), patch.object(core, "protocol_for", augmented_protocol), \
                patch.object(core, "make_dataset", checked_dataset), \
                patch.object(core, "load_student", load_with_warm_start), \
                patch.object(core, "train", train_with_warm_start):
            core.main()
    finally:
        sys.argv = saved_argv


if __name__ == "__main__":
    main()
