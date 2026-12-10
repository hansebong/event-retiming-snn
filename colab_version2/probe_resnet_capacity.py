"""Matched Gesture ResNet18 capacity-teacher probe, NOT a deployed attack.

Reuse the saved VGG capacity validation IDs/rhos/step rule. This diagnostic uses
one victim backward per step, trains no parameters, and never attacks test data.
Its results must not be reported as zero-backward selector results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

if __name__ == "__main__":
    print("[resnet teacher] Loading diagnostic libraries.", flush=True)

import torch
import check_capacity_cap as capacity

core = capacity.core
VERSION = "gesture-resnet-capacity-probe-v1"
TRAIN_URLS = (
    "https://zenodo.org/records/8060604/files/ibmGestureTrain.tar.gz?download=1",
    "https://ndownloader.figshare.com/files/38022171",
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_train_dataset(a):
    # URL repair is process-local; original data.py and its frozen hash are intact.
    import tonic
    original = tonic.datasets.DVSGesture.train_url
    last_error = None
    try:
        for url in TRAIN_URLS:
            tonic.datasets.DVSGesture.train_url = url
            try:
                return core.make_dataset(a, train=True)
            except (RuntimeError, OSError) as error:
                last_error = error
                print(f"[resnet teacher] Dataset preparation failed: {error}; trying next mirror.", flush=True)
    finally:
        tonic.datasets.DVSGesture.train_url = original
    raise RuntimeError("Gesture training data preparation failed on both mirrors") from last_error


def load_record(path, index, rhos, steps):
    record = read_json(path)
    if record["idx"] != index or [row["rho"] for row in record["rows"]] != rhos:
        raise ValueError("saved validation IDs/budgets differ: " + str(path))
    if any(row["idx"] != index or row["victim_backward"] != steps or row["selector_forwards"] != 0
           for row in record["rows"]):
        raise ValueError("saved teacher costs differ")
    expected = [(rho, step) for rho in rhos for step in range(1, steps + 1)]
    actual = [(row["rho"], row["step"]) for row in record["traces"]]
    if actual != expected or any(row["idx"] != index or row["requested"] != row["selected"]
                                 for row in record["traces"]):
        raise ValueError("saved teacher trace is incomplete")
    return record


def publish(out, records, rhos, steps):
    rows = [row for record in records for row in record["rows"]]
    traces = [trace for record in records for trace in record["traces"]]
    summary = []
    for row in core.summarize(rows, rhos):
        group = [trace for trace in traces if trace["rho"] == row["rho"]]
        summary.append({"model": "resnet", "mode": "teacher_synops", **row,
                        "mean_unspent_total": sum(r["unspent"] for r in group) / len(records),
                        "victim_backward": steps, "selector_forwards": 0,
                        "victim_forwards": steps + 2})
    core.write_csv(out / "samples.csv", rows)
    core.write_csv(out / "steps.csv", traces)
    core.write_csv(out / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference_root", "checkpoint", "clean_check", "out_dir", "data_root"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    reference = Path(args.reference_root)
    protocol = read_json(reference / "protocol.json")
    split = read_json(reference / "split.json")
    clean = read_json(args.clean_check)
    if protocol["dataset"] != "DVS128Gesture" or protocol["objective"] != "synops":
        raise ValueError("expected the saved Gesture/SynOps capacity pilot")
    if protocol.get("planner_policy") != "minimum_feasible_source_cap":
        raise ValueError("reference planner is not the capacity rule")
    for name, digest in protocol["source_sha256"].items():
        if core.sha(Path(core.__file__).with_name(name)) != digest:
            raise ValueError("reference feature/training source changed: " + name)
    if core.sha(capacity.__file__) != protocol["planner_sha256"]:
        raise ValueError("capacity planner changed")
    if Path(clean["checkpoint"]).resolve() != Path(args.checkpoint).resolve():
        raise ValueError("clean reproduction belongs to a different checkpoint path")
    if not math.isclose(clean["measured_clean_accuracy"], clean["checkpoint_recorded_accuracy"], abs_tol=1e-12):
        raise ValueError("clean reproduction does not match the recorded checkpoint accuracy")
    ids = split["val_ids"]
    if not ids or len(set(ids)) != len(ids) or not set(ids).isdisjoint(split["train_ids"]):
        raise ValueError("invalid held-out validation split")
    a = argparse.Namespace(**protocol)
    a.device, a.data_root, a.workers, a.checkpoint = args.device, args.data_root, 0, args.checkpoint
    core.check_common_args(a)
    if a.T != protocol["T"] or a.T != clean["T"]:
        raise ValueError("time length differs from reference/clean reproduction")
    for dim in ("height", "width"):
        value = getattr(a, "frame_hh" if dim == "height" else "frame_hw", 0)
        if value and value != clean[dim]:
            raise ValueError("resolution differs from clean reproduction")
    checkpoint_sha = core.sha(args.checkpoint)
    manifest = {"version": VERSION, "source_sha256": core.sha(__file__),
                "checkpoint": str(Path(args.checkpoint).absolute()), "checkpoint_sha256": checkpoint_sha,
                "reference_protocol": protocol, "split_sha256": core.sha(reference / "split.json"),
                "val_ids": ids, "clean_reproduction": clean, "alpha": 1.,
                "data_root": str(Path(args.data_root).absolute()), "device": args.device,
                "data_split": "train; held-out attack-selector validation IDs", "parameter_training": False,
                "deployed_attack": False, "victim_backward_per_image_rho": a.steps,
                "constraints": "native count frames; minimal feasible outgoing cap; current-time per-step max_dt; destination inflow unbounded"}
    out = Path(args.out_dir)
    path = out / "run.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError("probe settings changed; keep the existing output immutable")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("output is nonempty without a probe manifest")
        out.mkdir(parents=True, exist_ok=True)
        core.atomic_json(path, manifest)
    record_paths = [out / f"sample{index:05d}.json" for index in ids]
    if all(path.exists() for path in record_paths):
        records = [load_record(path, index, a.rho_values, a.steps) for index, path in zip(ids, record_paths)]
    else:
        print("[resnet teacher] Preparing Gesture TRAIN data; the test split is not used.", flush=True)
        dataset = make_train_dataset(a)
        if len(dataset) != split["dataset_length"] or any(index < 0 or index >= len(dataset) for index in ids):
            raise ValueError("reference training dataset changed")
        torch.manual_seed(a.seed)
        victim = capacity.build_victim(args.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
        if getattr(victim.net, "arch_name", None) != "resnet":
            raise ValueError("this probe requires a ResNet18 checkpoint")
        meter = capacity.WorkloadMeter(victim)
        records, started = [], time.monotonic()
        for position, (index, path) in enumerate(zip(ids, record_paths), 1):
            x, label = dataset[index]
            digest = hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
            if path.exists():
                record = load_record(path, index, a.rho_values, a.steps)
                if record["input_sha256"] != digest or record["label"] != int(label):
                    raise ValueError("cached validation input/label changed")
            else:
                x = x.unsqueeze(0).to(a.device).float()
                rows, traces = [], []
                for rho in a.rho_values:
                    _, row, trace = capacity.trajectory(a, victim, meter, x, index, label, rho, "capacity")
                    rows.append({**row, "victim_backward": a.steps, "selector_forwards": 0,
                                 "victim_forwards": a.steps + 2})
                    traces.extend(trace)
                    print(f"[resnet teacher] {position}/{len(ids)}, rho={rho} complete", flush=True)
                record = {"idx": index, "label": int(label), "input_sha256": digest,
                          "rows": rows, "traces": traces}
                core.atomic_json(path, record)
            records.append(record)
            publish(out, records, a.rho_values, a.steps)
            print(f"[resnet teacher] saved {position}/{len(ids)} images; elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
    if core.sha(args.checkpoint) != checkpoint_sha:
        raise ValueError("victim checkpoint changed during probe")
    publish(out, records, a.rho_values, a.steps)
    core.atomic_json(out / "done.json", {"manifest": manifest, "images": len(ids)})
    print("[resnet teacher] Complete: " + str(out / "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
