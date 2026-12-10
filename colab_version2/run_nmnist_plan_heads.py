"""N-MNIST clean -> teacher probe -> matched selector fit -> frozen test.

Original Gesture modules and outputs are unchanged. Reuse their recipe settings,
not their weights or records. Native N-MNIST integer-count frames are used, with
the checkpoint's T (10 in the supplied files). Legacy width/normalization defaults
must pass the full clean-reproduction gate before probe or fitting is allowed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if __name__ == "__main__":
    print("[NMNIST] Loading libraries.", flush=True)

import torch
from torch.utils.data import DataLoader, Subset
import run_resnet_plan_heads as shared
from data import checkpoint_spec

core, heads, frozen = shared.core, shared.heads, shared.frozen
capacity = shared.capacity_driver.capacity
VERSION = "native-nmnist-matched-plan-heads-v1"
FOLDERS = {"resnet": "spiking_resnet18", "vgg": "spiking_vggsnn", "simple": "simplenet"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def read_profile(checkpoint, model):
    spec = checkpoint_spec(str(checkpoint))
    if not spec.get("T") or spec.get("acc") is None:
        raise ValueError("checkpoint must record T and clean accuracy: " + str(checkpoint))
    height, width = spec.get("height") or 34, spec.get("width") or 34
    if (height, width) != (34, 34) or spec.get("norm") is not None:
        raise ValueError("this adapter supports native 34x34 unnormalized N-MNIST only")
    return {"model": model, "checkpoint": str(checkpoint.absolute()), "checkpoint_sha256": core.sha(checkpoint),
            "T": spec["T"], "height": height, "width": width,
            "split": spec["split"], "recorded_accuracy": spec["acc"],
            "metadata_defaults": "native sensor resolution/number frames/no normalization where legacy metadata is absent",
            "checkpoint_spec": spec}


def prepare(args):
    cp = read_json(Path(args.reference_capacity) / "protocol.json")
    hp = read_json(Path(args.reference_heads) / "identity.json")
    warm = cp["warm_start"]
    wp = read_json(Path(warm["path"]).parents[1] / "protocol.json")
    if hp["input_protocol"] != cp or cp.get("planner_policy") != "minimum_feasible_source_cap":
        raise ValueError("reference head/capacity recipe mismatch")
    for protocol in (wp, cp):
        shared.check_sources(protocol)
        if protocol["objective"] != "synops" or protocol["source_cap"] != 0:
            raise ValueError("expected the existing SynOps/cap0-reference recipe")
    for path, digest in ((warm["path"], warm["sha256"]), (heads.__file__, hp["source_sha256"]),
                         (capacity.__file__, cp["planner_sha256"]),
                         (shared.capacity_driver.__file__, cp["driver_sha256"]),
                         (Path(args.reference_capacity) / "dagger/best.pt", hp["parent_sha256"]),
                         (Path(args.reference_capacity) / "split.json", hp["split_sha256"])):
        if core.sha(path) != digest:
            raise ValueError("reference changed: " + str(path))
    profiles = [read_profile(Path(args.checkpoint_root) / FOLDERS[name] / "checkpoint_max.pth", name)
                for name in args.model_names]
    if len({p["T"] for p in profiles}) != 1:
        raise ValueError("model checkpoints have different T; specify separate protocols")
    signature = {"format": VERSION, "adapter_sha256": core.sha(__file__),
                 "shared_helpers_sha256": core.sha(shared.__file__), "frozen_evaluator_sha256": core.sha(frozen.__file__),
                 "profiles": profiles, "warm_reference": wp, "capacity_reference": cp, "heads_reference": hp,
                 "dataset": "NMNIST", "data_root": str(Path(args.data_root).absolute()),
                 "device": args.device, "torch_version": str(torch.__version__), "tonic_version": package_version("tonic"),
                 "clean_batch_size": args.clean_batch_size, "numeric_mode": "strict_fp32",
                 "victim_parameter_training": False, "reference_weight_transfer": False,
                 "preprocessing": "native sensor integer counts; checkpoint T/split; no spatial resizing"}
    return wp, cp, hp, profiles, signature


def config(args, reference, profile, out=None):
    a = argparse.Namespace(**reference)
    a.dataset, a.T = "NMNIST", profile["T"]
    a.checkpoint, a.checkpoint_root = profile["checkpoint"], args.checkpoint_root
    a.data_root, a.device, a.workers, a.stage = args.data_root, args.device, 0, "fit"
    if out is not None:
        a.out_root = str(out)
    core.check_common_args(a)
    if a.T != profile["T"] or a.frame_hw not in (0, profile["width"]) or a.frame_hh not in (0, profile["height"]):
        raise ValueError("checkpoint preprocessing changed")
    return a


def check_victim(profile):
    if core.sha(profile["checkpoint"]) != profile["checkpoint_sha256"]:
        raise ValueError("victim checkpoint changed")


@torch.no_grad()
def clean_model(args, a, profile):
    out = Path(args.out_root) / "clean" / profile["model"]
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        return read_json(out / "result.json")
    dataset = core.make_dataset(a, train=False)
    if len(dataset) < 1:
        raise ValueError("empty official test split")
    path = out / "samples.csv"
    rows = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    if any(row["idx"] != i for i, row in enumerate(rows)) or len(rows) > len(dataset):
        raise ValueError("invalid clean result prefix")
    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    if getattr(victim.net, "arch_name", None) != profile["model"]:
        raise ValueError("loaded victim architecture differs from model folder")
    start, started = len(rows), time.monotonic()
    loader = DataLoader(Subset(dataset, range(start, len(dataset))), batch_size=args.clean_batch_size, shuffle=False, num_workers=0)
    for x, labels in loader:
        if tuple(x.shape[1:2] + x.shape[-2:]) != (profile["T"], profile["height"], profile["width"]):
            raise ValueError("cached frame shape differs from the declared preprocessing")
        core.rt.check_retiming(x, x)
        pred = victim(x.to(a.device).float()).argmax(1).cpu().tolist()
        for label, p in zip(labels.tolist(), pred):
            rows.append({"idx": len(rows), "label": int(label), "pred": int(p)})
        if len(rows) // args.log_every != (len(rows) - len(pred)) // args.log_every or len(rows) == len(dataset):
            core.write_csv(path, rows)
            print(f"[NMNIST clean] {profile['model']}: {len(rows)}/{len(dataset)}, elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
    check_victim(profile)
    correct = sum(row["label"] == row["pred"] for row in rows)
    expected = int(round(profile["recorded_accuracy"] * len(rows)))
    result = {"model": profile["model"], "n": len(rows), "correct": correct,
              "measured_clean_accuracy": correct / len(rows), "recorded_accuracy": profile["recorded_accuracy"],
              "recorded_expected_correct": expected, "reproduced": correct == expected,
              "checkpoint_sha256": profile["checkpoint_sha256"], "T": profile["T"],
              "height": profile["height"], "width": profile["width"], "victim_backward": 0}
    core.atomic_json(out / "result.json", result)
    print("[NMNIST clean] " + json.dumps(result), flush=True)
    return result


def require_clean(args, profile):
    result = read_json(Path(args.out_root) / "clean" / profile["model"] / "result.json")
    if not result["reproduced"] or result["checkpoint_sha256"] != profile["checkpoint_sha256"]:
        raise ValueError("full clean reproduction must pass before probe/fit: " + profile["model"])
    return result


def split_for(a, dataset):
    if a.n_collect + a.n_val > len(dataset):
        raise ValueError("not enough training images")
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(a.seed)).tolist()
    train = order[a.n_val:a.n_val + a.n_collect]
    return {"dataset_length": len(dataset), "val_ids": order[:a.n_val], "train_ids": train,
            "dagger_ids": train[:a.n_dagger]}


@torch.no_grad()
def probe_model(args, a, profile):
    directory = Path(args.out_root) / "probe" / profile["model"]
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "done.json").exists():
        return
    dataset = core.make_dataset(a, train=True)
    split = split_for(a, dataset)
    core.atomic_json(directory / "split.json", split)
    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = heads.WorkloadMeter(victim)
    rows, traces = [], []
    for position, index in enumerate(split["val_ids"], 1):
        path = directory / f"sample{index:05d}.json"
        x, label = dataset[index]
        if (x.shape[0], *x.shape[-2:]) != (profile["T"], profile["height"], profile["width"]):
            raise ValueError("training frame shape differs from the declared preprocessing")
        digest = hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
        if path.exists():
            record = read_json(path)
            if record["input_sha256"] != digest or record["label"] != int(label):
                raise ValueError("saved probe input changed")
        else:
            x = x.unsqueeze(0).to(a.device).float()
            sample_rows, sample_traces = [], []
            for rho in a.rho_values:
                _, row, trace = capacity.trajectory(a, victim, meter, x, index, label, rho, "capacity")
                sample_rows.append({**row, "victim_backward": a.steps, "selector_forwards": 0})
                sample_traces.extend(trace)
            record = {"input_sha256": digest, "label": int(label), "rows": sample_rows, "traces": sample_traces}
            core.atomic_json(path, record)
        rows.extend(record["rows"])
        traces.extend(record["traces"])
        summary = [{"model": profile["model"], "mode": "teacher_synops", **r,
                    "victim_backward": a.steps, "selector_forwards": 0} for r in core.summarize(rows, a.rho_values)]
        core.write_csv(directory / "summary.csv", summary)
        core.write_csv(directory / "samples.csv", rows)
        core.write_csv(directory / "steps.csv", traces)
        print(f"[NMNIST probe] {profile['model']}: {position}/{len(split['val_ids'])}", flush=True)
    check_victim(profile)
    core.atomic_json(directory / "done.json", {"val_ids": split["val_ids"], "checkpoint_sha256": profile["checkpoint_sha256"]})


@contextmanager
def registered(signature, profile, expected_split, warm_path=None, capacity_phase=False):
    original_protocol, original_dataset = core.protocol_for, core.make_dataset
    original_load, original_train, original_loader = core.load_student, core.train, core.DataLoader
    original_argument = argparse.ArgumentParser.add_argument

    def protocol_for(a, checkpoint):
        p = original_protocol(a, checkpoint)
        p.update(nmnist_adapter_sha256=signature["adapter_sha256"], shared_helpers_sha256=signature["shared_helpers_sha256"])
        if capacity_phase:
            blob = torch.load(warm_path, map_location="cpu", weights_only=False)
            old = blob["protocol"]
            for key in ("dataset", "T", "seed", "rho_values", "steps", "max_dt", "n_val", "checkpoint_sha256", "source_sha256", "nmnist_adapter_sha256"):
                if old[key] != p[key]:
                    raise ValueError("warm-start semantic mismatch: " + key)
            p.update(version=shared.capacity_driver.VERSION, planner_policy="minimum_feasible_source_cap",
                     planner_sha256=core.sha(capacity.__file__), driver_sha256=core.sha(shared.capacity_driver.__file__),
                     constraints="native NMNIST integer counts; minimum feasible outgoing cap; current-time per-step max_dt; destination inflow unbounded",
                     warm_start={"path": str(warm_path.absolute()), "sha256": core.sha(warm_path),
                                 "split_sha256": core.sha(warm_path.parents[1] / "split.json"),
                                 "source_protocol_version": old["version"]})
        return p

    def dataset(a, train):
        ds = original_dataset(a, train=train)
        if train and split_for(a, ds) != expected_split:
            raise ValueError("NMNIST split changed")
        return ds

    def load(path, device, p):
        warm = p.get("warm_start")
        if warm and Path(path).absolute() == Path(warm["path"]):
            if core.sha(path) != warm["sha256"]:
                raise ValueError("warm-start weights changed")
            return core.load_selector(str(path), device)
        return original_load(path, device, p)

    def train(a, victim, meter, ds, val_ids, directories, output, p, initialize=None):
        if capacity_phase and initialize is None and Path(output).name == "base":
            initialize = warm_path
        return original_train(a, victim, meter, ds, val_ids, directories, output, p, initialize)

    def add_argument(parser, *names, **kwargs):
        if names == ("--model",) and kwargs.get("choices") == ("vgg", "simple"):
            kwargs["choices"] = ("vgg", "simple", "resnet")
        return original_argument(parser, *names, **kwargs)

    with patch.dict(core.MODEL_DIRS, FOLDERS), patch.object(core, "protocol_for", protocol_for), \
            patch.object(core, "make_dataset", dataset), patch.object(core, "load_student", load), \
            patch.object(core, "train", train), \
            patch.object(core, "DataLoader", lambda *a, **kw: shared.ProgressLoader(original_loader(*a, **kw))), \
            patch.object(argparse.ArgumentParser, "add_argument", add_argument), \
            (shared.capacity_driver.capacity_planning() if capacity_phase else nullcontext()):
        yield


def fit_model(args, wp, cp, hp, profile, signature):
    model, out = profile["model"], Path(args.out_root)
    probe = read_json(out / "probe" / model / "done.json")
    if probe["checkpoint_sha256"] != profile["checkpoint_sha256"]:
        raise ValueError("teacher probe belongs to a different checkpoint")
    for reference, phase in ((wp, "warm"), (cp, "capacity")):
        a = config(args, reference, profile, out / phase)
        dataset = core.make_dataset(a, train=True)
        split = split_for(a, dataset)
        if split["val_ids"] != probe["val_ids"]:
            raise ValueError("training validation differs from probe")
        warm = out / "warm" / model / "dagger/best.pt"
        print(f"[NMNIST fit] {model} {phase}: collect={a.n_collect}, visits={a.n_dagger}, base+DAgger={a.epochs} epochs EACH", flush=True)
        with registered(signature, profile, split, warm, phase == "capacity"):
            core.run_model(a, model)
        shared.gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    parent = out / "capacity" / model
    p = read_json(parent / "protocol.json")
    if p["nmnist_adapter_sha256"] != signature["adapter_sha256"]:
        raise ValueError("capacity parent adapter changed")
    argv = ["--parent_root", str(out / "capacity"), "--out_root", str(out / "heads"),
            "--checkpoint_root", args.checkpoint_root, "--data_root", args.data_root,
            "--device", args.device, "--model", model, "--stage", "fit"]
    for key in ("epochs", "lr", "mse_weight"):
        argv.extend(("--" + key, str(hp[key])))
    with registered(signature, profile, split):
        shared.invoke(heads.main, argv)
    check_victim(profile)
    core.atomic_json(out / "heads" / model / "fit_done.json", {"checkpoint_sha256": profile["checkpoint_sha256"]})


def evaluate_all(args, profiles, signature):
    out = Path(args.out_root)
    jobs, selected = [], []
    for profile in profiles:
        model = profile["model"]
        parent, folder = out / "capacity" / model, out / "heads" / model
        read_json(folder / "fit_done.json")
        p, identity = read_json(parent / "protocol.json"), read_json(folder / "identity.json")
        if p["nmnist_adapter_sha256"] != signature["adapter_sha256"] or identity["input_protocol"] != p:
            raise ValueError("selected actor identity changed")
        for path, digest in ((heads.__file__, identity["source_sha256"]),
                             (parent / "dagger/best.pt", identity["parent_sha256"]),
                             (parent / "split.json", identity["split_sha256"])):
            if core.sha(path) != digest:
                raise ValueError("selected actor input changed")
        blob = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
        if blob["identity"] != identity:
            raise ValueError("selected actor metadata mismatch")
        sel = {"epoch": blob["epoch"], "best_sha256": core.sha(folder / "best.pt"),
               "victim_path": profile["checkpoint"], "victim_sha256": profile["checkpoint_sha256"]}
        a = config(args, p, profile)
        jobs.append({"model": model, "a": a, "identity": identity, "best": folder / "best.pt", "signature": sel})
        selected.append({"model": model, **sel})
    counts = {require_clean(args, p)["n"] for p in profiles}
    if len(counts) != 1:
        raise ValueError("clean/test image counts differ across models")
    n_test = counts.pop()
    directory = out / "test"
    directory.mkdir(exist_ok=True)
    manifest = {"signature": signature, "selected": selected, "n_test": n_test, "split": "official_test"}
    path = directory / "frozen.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("frozen test inputs changed")
    if not path.exists() and any(directory.iterdir()):
        raise ValueError("test output exists without its frozen manifest")
    core.atomic_json(path, manifest)
    rows = []
    for job in jobs:
        rows.extend(frozen.run_job(argparse.Namespace(out_root=str(directory), n_test=n_test, log_every=args.log_every), job))
    core.write_csv(directory / "summary.csv", rows)
    core.atomic_json(directory / "done.json", {"manifest": manifest})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint_root", "reference_capacity", "reference_heads", "out_root", "data_root"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--models", default="resnet,vgg,simple")
    parser.add_argument("--stage", choices=("clean", "probe", "fit", "evaluate"), default="clean")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--clean_batch_size", type=int, default=1)
    parser.add_argument("--log_every", type=int, default=128)
    args = parser.parse_args()
    args.model_names = args.models.split(",")
    if (not args.model_names or len(set(args.model_names)) != len(args.model_names) or
            any(name not in FOLDERS for name in args.model_names) or min(args.clean_batch_size, args.log_every) < 1):
        parser.error("invalid models, batch size or logging interval")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    wp, cp, hp, profiles, signature = prepare(args)
    out = Path(args.out_root)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "experiment.json"
    if manifest.exists():
        if read_json(manifest) != signature:
            raise ValueError("experiment settings changed; preserve this output and choose a new root")
    elif any(out.iterdir()):
        raise ValueError("output exists without experiment metadata")
    else:
        core.atomic_json(manifest, signature)
    if args.stage != "clean":
        for profile in profiles:
            require_clean(args, profile)
    if args.stage == "fit":
        for profile in profiles:
            done = read_json(out / "probe" / profile["model"] / "done.json")
            if done["checkpoint_sha256"] != profile["checkpoint_sha256"]:
                raise ValueError("teacher probe belongs to a different checkpoint")
    if args.stage == "evaluate":
        evaluate_all(args, profiles, signature)
    else:
        clean_rows = []
        for profile in profiles:
            torch.manual_seed(cp["seed"])
            a = config(args, cp, profile)
            if args.stage == "clean":
                clean_rows.append(clean_model(args, a, profile))
                core.write_csv(out / "clean_summary.csv", clean_rows)
            else:
                if args.stage == "probe":
                    probe_model(args, a, profile)
                else:
                    fit_model(args, wp, cp, hp, profile, signature)
            check_victim(profile)
        if args.stage == "fit":
            core.atomic_json(out / "fit_done.json", {"signature": signature, "models": args.model_names})
    print(f"[NMNIST] {args.stage} complete: {out}", flush=True)


if __name__ == "__main__":
    main()
