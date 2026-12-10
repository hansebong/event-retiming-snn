"""Replay the saved Gesture selector-training recipe for a frozen ResNet18.

No edits to frozen VGG/SimpleNet modules. Settings are read from their saved
warm/capacity/head metadata. The validation-only teacher probe is never imported
as training data. --stage fit never uses the test split. Victim weights remain
frozen; only the attack selector is trained. Evaluation is a separate stage.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    print("[resnet recipe] Loading runtime libraries.", flush=True)

import torch
import run_aligned_dagger as core
import run_capacity_dagger as capacity_driver
import finetune_plan_heads as heads
import eval_frozen_plan_heads as frozen

VERSION = "matched-gesture-resnet-plan-heads-v1"
FIELDS = ("dataset", "T", "seed", "steps", "max_dt", "source_cap", "objective",
          "n_collect", "n_dagger", "n_val", "epochs", "val_every", "batch_size",
          "hidden", "lr", "mse_weight")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_sources(protocol):
    for name, digest in protocol["source_sha256"].items():
        if core.sha(Path(core.__file__).with_name(name)) != digest:
            raise ValueError("reference source changed: " + name)


def prepare(args):
    capacity_ref = Path(args.reference_capacity)
    head_ref = Path(args.reference_heads)
    cp = read_json(capacity_ref / "protocol.json")
    hp = read_json(head_ref / "identity.json")
    cap_split = read_json(capacity_ref / "split.json")
    warm = cp.get("warm_start")
    if not warm:
        raise ValueError("capacity reference has no recorded warm-start history")
    warm_best = Path(warm["path"])
    warm_ref = warm_best.parents[1]
    wp = read_json(warm_ref / "protocol.json")
    warm_split = read_json(warm_ref / "split.json")
    if cp.get("planner_policy") != "minimum_feasible_source_cap":
        raise ValueError("reference must be the capacity-aligned pilot")
    if hp["input_protocol"] != cp or hp["format"] != heads.VERSION:
        raise ValueError("head reference does not belong to the capacity reference")
    for protocol in (wp, cp):
        check_sources(protocol)
        if protocol["dataset"] != "DVS128Gesture" or protocol["objective"] != "synops" or protocol["source_cap"] != 0:
            raise ValueError("expected the saved Gesture/SynOps/cap0-reference recipe")
    for key in ("dataset", "T", "seed", "rho_values", "steps", "max_dt", "n_val", "hidden"):
        if wp[key] != cp[key]:
            raise ValueError("reference stages differ in shared semantics: " + key)
    if wp["checkpoint_sha256"] != cp["checkpoint_sha256"]:
        raise ValueError("reference VGG victim changed between warm and capacity training")
    checks = ((warm_best, warm["sha256"]),
              (warm_ref / "split.json", warm["split_sha256"]),
              (capacity_driver.capacity.__file__, cp["planner_sha256"]),
              (capacity_driver.__file__, cp["driver_sha256"]),
              (heads.__file__, hp["source_sha256"]),
              (capacity_ref / "dagger" / "best.pt", hp["parent_sha256"]),
              (capacity_ref / "split.json", hp["split_sha256"]))
    for path, digest in checks:
        if core.sha(path) != digest:
            raise ValueError("saved reference input changed: " + str(path))
    for split in (warm_split, cap_split):
        if not set(split["val_ids"]).isdisjoint(split["train_ids"]):
            raise ValueError("reference training/validation overlap")
    if warm_split["val_ids"] != cap_split["val_ids"]:
        raise ValueError("reference validation IDs differ across stages")
    checkpoint = Path(args.checkpoint)
    if checkpoint.parent.name != "spiking_resnet18" or checkpoint.name != "checkpoint_max.pth":
        raise ValueError("checkpoint must be spiking_resnet18/checkpoint_max.pth")
    clean = read_json(args.clean_check)
    if Path(clean["checkpoint"]).resolve() != checkpoint.resolve() or clean["T"] != cp["T"]:
        raise ValueError("clean reproduction belongs to a different checkpoint/time length")
    if not math.isclose(clean["measured_clean_accuracy"], clean["checkpoint_recorded_accuracy"], abs_tol=1e-12):
        raise ValueError("clean accuracy reproduction has not matched")
    checked = argparse.Namespace(**cp)
    checked.checkpoint = str(checkpoint)
    core.check_common_args(checked)
    if (checked.T != clean["T"] or checked.frame_hh != clean["height"] or checked.frame_hw != clean["width"]):
        raise ValueError("current checkpoint preprocessing differs from clean reproduction")
    probe = read_json(Path(args.probe_dir) / "run.json")
    done = read_json(Path(args.probe_dir) / "done.json")
    checkpoint_sha = core.sha(checkpoint)
    if (probe["checkpoint_sha256"] != checkpoint_sha or probe["reference_protocol"] != cp or
            probe["val_ids"] != cap_split["val_ids"] or probe["alpha"] != 1. or
            done["images"] != len(cap_split["val_ids"]) or done["manifest"] != probe or
            probe["clean_reproduction"] != clean):
        raise ValueError("completed teacher probe does not match this model/reference")
    signature = {"format": VERSION, "adapter_sha256": core.sha(__file__),
                 "capacity_driver_sha256": core.sha(capacity_driver.__file__),
                 "heads_driver_sha256": core.sha(heads.__file__),
                 "frozen_evaluator_sha256": core.sha(frozen.__file__),
                 "checkpoint": str(checkpoint.absolute()), "checkpoint_sha256": checkpoint_sha,
                 "reference_capacity": str(capacity_ref.absolute()), "reference_heads": str(head_ref.absolute()),
                 "warm_protocol": wp, "capacity_protocol": cp, "head_identity": hp,
                 "warm_split": warm_split, "capacity_split": cap_split,
                 "clean_reproduction": clean, "data_root": str(Path(args.data_root).absolute()),
                 "device": args.device, "torch_version": str(torch.__version__), "cuda_version": str(torch.version.cuda),
                 "initial_selector": "new random ResNet-specific selector; no VGG weight transfer",
                 "probe_used_for_training": False, "victim_parameter_training": False}
    return {"warm_protocol": wp, "capacity_protocol": cp, "head_identity": hp,
            "warm_ref": warm_ref, "warm_split": warm_split, "capacity_split": cap_split,
            "val_ids": cap_split["val_ids"], "signature": signature}


class ProgressLoader:
    def __init__(self, loader):
        self.loader = loader

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        started = time.monotonic()
        for number, batch in enumerate(self.loader, 1):
            yield batch
            if number % 64 == 0 or number == len(self.loader):
                print(f"[resnet training] batches {number}/{len(self.loader)}, elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)


@contextmanager
def registration(signature, expected_split):
    """Restore every adapter patch after each phase, including on interruption."""
    original_protocol = core.protocol_for
    original_dataset = core.make_dataset
    original_loader = core.DataLoader
    original_argument = argparse.ArgumentParser.add_argument

    def protocol_for(a, checkpoint):
        result = original_protocol(a, checkpoint)
        result["resnet_adapter_sha256"] = signature["adapter_sha256"]
        return result

    def make_dataset(a, train):
        try:
            dataset = original_dataset(a, train=train)
        except (RuntimeError, OSError):
            import tonic
            attr = "train_url" if train else "test_url"
            filename = "ibmGestureTrain.tar.gz" if train else "ibmGestureTest.tar.gz"
            url = "https://zenodo.org/records/8060604/files/" + filename + "?download=1"
            print("[resnet recipe] Retrying dataset preparation using the matching Zenodo archive.", flush=True)
            with patch.object(tonic.datasets.DVSGesture, attr, url):
                dataset = original_dataset(a, train=train)
        if train:
            order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(a.seed)).tolist()
            if (len(dataset) != expected_split["dataset_length"] or
                    order[:a.n_val] != expected_split["val_ids"] or
                    order[a.n_val:a.n_val + a.n_collect] != expected_split["train_ids"]):
                raise ValueError("ResNet training/validation IDs differ from the saved reference")
        return dataset

    def add_argument(parser, *names, **kwargs):
        if names == ("--model",) and kwargs.get("choices") == ("vgg", "simple"):
            kwargs["choices"] = ("vgg", "simple", "resnet")
        return original_argument(parser, *names, **kwargs)

    with patch.dict(core.MODEL_DIRS, {"resnet": "spiking_resnet18"}), \
            patch.object(core, "protocol_for", protocol_for), \
            patch.object(core, "make_dataset", make_dataset), \
            patch.object(core, "DataLoader", lambda *a, **kw: ProgressLoader(original_loader(*a, **kw))), \
            patch.object(argparse.ArgumentParser, "add_argument", add_argument):
        yield


def invoke(function, argv):
    with patch.object(sys, "argv", ["run_resnet_plan_heads.py", *argv]):
        function()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def phase_args(args, protocol, out):
    result = ["--checkpoint_root", str(Path(args.checkpoint).parent.parent),
              "--out_root", str(out), "--data_root", args.data_root,
              "--models", "resnet", "--device", args.device, "--workers", "0",
              "--stage", "fit", "--rhos", ",".join(map(str, protocol["rho_values"]))]
    for key in FIELDS:
        result.extend(("--" + key, str(protocol[key])))
    return result


def check_capacity_adapter(out, signature):
    protocol = read_json(out / "capacity" / "resnet" / "protocol.json")
    if protocol.get("resnet_adapter_sha256") != signature["adapter_sha256"]:
        raise ValueError("ResNet capacity parent was made by a different adapter")
    if protocol["checkpoint_sha256"] != signature["checkpoint_sha256"]:
        raise ValueError("ResNet capacity parent belongs to a different victim")
    return protocol


def evaluate(args, prepared, out):
    signature = prepared["signature"]
    protocol = check_capacity_adapter(out, signature)
    parent = out / "capacity" / "resnet"
    folder = out / "heads" / "resnet"
    identity = read_json(folder / "identity.json")
    if (identity["input_protocol"] != protocol or identity["source_sha256"] != core.sha(heads.__file__) or
            identity["parent_sha256"] != core.sha(parent / "dagger" / "best.pt") or
            identity["split_sha256"] != core.sha(parent / "split.json")):
        raise ValueError("ResNet head identity changed")
    best = folder / "best.pt"
    blob = torch.load(best, map_location="cpu", weights_only=False)
    if blob["identity"] != identity:
        raise ValueError("selected ResNet actor does not match its identity")
    config = argparse.Namespace(**protocol)
    config.device, config.data_root, config.workers, config.checkpoint = args.device, args.data_root, 0, args.checkpoint
    selected = {"epoch": blob["epoch"], "best_sha256": core.sha(best),
                "victim_path": str(Path(args.checkpoint).absolute()),
                "victim_sha256": signature["checkpoint_sha256"]}
    job = {"model": "resnet", "a": config, "best": best, "identity": identity, "signature": selected}
    manifest = {"format": VERSION + "-test", "recipe": signature, "selected": selected,
                "n_test": args.n_test, "torch_version": str(torch.__version__),
                "victim_backward": 0, "selector_forwards": config.steps}
    directory = out / "test"
    path = directory / "frozen.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError("selected ResNet test inputs changed")
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("test output exists without a frozen manifest")
        directory.mkdir(parents=True, exist_ok=True)
        core.atomic_json(path, manifest)
    config_args = argparse.Namespace(out_root=str(directory), n_test=args.n_test, log_every=args.log_every)
    summary = frozen.run_job(config_args, job)
    frozen.verify_signature(job)
    core.write_csv(directory / "summary.csv", summary)
    core.atomic_json(directory / "done.json", {"manifest": manifest, "images": args.n_test})
    print("[resnet recipe] Frozen test complete: " + str(directory / "summary.csv"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference_capacity", "reference_heads", "checkpoint", "clean_check", "probe_dir", "out_root", "data_root"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage", choices=("fit", "evaluate"), default="fit")
    parser.add_argument("--n_test", type=int, default=264)
    parser.add_argument("--log_every", type=int, default=16)
    args = parser.parse_args()
    if args.n_test < 1 or args.log_every < 1:
        parser.error("test count/progress interval must be positive")
    prepared = prepare(args)
    signature = prepared["signature"]
    out = Path(args.out_root)
    path = out / "recipe.json"
    if path.exists():
        if read_json(path) != signature:
            raise ValueError("recipe/source/checkpoint changed; preserve the existing run")
    else:
        if args.stage == "evaluate":
            raise ValueError("no fitted ResNet recipe")
        if out.exists() and any(out.iterdir()):
            raise ValueError("output must be empty for a new recipe")
        out.mkdir(parents=True, exist_ok=True)
        core.atomic_json(path, signature)
    if args.stage == "evaluate":
        with registration(signature, prepared["capacity_split"]):
            evaluate(args, prepared, out)
        return
    wp, cp, hp = prepared["warm_protocol"], prepared["capacity_protocol"], prepared["head_identity"]
    print(f"[resnet recipe] Warm: collect {wp['n_collect']}, visits {wp['n_dagger']}, base+DAgger {wp['epochs']} epochs EACH.", flush=True)
    print(f"[resnet recipe] Capacity: collect {cp['n_collect']}, visits {cp['n_dagger']}, base+DAgger {cp['epochs']} epochs EACH.", flush=True)
    print(f"[resnet recipe] Direct heads: {hp['epochs']} epochs. Victim classifier parameters are frozen.", flush=True)
    with registration(signature, prepared["warm_split"]):
        print("[resnet recipe] PHASE 1/3: matched warm history", flush=True)
        invoke(core.main, phase_args(args, wp, out / "warm"))
    if core.sha(args.checkpoint) != signature["checkpoint_sha256"]:
        raise ValueError("victim checkpoint changed")
    with registration(signature, prepared["capacity_split"]):
        print("[resnet recipe] PHASE 2/3: matched capacity DAgger", flush=True)
        invoke(capacity_driver.main, phase_args(args, cp, out / "capacity") + ["--warm_start_root", str(out / "warm")])
        check_capacity_adapter(out, signature)
        print("[resnet recipe] PHASE 3/3: matched direct head refinement", flush=True)
        head_args = ["--parent_root", str(out / "capacity"), "--out_root", str(out / "heads"),
                     "--checkpoint_root", str(Path(args.checkpoint).parent.parent),
                     "--data_root", args.data_root, "--model", "resnet", "--device", args.device, "--stage", "fit"]
        for key in ("epochs", "lr", "mse_weight"):
            head_args.extend(("--" + key, str(hp[key])))
        invoke(heads.main, head_args)
    if core.sha(args.checkpoint) != signature["checkpoint_sha256"]:
        raise ValueError("victim checkpoint changed")
    core.atomic_json(out / "fit_done.json", {"recipe": signature, "actor": str(out / "heads" / "resnet" / "best.pt")})
    print("[resnet recipe] Fit complete; test split was not evaluated. Actor: " + str(out / "heads" / "resnet" / "best.pt"), flush=True)


if __name__ == "__main__":
    main()
