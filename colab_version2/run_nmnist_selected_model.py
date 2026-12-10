"""Resume one model inside an existing, frozen multi-model N-MNIST experiment.

Do not replace --models in the original runner: its full profile list is part of
the baseline identity. This adapter validates that full identity, then calls the
unchanged per-model fit. It never marks all models complete. Selected-model test
results have a separate frozen manifest and use the full official test split.
No victim weights, training settings, original scripts, or old results change.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    print("[one model] Loading saved N-MNIST experiment.", flush=True)

import continue_nmnist_measured as bridge

nm, core, torch = bridge.original, bridge.core, bridge.torch
VERSION = "nmnist-selected-model-resume-v1"


def prepare(cli):
    bridge.configure_numeric()
    root = Path(cli.experiment_root)
    experiment = nm.read_json(root / "experiment.json")
    policy = experiment["measured_baseline_continuation"]
    profiles = experiment["profiles"]
    names = [p["model"] for p in profiles]
    if len(set(names)) != len(names) or cli.model not in names:
        raise ValueError("selected model not in the saved experiment")
    parents = {str(Path(p["checkpoint"]).parent.parent) for p in profiles}
    if len(parents) != 1:
        raise ValueError("saved checkpoint roots differ")
    code = Path(__file__).resolve().parent
    args = argparse.Namespace(
        checkpoint_root=parents.pop(),
        reference_capacity=str(cli.reference_capacity or code / "runs_capacity_pilot_v1/vgg"),
        reference_heads=str(cli.reference_heads or code / "runs_plan_heads_pilot_v1/vgg"),
        baseline_root=policy["baseline_root"], out_root=str(root),
        data_root=experiment["data_root"], device=experiment["device"],
        clean_batch_size=experiment["clean_batch_size"],
        models=",".join(names), model_names=names, stage=cli.stage,
        audit_per_class=policy["audit_per_class"], log_every=cli.log_every,
    )
    wp, cp, hp, current_profiles, signature, current_policy = bridge.baseline_inputs(args)
    bridge.validate_adoption(args, current_policy)
    signature = {**signature, "measured_baseline_continuation": current_policy}
    if signature != experiment:
        raise ValueError("saved full experiment identity differs")
    profile = next(p for p in current_profiles if p["model"] == cli.model)
    nm.check_victim(profile)
    return args, wp, cp, hp, profile, signature


@contextmanager
def continuation_protocol(policy):
    original = core.protocol_for

    def protocol_for(a, checkpoint):
        return {**original(a, checkpoint), "measured_baseline_continuation": policy}

    with patch.object(core, "protocol_for", protocol_for):
        yield


def fit(prepared):
    args, wp, cp, hp, profile, signature = prepared
    model = profile["model"]
    print(f"[one model] Resume {model} ONLY; unchanged collection/epochs/planner.", flush=True)
    torch.manual_seed(cp["seed"])
    with continuation_protocol(signature["measured_baseline_continuation"]):
        nm.fit_model(args, wp, cp, hp, profile, signature)
    print(f"[one model] {model} fit complete. Other models were not started.", flush=True)


def selected_job(prepared):
    args, _, _, _, profile, signature = prepared
    root, model = Path(args.out_root), profile["model"]
    parent, folder = root / "capacity" / model, root / "heads" / model
    done = nm.read_json(folder / "fit_done.json")
    p, identity = nm.read_json(parent / "protocol.json"), nm.read_json(folder / "identity.json")
    if (done["checkpoint_sha256"] != profile["checkpoint_sha256"] or
            p["checkpoint_sha256"] != profile["checkpoint_sha256"] or
            p["nmnist_adapter_sha256"] != signature["adapter_sha256"] or
            identity["input_protocol"] != p or
            p["measured_baseline_continuation"] != signature["measured_baseline_continuation"]):
        raise ValueError("selected-model fit identity differs")
    for path, digest in ((nm.heads.__file__, identity["source_sha256"]),
                         (parent / "dagger/best.pt", identity["parent_sha256"]),
                         (parent / "split.json", identity["split_sha256"])):
        if core.sha(path) != digest:
            raise ValueError("selected-model input changed: " + str(path))
    blob = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    if blob.get("format") != nm.heads.VERSION or blob["identity"] != identity:
        raise ValueError("selected actor checkpoint identity differs")
    selected = {"epoch": blob["epoch"], "best_sha256": core.sha(folder / "best.pt"),
                "victim_path": profile["checkpoint"], "victim_sha256": profile["checkpoint_sha256"]}
    return {"model": model, "a": nm.config(args, p, profile), "identity": identity,
            "best": folder / "best.pt", "signature": selected}


def evaluate(prepared):
    args, _, _, _, profile, signature = prepared
    root, model = Path(args.out_root), profile["model"]
    job = selected_job(prepared)
    clean = nm.read_json(root / "clean" / model / "result.json")
    if clean["checkpoint_sha256"] != profile["checkpoint_sha256"]:
        raise ValueError("clean baseline belongs to another victim")
    n_test = clean["n"]
    # Keep the original all-model test manifest free for its future evaluation.
    out = root / ("test_" + model)
    manifest = {"format": VERSION, "controller_sha256": core.sha(__file__),
                "experiment_sha256": core.sha(root / "experiment.json"),
                "signature": signature, "selected_model": model,
                "selected": job["signature"], "n_test": n_test, "split": "official_test"}
    path = out / "frozen.json"
    if path.exists():
        if nm.read_json(path) != manifest:
            raise ValueError("selected-model frozen test changed")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("test output exists without its frozen manifest")
        out.mkdir(parents=True, exist_ok=True)
        core.atomic_json(path, manifest)
    rows = nm.frozen.run_job(argparse.Namespace(
        out_root=str(out), n_test=n_test, log_every=args.log_every), job)
    core.write_csv(out / "summary.csv", rows)
    nm.check_victim(profile)
    core.atomic_json(out / "done.json", {"manifest": manifest})
    print(f"[one model] {model} full test complete: {out / 'summary.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--model", choices=("resnet", "vgg", "simple"), default="resnet")
    parser.add_argument("--stage", choices=("fit", "evaluate", "fit-evaluate"), default="fit-evaluate")
    parser.add_argument("--reference_capacity")
    parser.add_argument("--reference_heads")
    parser.add_argument("--log_every", type=int, default=32)
    cli = parser.parse_args()
    if cli.log_every < 1:
        parser.error("log_every must be positive")
    prepared = prepare(cli)
    if cli.stage in ("fit", "fit-evaluate"):
        fit(prepared)
    if cli.stage in ("evaluate", "fit-evaluate"):
        evaluate(prepared)


if __name__ == "__main__":
    main()
