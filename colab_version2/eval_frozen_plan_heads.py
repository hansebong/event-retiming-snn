"""Frozen full-test evaluation of the two selected plan-head actors.

No training, teacher queries, or victim backward. Original training files are
unchanged. Freeze all inputs before inference; save resumable result prefixes
and report progress every log_every images. Results do not select new weights.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

if __name__ == "__main__":
    print("[frozen test] Loading evaluation libraries.", flush=True)

import torch
import finetune_plan_heads as heads

core = heads.core
VERSION = "frozen-plan-heads-test-v1"
INTEGER_FIELDS = {"idx", "label", "clean_ok", "adv_ok", "keep", "victim_backward",
                  "selector_forwards", "victim_forwards_final_measurement"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare(args):
    jobs = []
    for model, expected_epoch in (("vgg", args.vgg_epoch), ("simple", args.simple_epoch)):
        parent = Path(args.parent_root) / model
        folder = Path(args.heads_root) / model
        identity = read_json(folder / "identity.json")
        protocol = read_json(parent / "protocol.json")
        split = read_json(parent / "split.json")
        checkpoint = Path(args.checkpoint_root) / core.MODEL_DIRS[model] / "checkpoint_max.pth"
        best = folder / "best.pt"
        if protocol.get("planner_policy") != "minimum_feasible_source_cap":
            raise ValueError("expected capacity planner: " + model)
        if identity["input_protocol"] != protocol or identity["format"] != heads.VERSION:
            raise ValueError("head/parent identity mismatch: " + model)
        for name, digest in protocol["source_sha256"].items():
            if core.sha(Path(core.__file__).with_name(name)) != digest:
                raise ValueError("training source changed: " + name)
        checks = ((heads.__file__, identity["source_sha256"]),
                  (heads.capacity.__file__, protocol["planner_sha256"]),
                  (parent / "dagger" / "best.pt", identity["parent_sha256"]),
                  (parent / "split.json", identity["split_sha256"]),
                  (checkpoint, protocol["checkpoint_sha256"]))
        for path, digest in checks:
            if core.sha(path) != digest:
                raise ValueError("frozen input changed: " + str(path))
        if not set(split["val_ids"]).isdisjoint(split["train_ids"]):
            raise ValueError("validation/train overlap: " + model)
        blob = torch.load(best, map_location="cpu", weights_only=False)
        if blob.get("format") != heads.VERSION or blob["identity"] != identity:
            raise ValueError("actor identity mismatch: " + model)
        if blob["epoch"] != expected_epoch:
            raise ValueError(f"{model}: expected selected epoch {expected_epoch}, found {blob['epoch']}")
        config = argparse.Namespace(**protocol)
        config.device, config.data_root, config.workers = args.device, args.data_root, 0
        config.checkpoint = str(checkpoint)
        signature = {"model": model, "epoch": blob["epoch"], "best_path": str(best.absolute()),
                     "best_sha256": core.sha(best), "victim_path": str(checkpoint.absolute()),
                     "victim_sha256": core.sha(checkpoint), "identity": identity}
        jobs.append({"model": model, "a": config, "identity": identity, "best": best,
                     "split": split, "signature": signature})
    if jobs[0]["split"]["val_ids"] != jobs[1]["split"]["val_ids"]:
        raise ValueError("validation images differ between models")
    common = ("dataset", "T", "seed", "rho_values", "steps", "max_dt", "objective",
              "n_collect", "n_dagger", "n_val", "epochs", "val_every", "batch_size",
              "hidden", "lr", "mse_weight", "source_cap")
    for key in common:
        if getattr(jobs[0]["a"], key) != getattr(jobs[1]["a"], key):
            raise ValueError("training/attack setting differs: " + key)
    for key in ("epochs", "lr", "mse_weight"):
        if jobs[0]["identity"][key] != jobs[1]["identity"][key]:
            raise ValueError("head refinement setting differs: " + key)
    manifest = {"format": VERSION, "runner_sha256": core.sha(__file__),
                "device": args.device, "torch_version": str(torch.__version__),
                "data_root": str(Path(args.data_root).absolute()), "n_test": args.n_test,
                "split": "test", "selection": "already selected validation epochs; no test selection",
                "models": [job["signature"] for job in jobs]}
    return jobs, manifest


def load_prefix(path, rhos, steps, n_test):
    if not path.exists():
        return [], 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [{key: int(value) if key in INTEGER_FIELDS else float(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]
    if len(rows) % len(rhos) or len(rows) > n_test * len(rhos):
        raise ValueError("saved results are not a complete image prefix")
    for position, row in enumerate(rows):
        if row["idx"] != position // len(rhos) or row["rho"] != rhos[position % len(rhos)]:
            raise ValueError("saved result ordering differs")
        if row["victim_backward"] != 0 or row["selector_forwards"] != steps:
            raise ValueError("saved inference cost differs")
    return rows, len(rows) // len(rhos)


def verify_signature(job):
    signature = job["signature"]
    if (core.sha(job["best"]) != signature["best_sha256"] or
            core.sha(signature["victim_path"]) != signature["victim_sha256"]):
        raise ValueError("selected actor or victim changed during evaluation")


@torch.no_grad()
def run_job(args, job):
    a = job["a"]
    directory = Path(args.out_root) / job["model"]
    directory.mkdir(exist_ok=True)
    samples = directory / "samples.csv"
    rows, start = load_prefix(samples, a.rho_values, a.steps, args.n_test)
    verify_signature(job)
    if start < args.n_test:
        core.check_common_args(a)
        torch.manual_seed(a.seed)
        victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
        meter = heads.WorkloadMeter(victim)
        actor = heads.load_actor(job["best"], a.device, job["identity"])
        dataset = core.make_dataset(a, train=False)
        if len(dataset) != args.n_test:
            raise ValueError(f"expected full test split of {args.n_test} images, found {len(dataset)}")
        started = time.monotonic()
        print(f"[frozen test] {job['model']} epoch {job['signature']['epoch']}: starting at {start}/{args.n_test}", flush=True)
        for index in range(start, args.n_test):
            x, label = dataset[index]
            x = x.unsqueeze(0).to(a.device).float()
            for rho in a.rho_values:
                row = heads.attack(a, victim, meter, actor, x, label, index, rho)
                if row["victim_backward"] != 0 or row["selector_forwards"] != a.steps:
                    raise AssertionError("unexpected inference cost")
                rows.append(row)
            if (index + 1) % args.log_every == 0 or index + 1 == args.n_test:
                verify_signature(job)
                core.write_csv(samples, rows)
                print(f"[frozen test] {job['model']}: {index + 1}/{args.n_test}, elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        del actor, victim, meter, dataset
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()
    verify_signature(job)
    summary = [{"model": job["model"], "epoch": job["signature"]["epoch"], **row,
                "victim_backward": 0, "selector_forwards": a.steps,
                "victim_forwards_attack": a.steps, "victim_forwards_final_measurement": 1}
               for row in core.summarize(rows, a.rho_values)]
    core.write_csv(directory / "summary.csv", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent_root", "heads_root", "checkpoint_root", "out_root", "data_root"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n_test", type=int, default=264)
    parser.add_argument("--vgg_epoch", type=int, default=4)
    parser.add_argument("--simple_epoch", type=int, default=2)
    parser.add_argument("--log_every", type=int, default=16)
    args = parser.parse_args()
    if args.n_test < 1 or args.log_every < 1:
        parser.error("test count and progress interval must be positive")
    jobs, manifest = prepare(args)
    out = Path(args.out_root)
    freeze_path = out / "frozen.json"
    if freeze_path.exists():
        if read_json(freeze_path) != manifest:
            raise ValueError("frozen inputs/settings changed; keep this evaluation immutable")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("output is nonempty without a frozen manifest")
        out.mkdir(parents=True, exist_ok=True)
        core.atomic_json(freeze_path, manifest)
    summaries = []
    for job in jobs:
        summaries.extend(run_job(args, job))
    for job in jobs:
        verify_signature(job)
    core.write_csv(out / "summary.csv", summaries)
    core.atomic_json(out / "done.json", {"manifest": manifest, "images_per_model": args.n_test})
    print("[frozen test] Complete: " + str(out / "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
