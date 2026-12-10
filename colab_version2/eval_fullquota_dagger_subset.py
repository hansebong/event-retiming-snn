"""Frozen, paired N-MNIST subset evaluation of full-quota DAgger weights.

Use the EXISTING sampled test IDs and original completed evaluation. No fitting,
teacher calls, new sampling, prefix wrapper, or runtime changes. Preserve all old
results. Reuse original image results only when every actor tensor/configuration
matches AND the original cache verifies the current input bytes. Checkpoint epoch
zero alone is not sufficient for reuse. Resume completed new image/rho groups.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

if __name__ == "__main__":
    print("[fullquota test] Frozen weights and existing test IDs; no training/teacher.", flush=True)

import eval_nmnist_subset as subset
import train_fullquota_dagger as fit

parent, nm, core, torch, heads = fit.parent, fit.nm, fit.core, fit.torch, fit.heads
VERSION = "fullquota-dagger-paired-subset-v1"


def pilot_job(prepared, fit_root=None):
    original = parent.selected_job(prepared)
    args, _, _, _, _, signature = prepared
    root, model = Path(args.out_root), original["model"]
    folder = (Path(fit_root) if fit_root else root / "fullquota_dagger_pilot_v1") / model
    identity, done = nm.read_json(folder / "identity.json"), nm.read_json(folder / "done.json")
    if (identity != done["identity"] or identity["format"] != fit.VERSION or
            identity["experiment"] != signature or identity["parent_actor"] != original["signature"] or
            identity["input_protocol"] != original["identity"]["input_protocol"] or
            identity["source_sha256"] != core.sha(fit.__file__) or done["test_evaluated"] is not False):
        raise ValueError("completed pilot/source/parent identity differs")
    for module in (parent, core, heads, fit.teacher, fit.teacher.capacity):
        if identity["helpers_sha256"][Path(module.__file__).name] != core.sha(module.__file__):
            raise ValueError("pilot helper changed: " + str(module.__file__))
    split_path = root / "capacity" / model / "split.json"
    split = nm.read_json(split_path)
    if (core.sha(split_path) != identity["split_sha256"] or identity["val_ids"] != split["val_ids"] or
            not set(identity["teacher_ids"] + identity["dagger_ids"]).issubset(split["train_ids"]) or
            not set(identity["teacher_ids"] + identity["dagger_ids"]).isdisjoint(split["val_ids"])):
        raise ValueError("pilot training/validation split differs")
    best = folder / "best.pt"
    if core.sha(best) != done["best_sha256"]:
        raise ValueError("selected pilot checkpoint changed")
    blob = torch.load(best, map_location="cpu", weights_only=False)
    old = torch.load(original["best"], map_location="cpu", weights_only=False)
    if (blob["format"] != heads.VERSION or blob.get("training_variant") != fit.VERSION or
            blob["identity"] != identity or blob["epoch"] != done["best_epoch"] or
            not math.isclose(blob["val_score"], done["best_score"], rel_tol=1e-12)):
        raise ValueError("selected pilot metadata differs")
    same = (all(blob[key] == old[key] for key in ("format", "n_glob", "n_deep", "hidden", "wide_time"))
            and blob["state_dict"].keys() == old["state_dict"].keys()
            and all(torch.equal(value, old["state_dict"][key]) for key, value in blob["state_dict"].items()))
    selected = {"epoch": blob["epoch"], "best_sha256": core.sha(best),
                "victim_path": original["signature"]["victim_path"],
                "victim_sha256": original["signature"]["victim_sha256"]}
    job = {**original, "best": best, "identity": identity, "signature": selected}
    return original, job, same, {"identity_sha256": core.sha(folder / "identity.json"),
                                 "completion_sha256": core.sha(folder / "done.json")}


def original_subset(prepared, job, selection, selected_path):
    args, _, _, _, profile, signature = prepared
    root, model, a = Path(args.out_root), job["model"], job["a"]
    folder = root / f"test_subset{selection['n']}_seed{selection['seed']}" / model
    meta = nm.read_json(folder / "frozen.json")
    identity = {"format": subset.VERSION, "controller_sha256": core.sha(subset.__file__),
                "parent_sha256": core.sha(parent.__file__), "experiment_sha256": core.sha(root / "experiment.json"),
                "signature": signature, "model": model, "selected": job["signature"],
                "rhos": a.rho_values, "steps": a.steps, "max_dt": a.max_dt}
    if (meta["identity"] != identity or meta["selection"] != selection or
            meta["selection_sha256"] != core.sha(selected_path) or
            nm.read_json(folder / "done.json")["manifest"] != meta):
        raise ValueError("original completed subset has different frozen inputs")
    with (folder / "samples.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [{key: int(value) if key in nm.frozen.INTEGER_FIELDS else float(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]
    width = len(a.rho_values)
    if len(rows) != selection["n"] * width:
        raise ValueError("original subset is incomplete")
    labels = subset.baseline_rows(prepared)
    groups = {index: subset.canonical_group(rows[position*width:(position+1)*width], index, labels[index], a)
              for position, index in enumerate(selection["ids"])}
    key = subset.digest(identity)
    cache = root / "test_image_cache_v1" / model / key
    return groups, cache, key, {"frozen_sha256": core.sha(folder / "frozen.json"),
                              "samples_sha256": core.sha(folder / "samples.csv")}


def publish(out, before, after, job, original, selection, counts):
    core.write_csv(out / "samples.csv", after)
    summary = []
    for description, rows, epoch in (("before", before, 0), ("selected", after, job["signature"]["epoch"])):
        summary.extend({"model": job["model"], "comparison": description, "epoch": epoch,
                        "parent_epoch": original["signature"]["epoch"], **row,
                        "population_n": selection["population_n"], "sample_seed": selection["seed"],
                        "victim_backward": 0, "selector_forwards": job["a"].steps,
                        "victim_forwards_total": job["a"].steps+1}
                       for row in core.summarize(rows, job["a"].rho_values))
    core.write_csv(out / "comparison.csv", summary)
    core.atomic_json(out / "progress.json", {"images": len(after)//len(job["a"].rho_values), **counts})
    return summary


@torch.no_grad()
def evaluate(prepared, n, seed, fit_root=None):
    args, _, _, _, profile, signature = prepared
    root, model = Path(args.out_root), profile["model"]
    selected_path = root / "test_subsets" / f"n{n}_seed{seed}.json"
    if not selected_path.is_file():
        raise ValueError("existing fixed test subset is required; this evaluator does not choose new IDs")
    labels = subset.baseline_rows(prepared)
    selection, _ = subset.frozen_selection(root, labels, n, seed)
    original, job, same, training = pilot_job(prepared, fit_root)
    a = job["a"]
    before, old_cache, old_key, provenance = original_subset(prepared, original, selection, selected_path)
    out = root / f"fullquota_dagger_test_subset{n}_seed{seed}" / model
    manifest = {"format": VERSION, "source_sha256": core.sha(__file__),
                "subset_helper_sha256": core.sha(subset.__file__), "signature": signature,
                "selected": job["signature"], "training": training, "before": provenance,
                "selection": selection, "selection_sha256": core.sha(selected_path),
                "actor_tensors_and_config_equal_to_original": same,
                "rule": "unchanged heads.attack; no training/teacher; reuse only verified equal actor and input",
                "test_selection": "weights chosen on TRAIN-validation, not by this test evaluator"}
    frozen = out / "frozen.json"
    if out.exists() and any(out.iterdir()) and not frozen.exists():
        raise ValueError("new test output exists without a frozen manifest")
    subset.save_or_match(frozen, manifest)
    cache = out / "image_cache"
    cache.mkdir(exist_ok=True)
    dataset = core.make_dataset(a, train=False)
    if len(dataset) != len(labels) or not hasattr(dataset, "labels") or list(dataset.labels) != labels:
        raise ValueError("official test data/order differs")
    actor = victim = meter = None
    before_rows, after_rows = [], []
    counts = {"new_images": 0, "reused_identical_original_images": 0, "reused_new_cache_images": 0}
    started = time.monotonic()
    try:
        for position, index in enumerate(selection["ids"], 1):
            x, label = dataset[index]
            label = int(label)
            if label != labels[index] or (x.shape[0], *x.shape[-2:]) != (profile["T"], profile["height"], profile["width"]):
                raise ValueError("selected input label/shape differs")
            checksum = fit.teacher.input_sha(x)
            old_group = before[index]
            old_path = old_cache / f"sample{index:05d}.json"
            input_verified = False
            if old_path.exists():
                record = nm.read_json(old_path)
                if (record["cache_key"] != old_key or record["input_sha256"] != checksum or
                        record["idx"] != index or record["label"] != label or
                        subset.canonical_group(record["rows"], index, label, a) != old_group):
                    raise ValueError("original cached input/results differ")
                input_verified = True
            path = cache / f"sample{index:05d}.json"
            if path.exists():
                record = nm.read_json(path)
                if record["idx"] != index or record["label"] != label or record["input_sha256"] != checksum:
                    raise ValueError("new cached input differs")
                group = subset.canonical_group(record["rows"], index, label, a)
                counts["reused_new_cache_images"] += 1
            else:
                if same and input_verified:
                    group, origin = old_group, "identical_original_actor_and_input"
                    counts["reused_identical_original_images"] += 1
                else:
                    if victim is None:
                        torch.manual_seed(a.seed)
                        victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
                        meter = heads.WorkloadMeter(victim)
                        actor = heads.load_actor(job["best"], a.device, job["identity"])
                    first = x.unsqueeze(0).to(a.device).float()
                    group = subset.canonical_group([heads.attack(a, victim, meter, actor, first, label, index, rho)
                                                    for rho in a.rho_values], index, label, a)
                    origin = "frozen_fullquota_dagger_actor"
                    counts["new_images"] += 1
                record = {"idx": index, "label": label, "input_sha256": checksum, "origin": origin, "rows": group}
            for new, old in zip(group, old_group):
                if new["clean_ok"] != old["clean_ok"] or any(
                    not math.isclose(new[key], old[key], rel_tol=1e-6, abs_tol=1e-6)
                    for key in ("spikes_clean", "synops_clean")):
                    raise ValueError("paired clean baseline differs")
            if same and input_verified and group != old_group:
                raise ValueError("identical frozen actor/input has inconsistent cached results")
            if not path.exists():
                core.atomic_json(path, record)
            before_rows.extend(old_group)
            after_rows.extend(group)
            if position % args.log_every == 0 or position == n:
                nm.frozen.verify_signature(job)
                nm.frozen.verify_signature(original)
                publish(out, before_rows, after_rows, job, original, selection, counts)
                print(f"[fullquota test] {model}: {position}/{n}, new={counts['new_images']}, "
                      f"reused={counts['reused_identical_original_images']+counts['reused_new_cache_images']}, "
                      f"elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        result = publish(out, before_rows, after_rows, job, original, selection, counts)
        core.atomic_json(out / "done.json", {"manifest": manifest, "execution": counts})
        print("[fullquota test] Complete: " + str(out / "comparison.csv"), flush=True)
        return result
    finally:
        del actor, victim, meter, dataset
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--model", choices=("vgg", "simple", "resnet"), default="vgg")
    parser.add_argument("--fit_root")
    parser.add_argument("--n_test", type=int, default=1000)
    parser.add_argument("--sample_seed", type=int, default=2026)
    parser.add_argument("--reference_capacity")
    parser.add_argument("--reference_heads")
    parser.add_argument("--log_every", type=int, default=32)
    cli = parser.parse_args()
    if min(cli.n_test, cli.log_every) < 1:
        parser.error("invalid test size/logging interval")
    cli.stage = "evaluate"
    evaluate(parent.prepare(cli), cli.n_test, cli.sample_seed, cli.fit_root)


if __name__ == "__main__":
    main()
