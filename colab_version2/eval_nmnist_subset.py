"""Frozen N-MNIST test subset, with deterministic proportional stratification.

Only evaluation size changes. No fitting or teacher calls. Save the selected
original test IDs before inspecting attack results; reuse them across models and
rhos. Import only compatible frozen full-test prefixes. Cache complete image/rho
groups so interruption or later expansion does not repeat their victim queries.
Old checkpoints, manifests, full-test CSVs and original scripts remain unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

if __name__ == "__main__":
    print("[subset] Loading frozen N-MNIST evaluator; no training.", flush=True)

import run_nmnist_selected_model as parent

nm, core, torch = parent.nm, parent.core, parent.torch
VERSION = "nmnist-proportional-test-subset-v1"
ROW_FIELDS = ("idx", "rho", "label", "clean_ok", "adv_ok", "keep", "spikes_clean", "spikes_adv",
              "synops_clean", "synops_adv", "spike_ratio", "synops_ratio", "rho_eff",
              "victim_backward", "selector_forwards", "victim_forwards_final_measurement")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def select_ids(labels, n, seed):
    """Largest-remainder class quotas; selection uses labels and seed only."""
    if not 1 <= n <= len(labels):
        raise ValueError("subset size must be between 1 and the full test size")
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[int(label)].append(index)
    total = len(labels)
    quota = {y: n * len(ids) // total for y, ids in groups.items()}
    remainder = n - sum(quota.values())
    order = sorted(groups, key=lambda y: (-(n * len(groups[y]) % total), y))
    for y in order[:remainder]:
        quota[y] += 1
    rng = random.Random(seed)
    chosen = []
    for y in sorted(groups):
        ids = list(groups[y])
        rng.shuffle(ids)
        chosen.extend(ids[:quota[y]])
    rng.shuffle(chosen)
    assert len(chosen) == len(set(chosen)) == n
    classes = [{"label": y, "population": len(groups[y]), "selected": quota[y]} for y in sorted(groups)]
    return chosen, classes


def save_or_match(path, value):
    if path.exists():
        if nm.read_json(path) != value:
            raise ValueError("frozen evaluation settings differ: " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        core.atomic_json(path, value)


def baseline_rows(prepared):
    args, _, _, _, _, signature = prepared
    all_rows = [parent.bridge.clean_rows(Path(args.out_root) / "clean" / p["model"] / "samples.csv")
                for p in signature["profiles"]]
    labels = [r["label"] for r in all_rows[0]]
    if any([r["label"] for r in rows] != labels for rows in all_rows[1:]):
        raise ValueError("saved official test labels differ between models")
    return labels


def frozen_selection(root, labels, n, seed):
    ids, classes = select_ids(labels, n, seed)
    selection = {"format": VERSION, "population": "official_NMNIST_test", "population_n": len(labels),
                 "n": n, "seed": seed, "method": "proportional class quotas by largest remainder; seeded random sampling",
                 "labels_sha256": digest(labels), "ids": ids, "classes": classes,
                 "selection_inputs": "labels, sample size and seed only; no predictions or attack results"}
    path = root / "test_subsets" / f"n{n}_seed{seed}.json"
    save_or_match(path, selection)
    return selection, path


def canonical_group(rows, index, label, a):
    if len(rows) != len(a.rho_values):
        raise ValueError("incomplete cached rho group")
    clean = None
    result = []
    for row, rho in zip(rows, a.rho_values):
        row = {key: row[key] for key in ROW_FIELDS}
        if (row["idx"] != index or row["label"] != label or row["rho"] != rho or
                row["victim_backward"] != 0 or row["selector_forwards"] != a.steps or
                row["victim_forwards_final_measurement"] != 1):
            raise ValueError("cached image/rho identity or inference cost differs")
        if not all(math.isfinite(float(v)) for v in row.values()):
            raise ValueError("nonfinite cached measurement")
        for stem in ("spikes", "synops"):
            if row[stem + "_clean"] <= 0 or row[stem + "_adv"] < 0:
                raise ValueError("invalid cached workload")
            ratio = row["spike_ratio" if stem == "spikes" else "synops_ratio"]
            if not math.isclose(ratio, row[stem + "_adv"] / row[stem + "_clean"], rel_tol=1e-10):
                raise ValueError("cached ratio disagrees with raw workload")
        before = row["spikes_clean"], row["synops_clean"], row["clean_ok"]
        if clean is not None and before != clean:
            raise ValueError("clean baseline differs between rho runs")
        clean = before
        result.append(row)
    return result


def legacy_results(prepared, job, labels):
    """Read compatible old full-test records; never choose IDs from results."""
    args, _, _, _, profile, signature = prepared
    root, model = Path(args.out_root), profile["model"]
    result, origins = {}, {}
    for folder in (root / ("test_" + model), root / "test"):
        csv_path, frozen = folder / model / "samples.csv", folder / "frozen.json"
        if not csv_path.exists():
            continue
        if not frozen.is_file():
            raise ValueError("cannot reuse full-test results without their frozen manifest")
        meta = nm.read_json(frozen)
        if (meta.get("signature") != signature or meta.get("n_test") != len(labels) or
                meta.get("split") != "official_test"):
            raise ValueError("full-test protocol differs; refusing result reuse")
        if folder == root / ("test_" + model):
            if (meta.get("format") != parent.VERSION or meta.get("selected_model") != model or
                    meta.get("controller_sha256") != core.sha(parent.__file__) or
                    meta.get("experiment_sha256") != core.sha(root / "experiment.json") or
                    meta.get("selected") != job["signature"]):
                raise ValueError("full-test selected actor/controller differs")
        else:
            selected = [r for r in meta.get("selected", []) if r.get("model") == model]
            if selected != [{"model": model, **job["signature"]}]:
                raise ValueError("multi-model full-test actor differs")
        rows, completed = nm.frozen.load_prefix(csv_path, job["a"].rho_values, job["a"].steps, len(labels))
        provenance = {"kind": "frozen_full_test_prefix", "path": str(csv_path),
                      "csv_sha256": core.sha(csv_path), "manifest_sha256": core.sha(frozen),
                      "input_scope": "same frozen protocol and official test IDs; old evaluator did not store per-input hashes"}
        width = len(job["a"].rho_values)
        for index in range(completed):
            group = canonical_group(rows[index * width:(index + 1) * width], index, labels[index], job["a"])
            if index in result and result[index] != group:
                raise ValueError("overlapping frozen full-test measurements disagree")
            result[index], origins[index] = group, provenance
        print(f"[subset] Compatible saved results: {completed}/{len(labels)} images in {folder.name}", flush=True)
    return result, origins


def publish(out, rows, job, selection, counts):
    summary = [{"model": job["model"], "epoch": job["signature"]["epoch"], **r,
                "population_n": selection["population_n"], "sample_seed": selection["seed"],
                "sampling": "proportional_stratified_random", "victim_backward": 0,
                "selector_forwards": job["a"].steps, "victim_forwards_attack": job["a"].steps,
                "victim_forwards_final_measurement": 1}
               for r in core.summarize(rows, job["a"].rho_values)]
    core.write_csv(out / "samples.csv", rows)
    core.write_csv(out / "summary.csv", summary)
    core.atomic_json(out / "progress.json", {"images": len(rows) // len(job["a"].rho_values), **counts})
    return summary


@torch.no_grad()
def evaluate(prepared, n, seed):
    args, _, _, _, profile, signature = prepared
    root, model = Path(args.out_root), profile["model"]
    labels = baseline_rows(prepared)
    # Freeze sampling BEFORE loading any attack measurements.
    selection, selected_path = frozen_selection(root, labels, n, seed)
    job = parent.selected_job(prepared)
    a = job["a"]
    identity = {"format": VERSION, "controller_sha256": core.sha(__file__),
                "parent_sha256": core.sha(parent.__file__), "experiment_sha256": core.sha(root / "experiment.json"),
                "signature": signature, "model": model, "selected": job["signature"],
                "rhos": a.rho_values, "steps": a.steps, "max_dt": a.max_dt}
    # Sample count and seed do not affect the attack on a fixed image/rho.
    cache_key = digest(identity)
    cache = root / "test_image_cache_v1" / model / cache_key
    save_or_match(cache / "identity.json", identity)
    out = root / f"test_subset{n}_seed{seed}" / model
    manifest = {"identity": identity, "selection_sha256": core.sha(selected_path),
                "selection": selection, "evaluation": "frozen official-test subset; no training/teacher calls",
                "reuse_note": "attack cost columns describe each attack; current execution may reuse saved measurements"}
    if out.exists() and any(out.iterdir()) and not (out / "frozen.json").exists():
        raise ValueError("subset output exists without its manifest")
    save_or_match(out / "frozen.json", manifest)
    legacy, origins = legacy_results(prepared, job, labels)
    dataset = core.make_dataset(a, train=False)
    if len(dataset) != len(labels) or not hasattr(dataset, "labels") or list(dataset.labels) != labels:
        raise ValueError("official test data/label order differs from the saved clean baseline")
    saved_clean = parent.bridge.clean_rows(root / "clean" / model / "samples.csv")
    rows, counts = [], {"new_images": 0, "reused_full_test_images": 0, "reused_cache_images": 0}
    victim = meter = actor = None
    started = time.monotonic()
    try:
        for position, index in enumerate(selection["ids"], 1):
            x, label = dataset[index]
            label = int(label)
            if label != labels[index] or (x.shape[0], *x.shape[-2:]) != (profile["T"], profile["height"], profile["width"]):
                raise ValueError("selected input label or shape differs")
            input_sha = hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
            path = cache / f"sample{index:05d}.json"
            pending_record = None
            if path.exists():
                record = nm.read_json(path)
                if (record["cache_key"] != cache_key or record["input_sha256"] != input_sha or
                        record["idx"] != index or record["label"] != label):
                    raise ValueError("cached image content/identity differs")
                group = canonical_group(record["rows"], index, label, a)
                if index in legacy and legacy[index] != group:
                    raise ValueError("cached and frozen full-test results disagree")
                counts["reused_cache_images"] += 1
            else:
                if index in legacy:
                    group, origin = legacy[index], origins[index]
                    counts["reused_full_test_images"] += 1
                else:
                    if victim is None:
                        torch.manual_seed(a.seed)
                        victim = nm.heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
                        meter = nm.heads.WorkloadMeter(victim)
                        actor = nm.heads.load_actor(job["best"], a.device, job["identity"])
                    first = x.unsqueeze(0).to(a.device).float()
                    group = canonical_group([nm.heads.attack(a, victim, meter, actor, first, label, index, rho)
                                             for rho in a.rho_values], index, label, a)
                    origin = {"kind": "computed_on_frozen_selected_actor"}
                    counts["new_images"] += 1
                pending_record = {"cache_key": cache_key, "idx": index, "label": label,
                                  "input_sha256": input_sha, "origin": origin, "rows": group}
            expected_clean_ok = int(saved_clean[index]["label"] == saved_clean[index]["pred"])
            if any(r["clean_ok"] != expected_clean_ok for r in group):
                raise ValueError("selected clean correctness differs from the adopted baseline")
            if pending_record is not None:
                core.atomic_json(path, pending_record)
            rows.extend(group)
            if position % args.log_every == 0 or position == n:
                nm.frozen.verify_signature(job)
                publish(out, rows, job, selection, counts)
                print(f"[subset] {model}: {position}/{n}, new={counts['new_images']}, "
                      f"reused={counts['reused_full_test_images'] + counts['reused_cache_images']}, "
                      f"elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        nm.frozen.verify_signature(job)
        summary = publish(out, rows, job, selection, counts)
        core.atomic_json(out / "done.json", {"manifest": manifest, "execution": counts})
        print(f"[subset] Complete: {out / 'summary.csv'}", flush=True)
        return summary
    finally:
        del actor, meter, victim, dataset
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--model", choices=("resnet", "vgg", "simple"), default="resnet")
    parser.add_argument("--n_test", type=int, default=1000)
    parser.add_argument("--sample_seed", type=int, default=2026)
    parser.add_argument("--log_every", type=int, default=32)
    parser.add_argument("--reference_capacity")
    parser.add_argument("--reference_heads")
    cli = parser.parse_args()
    if min(cli.n_test, cli.log_every) < 1:
        parser.error("sample count and log_every must be positive")
    cli.stage = "evaluate"
    prepared = parent.prepare(cli)
    evaluate(prepared, cli.n_test, cli.sample_seed)


if __name__ == "__main__":
    main()
