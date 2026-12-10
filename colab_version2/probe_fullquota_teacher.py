"""Offline full-quota teacher probe; the deployed selector is unchanged.

Compare the original frozen PlanHeads actor, its original SynOps teacher, and
a small verified teacher search on fixed TRAIN-validation IDs. Every searched
path uses the original rho context, four scheduled quotas, minimum feasible
source cap, and current-time max_dt. No partial actions, noop head, prefix
selection, cross-rho retention, parameter training, or official test access.

The search keeps the original SynOps path plus one alternative. Proposals use
SynOps, spikes, or equally weighted standardized gradients. Endpoints are
measured, not accepted on surrogate utility alone. The original SynOps endpoint
is retained unless an alternative improves at least one workload without
reducing the other. This is an offline teacher, NOT a zero-backward attack or
a monotonicity guarantee. Same rule/settings apply to every model.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import time

if __name__ == "__main__":
    print("[full quota] Offline teacher probe; unchanged frozen actor; no training/test access.", flush=True)

import run_nmnist_selected_model as parent
import check_capacity_cap as capacity
from selector import normalize_target

nm, core, torch = parent.nm, parent.core, parent.torch
heads = nm.heads
VERSION = "fullquota-teacher-validation-v1"
POLICIES = ("original_selector", "teacher_synops", "fullquota_teacher")


def input_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Oracle:
    """Count actual calls; memoize only within one image/rho search."""
    def __init__(self, victim, meter):
        self.victim, self.meter = victim, meter
        self.measured, self.gradients = {}, {}
        self.forwards = self.backward = 0

    @torch.no_grad()
    def observe(self, x):
        key = input_sha(x)
        if key not in self.measured:
            self.forwards += 1
            with self.meter.record():
                logits = self.victim(x)
            value = {"spikes": float(self.meter.spikes[0]), "synops": float(self.meter.synops[0]),
                     "pred": int(logits.argmax(1)[0])}
            if not all(math.isfinite(value[k]) and value[k] >= 0 for k in ("spikes", "synops")):
                raise ValueError("teacher comparison requires finite nonnegative workloads")
            self.measured[key] = value
        return self.measured[key]

    def fields(self, x):
        key = input_sha(x)
        if key not in self.gradients:
            values = {}
            for objective in ("synops", "spikes"):
                self.forwards += 1
                self.backward += 1
                values[objective] = core.teacher_gradient(self.victim, self.meter, x, objective)
            values["joint"] = (normalize_target(values["synops"], x)
                               + normalize_target(values["spikes"], x)) / 2
            self.gradients[key] = values
        return self.gradients[key]


def rank(node, clean):
    s = node["actual"]["spikes"] / clean["spikes"]
    o = node["actual"]["synops"] / clean["synops"]
    return min(s, o), (s + o) / 2


def no_worse(candidate, baseline):
    return all(candidate["actual"][key] >= baseline["actual"][key] for key in ("spikes", "synops"))


def result_row(first, node, clean, index, label, rho):
    actual = node["actual"]
    return {"idx": int(index), "rho": rho, "label": int(label),
            "clean_ok": int(clean["pred"] == int(label)), "adv_ok": int(actual["pred"] == int(label)),
            "keep": int(actual["pred"] == clean["pred"]),
            "spikes_clean": clean["spikes"], "spikes_adv": actual["spikes"],
            "synops_clean": clean["synops"], "synops_adv": actual["synops"],
            "spike_ratio": actual["spikes"] / clean["spikes"],
            "synops_ratio": actual["synops"] / clean["synops"],
            "rho_eff": float(core.rt.rho_eff(first, node["x"])[0]),
            "selected_moves": sum(step["selected"] for step in node["path"])}


@torch.no_grad()
def search(a, victim, meter, first, index, label, rho):
    oracle = Oracle(victim, meter)
    clean = oracle.observe(first)
    if min(clean["spikes"], clean["synops"]) <= 0:
        raise ValueError("teacher ratios require positive clean workloads")
    anchor = {"x": first.clone(), "actual": clean, "path": []}
    beam = [anchor]
    leaves = []
    for step in range(a.steps):
        k, _ = core.schedule(first, rho, step, a.steps)
        children, next_anchor = {}, None
        for node in beam:
            x = node["x"]
            cap = capacity.minimum_capacity_cap(x, k)
            for objective, field in oracle.fields(x).items():
                plan = core.rt.plan_greedy(x[0], field[0], k, cap, max_dt=a.max_dt)
                selected = int(plan[2].sum())
                if selected != k:
                    raise AssertionError("teacher candidate must spend the unchanged FULL step quota")
                sites = x[0, 0].numel()
                src, dst, _ = plan
                distance = (src // sites - dst // sites).abs()
                if (bool((src % sites != dst % sites).any()) or bool((distance == 0).any())
                        or (a.max_dt > 0 and bool((distance > a.max_dt).any()))):
                    raise AssertionError("teacher violated same-site/current-time locality")
                after = core.rt.apply_plan(x[0], plan).unsqueeze(0)
                core.rt.check_retiming(first, after)
                actual = oracle.observe(after)
                trace = {"idx": int(index), "rho": rho, "step": step+1, "field": objective,
                         "source_cap": cap, "requested": k, "selected": selected,
                         "gross_after": sum(t["selected"] for t in node["path"]) + selected,
                         "input_before_sha256": input_sha(x), "input_after_sha256": input_sha(after),
                         "spike_ratio_after": actual["spikes"] / clean["spikes"],
                         "synops_ratio_after": actual["synops"] / clean["synops"]}
                child = {"x": after, "actual": actual, "path": node["path"] + [trace]}
                checksum = input_sha(after)
                children.setdefault(checksum, child)
                if node is anchor and objective == "synops":
                    next_anchor = child
        if next_anchor is None:
            raise AssertionError("original SynOps teacher path was lost")
        # Preserve the exact original SynOps path even when other plans reach
        # the same histogram. At most one other path continues to the next step.
        children[input_sha(next_anchor["x"])] = next_anchor
        leaves = list(children.values())
        anchor = next_anchor
        others = [node for node in leaves if input_sha(node["x"]) != input_sha(anchor["x"])]
        beam = [anchor] + sorted(others, key=lambda node: rank(node, clean), reverse=True)[:1]
    eligible = [node for node in leaves if no_worse(node, anchor)]
    chosen = max(eligible, key=lambda node: rank(node, clean))
    budget = int(core.rt.budget(first, rho)[0])
    for node in (anchor, chosen):
        if sum(t["selected"] for t in node["path"]) != budget:
            raise AssertionError("full-quota trajectory differs from the original gross budget")
    rows = []
    traces = []
    for policy, node in (("teacher_synops", anchor), ("fullquota_teacher", chosen)):
        rows.append({"policy": policy, **result_row(first, node, clean, index, label, rho),
                     "offline_search_forwards": oracle.forwards,
                     "offline_search_backward": oracle.backward,
                     "selector_forwards": 0, "victim_backward": None})
        traces.extend({"policy": policy, **trace} for trace in node["path"])
    return rows, traces


def compare_saved_probe(root, model, index, checksum, label, rows):
    """Reproduce the previously measured teacher rather than silently changing it."""
    saved = nm.read_json(root / "probe" / model / f"sample{index:05d}.json")
    if saved["input_sha256"] != checksum or saved["label"] != int(label):
        raise ValueError("original teacher validation input differs")
    for row in (r for r in rows if r["policy"] == "teacher_synops"):
        old = next(r for r in saved["rows"] if r["rho"] == row["rho"])
        for key in capacity.FIELDS:
            if not math.isclose(float(row[key]), float(old[key]), rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(f"original SynOps teacher did not reproduce: {model}/{index}/{row['rho']}/{key}")


def publish(out, records, a, model):
    rows = [row for record in records for row in record["rows"]]
    traces = [row for record in records for row in record["trace"]]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    core.write_csv(out / "samples.csv", [{key: row.get(key) for key in keys} for row in rows])
    core.write_csv(out / "steps.csv", traces)
    summary = []
    for policy in POLICIES:
        group = [row for row in rows if row["policy"] == policy]
        for item in core.summarize(group, a.rho_values):
            same = [row for row in group if row["rho"] == item["rho"]]
            summary.append({"model": model, "policy": policy, **item,
                            "mean_offline_search_forwards": core.finite_mean(r["offline_search_forwards"] for r in same),
                            "mean_offline_search_backward": core.finite_mean(r["offline_search_backward"] for r in same),
                            "victim_backward": 0 if policy == "original_selector" else None,
                            "selector_forwards": a.steps if policy == "original_selector" else 0})
    core.write_csv(out / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--model", choices=("vgg", "simple", "resnet"), default="vgg")
    parser.add_argument("--out_root")
    parser.add_argument("--reference_capacity")
    parser.add_argument("--reference_heads")
    parser.add_argument("--log_every", type=int, default=1)
    cli = parser.parse_args()
    cli.stage = "evaluate"
    prepared = parent.prepare(cli)
    args, _, _, _, _, signature = prepared
    job = parent.selected_job(prepared)
    a, root = job["a"], Path(args.out_root)
    split_path = root / "capacity" / cli.model / "split.json"
    split = nm.read_json(split_path)
    if not split["val_ids"] or not set(split["val_ids"]).isdisjoint(split["train_ids"]):
        raise ValueError("invalid training/validation separation")
    out = (Path(cli.out_root) if cli.out_root else root / "fullquota_teacher_val_v1") / cli.model
    manifest = {"format": VERSION, "source_sha256": core.sha(__file__), "experiment": signature,
                "helpers_sha256": {Path(module.__file__).name: core.sha(module.__file__)
                                   for module in (parent, core, heads, capacity)},
                "selected": job["signature"], "split_sha256": core.sha(split_path),
                "val_ids": split["val_ids"], "test_access": False, "parameter_training": False,
                "selection": "original SynOps path plus one alternative; full quotas; terminal Pareto filter vs SynOps anchor",
                "fields": ["raw SynOps", "raw spikes", "equal standardized mixture"],
                "runtime_changed": False,
                "warning": "teacher search costs are shared between teacher rows; not zero-backward deployment results"}
    meta = out / "run.json"
    if meta.exists():
        if nm.read_json(meta) != manifest:
            raise ValueError("full-quota probe identity differs; preserve output and choose a new root")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("output exists without its manifest")
        out.mkdir(parents=True, exist_ok=True)
        core.atomic_json(meta, manifest)
    dataset = core.make_dataset(a, train=True)
    if nm.split_for(a, dataset) != split:
        raise ValueError("saved training split/input protocol changed")
    records, victim, meter, actor = [], None, None, None
    started = time.monotonic()
    try:
        for position, index in enumerate(split["val_ids"], 1):
            x, label = dataset[index]
            checksum = input_sha(x)
            path = out / f"sample{index:05d}.json"
            if path.exists():
                record = nm.read_json(path)
                if record["input_sha256"] != checksum or record["label"] != int(label):
                    raise ValueError("cached validation input changed")
            else:
                if actor is None:
                    torch.manual_seed(a.seed)
                    actor = heads.load_actor(job["best"], a.device, job["identity"])
                    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
                    meter = heads.WorkloadMeter(victim)
                first, rows, traces = x.unsqueeze(0).to(a.device).float(), [], []
                for rho in a.rho_values:
                    original = heads.attack(a, victim, meter, actor, first, label, index, rho)
                    rows.append({"policy": "original_selector", **original,
                                 "offline_search_forwards": 0, "offline_search_backward": 0})
                    result, trace = search(a, victim, meter, first, index, label, rho)
                    rows.extend(result)
                    traces.extend(trace)
                    cost = result[-1]
                    print(f"[full quota] {cli.model} {position}/{len(split['val_ids'])} rho={rho}: "
                          f"search F={cost['offline_search_forwards']} B={cost['offline_search_backward']}", flush=True)
                compare_saved_probe(root, cli.model, index, checksum, label, rows)
                record = {"idx": index, "label": int(label), "input_sha256": checksum,
                          "rows": rows, "trace": traces}
                core.atomic_json(path, record)
            compare_saved_probe(root, cli.model, index, checksum, label, record["rows"])
            records.append(record)
            publish(out, records, a, cli.model)
            nm.frozen.verify_signature(job)
            print(f"[full quota] {cli.model} saved {position}/{len(split['val_ids'])}; "
                  f"elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        core.atomic_json(out / "done.json", {"manifest": manifest})
        print("[full quota] Complete: " + str(out / "summary.csv"), flush=True)
    finally:
        del actor, meter, victim, dataset
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
