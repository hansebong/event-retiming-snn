"""Training-only validation of a NEW nested-prefix attack wrapper.

Use a fixed reference rho for selector context/step quotas at every requested
rho. Halt BEFORE applying an action that exceeds the requested gross budget.
Each requested rho therefore visits an initial segment of the same trajectory.
Among already observed feasible prefixes, retain a prefix only if both measured
spikes and SynOps dominate the previous retained prefix. Candidate sets are
nested across budgets, so returned workloads are nondecreasing by construction
under deterministic inference; strict improvement is NOT guaranteed.

Four state/selector forwards plus one final trajectory observation are used.
Selecting a prefix reuses these observations: no candidate queries, backward,
extra training or cross-budget result sharing is needed during deployment.
This wrapper uses measured workload feedback and changes budget conditioning /
per-step allocation. Do not call it the old attack or learned monotonicity.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

if __name__ == "__main__":
    print("[nested prefix] Validation only; no training or test access.", flush=True)

import run_nmnist_selected_model as parent

nm, core, torch = parent.nm, parent.core, parent.torch
heads = nm.heads
VERSION = "nested-observed-prefix-validation-v1"


def input_sha(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def state_measurement(state):
    return {"spikes": float(state["spikes"][0]), "synops": float(state["synops"][0]),
            "pred": int(state["logits"].argmax(1)[0])}


def dominates(candidate, previous):
    return (candidate["spikes"] >= previous["spikes"] and candidate["synops"] >= previous["synops"]
            and (candidate["spikes"] > previous["spikes"] or candidate["synops"] > previous["synops"]))


@torch.no_grad()
def attack(a, victim, meter, actor, first, label, index, rho, reference_rho):
    if not 0 <= rho <= reference_rho <= 1:
        raise ValueError("requested rho must not exceed the fixed reference rho")
    actor.eval()
    budget = int(core.rt.budget(first, rho)[0])
    current, best_input = first.clone(), first.clone()
    spent = best_spent = best_step = 0
    blocked, best, clean = False, None, None
    trace = []

    def consider(measured, step):
        nonlocal best, best_input, best_spent, best_step
        if best is None or dominates(measured, best):
            best, best_input, best_spent, best_step = dict(measured), current.clone(), spent, step

    for step in range(a.steps):
        state = heads.extract_state(victim, meter, current)
        actual = state_measurement(state)
        if clean is None:
            clean = dict(actual)
        consider(actual, step)
        # SAME context and nominal quotas for every requested rho.
        k, context = core.schedule(first, reference_rho, step, a.steps)
        destination, source = actor(current, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])
        before_hash = input_sha(current)
        moves = 0
        if not blocked and k > 0:
            candidate = heads.actor_plan(current[0], destination[0], source[0], k, a.max_dt)
            moves = int(candidate[2].sum())
            if spent + moves > budget:
                blocked = True  # do not apply a smaller, different action; preserve nesting
            else:
                current = core.rt.apply_plan(current[0], candidate).unsqueeze(0)
                spent += moves
                core.rt.check_retiming(first, current)
        if spent > budget:
            raise AssertionError("intermediate attack exceeded its requested gross budget")
        trace.append({"idx": int(index), "rho": rho, "step": step, "budget": budget,
                      "spikes_before": actual["spikes"], "synops_before": actual["synops"],
                      "input_before_sha256": before_hash, "input_after_sha256": input_sha(current),
                      "planned_quota": k, "proposed_moves": moves, "spent_after": spent,
                      "blocked": int(blocked)})
    # The fifth victim call observes the last feasible trajectory input. The
    # returned prefix was measured by one of the five observations already.
    with meter.record():
        logits = victim(current)
    final = {"spikes": float(meter.spikes[0]), "synops": float(meter.synops[0]),
             "pred": int(logits.argmax(1)[0])}
    consider(final, a.steps)
    core.rt.check_retiming(first, best_input)
    if best_spent > budget or best["spikes"] < clean["spikes"] or best["synops"] < clean["synops"]:
        raise AssertionError("invalid returned prefix")
    row = {"idx": int(index), "rho": rho, "label": int(label),
           "clean_ok": int(clean["pred"] == int(label)), "adv_ok": int(best["pred"] == int(label)),
           "keep": int(best["pred"] == clean["pred"]),
           "spikes_clean": clean["spikes"], "spikes_adv": best["spikes"],
           "synops_clean": clean["synops"], "synops_adv": best["synops"],
           "spike_ratio": core.relative(best["spikes"], clean["spikes"]),
           "synops_ratio": core.relative(best["synops"], clean["synops"]),
           "rho_eff": float(core.rt.rho_eff(first, best_input)[0]),
           "returned_gross_moves": best_spent, "trajectory_gross_moves": spent,
           "unspent": budget-best_spent, "chosen_prefix_step": best_step,
           "budget_blocked": int(blocked), "output_sha256": input_sha(best_input),
           "victim_backward": 0, "selector_forwards": a.steps,
           "victim_forwards_total": a.steps+1,
           "victim_state_forwards": a.steps, "victim_final_observation_forwards": 1,
           "victim_output_remeasurement_forwards": 0}
    return best_input, row, trace


def assert_nested(rows):
    previous = None
    for row in sorted(rows, key=lambda r: r["rho"]):
        if previous is not None and any(row[key] < previous[key] for key in ("spikes_adv", "synops_adv")):
            raise AssertionError("nested-prefix guarantee failed; inspect determinism/context/planner")
        previous = row


def publish(out, records, a, model):
    rows = [row for record in records for row in record["rows"]]
    traces = [row for record in records for row in record["trace"]]
    keys = list(dict.fromkeys(key for row in rows for key in row))
    core.write_csv(out / "samples.csv", [{key: row.get(key) for key in keys} for row in rows])
    core.write_csv(out / "prefixes.csv", traces)
    summary = []
    for policy in ("original", "nested_prefix"):
        group = [r for r in rows if r["policy"] == policy]
        for item in core.summarize(group, a.rho_values):
            row = {"model": model, "policy": policy, **item, "victim_backward": 0,
                   "selector_forwards": a.steps, "victim_forwards_total": a.steps+1,
                   "mean_chosen_prefix_step": None, "mean_returned_gross_moves": None}
            if policy == "nested_prefix":
                same_rho = [r for r in group if r["rho"] == item["rho"]]
                row.update(mean_chosen_prefix_step=core.finite_mean(r["chosen_prefix_step"] for r in same_rho),
                           mean_returned_gross_moves=core.finite_mean(r["returned_gross_moves"] for r in same_rho))
            summary.append(row)
    core.write_csv(out / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--model", choices=("vgg", "resnet", "simple"), default="vgg")
    parser.add_argument("--reference_rho", type=float, default=.3)
    parser.add_argument("--out_root")
    parser.add_argument("--reference_capacity")
    parser.add_argument("--reference_heads")
    parser.add_argument("--log_every", type=int, default=1)
    cli = parser.parse_args()
    if not math.isfinite(cli.reference_rho) or not 0 < cli.reference_rho <= 1:
        parser.error("invalid fixed reference rho")
    cli.stage = "evaluate"
    prepared = parent.prepare(cli)
    args, _, _, _, profile, signature = prepared
    job = parent.selected_job(prepared)
    a, root = job["a"], Path(args.out_root)
    if sorted(a.rho_values) != a.rho_values or max(a.rho_values) > cli.reference_rho:
        raise ValueError("reference rho must cover the fixed sorted evaluation budgets")
    split_path = root / "capacity" / cli.model / "split.json"
    split = nm.read_json(split_path)
    if not set(split["train_ids"]).isdisjoint(split["val_ids"]):
        raise ValueError("validation overlaps training")
    out_root = Path(cli.out_root) if cli.out_root else root / "nested_prefix_val_v1"
    out = out_root / cli.model
    manifest = {"format": VERSION, "source_sha256": core.sha(__file__),
                "parent_sha256": core.sha(parent.__file__), "experiment": signature,
                "selected": job["signature"], "reference_rho": cli.reference_rho,
                "split_sha256": core.sha(split_path), "val_ids": split["val_ids"],
                "rule": "same reference context/quotas; halt before over-budget move; retain dominating observed prefixes",
                "guarantee": "nondecreasing measured spike/SynOps by construction under deterministic inference; may be flat",
                "feedback": "uses actual workload already observed by state extraction and the final trajectory observation",
                "test_access": False, "parameter_training": False}
    meta = out / "run.json"
    if meta.exists():
        if nm.read_json(meta) != manifest:
            raise ValueError("nested-prefix validation settings changed")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("output exists without its manifest")
        out.mkdir(parents=True, exist_ok=True)
        core.atomic_json(meta, manifest)
    dataset = core.make_dataset(a, train=True)
    if nm.split_for(a, dataset) != split:
        raise ValueError("training split/input protocol changed")
    records = []
    victim = meter = actor = None
    try:
        for position, index in enumerate(split["val_ids"], 1):
            x, label = dataset[index]
            path = out / f"sample{index:05d}.json"
            checksum = input_sha(x)
            if path.exists():
                record = nm.read_json(path)
                if record["input_sha256"] != checksum or record["idx"] != index or record["label"] != int(label):
                    raise ValueError("validation input changed")
            else:
                if actor is None:
                    torch.manual_seed(a.seed)
                    actor = heads.load_actor(job["best"], a.device, job["identity"])
                    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
                    meter = heads.WorkloadMeter(victim)
                first = x.unsqueeze(0).to(a.device).float()
                rows, traces, nested_rows = [], [], []
                for rho in a.rho_values:
                    original = heads.attack(a, victim, meter, actor, first, label, index, rho)
                    rows.append({"model": cli.model, "policy": "original", **original,
                                 "victim_forwards_total": a.steps+1})
                    _, measured, trace = attack(a, victim, meter, actor, first, label, index, rho, cli.reference_rho)
                    rows.append({"model": cli.model, "policy": "nested_prefix", **measured})
                    nested_rows.append(measured)
                    traces.extend(trace)
                assert_nested(nested_rows)
                record = {"idx": index, "label": int(label), "input_sha256": checksum, "rows": rows, "trace": traces}
                core.atomic_json(path, record)
            assert_nested([r for r in record["rows"] if r["policy"] == "nested_prefix"])
            records.append(record)
            publish(out, records, a, cli.model)
            nm.frozen.verify_signature(job)
            print(f"[nested prefix] {cli.model} {position}/{len(split['val_ids'])} validation images saved", flush=True)
        core.atomic_json(out / "done.json", {"manifest": manifest})
        print("[nested prefix] Complete: " + str(out / "summary.csv"), flush=True)
    finally:
        del actor, meter, victim, dataset
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
