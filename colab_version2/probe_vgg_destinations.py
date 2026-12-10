"""Controlled one-step destination interventions on the frozen VGG path.

At each ORIGINAL visited state, hold src/amount/quota fixed. Compare original
destinations, next-best selector destination, and low-occupancy destinations.
Always continue with the original action. Report ALL prespecified conditions;
never choose a branch to deploy or sum branch gains into a purported attack.
TRAIN-validation only, no training/teacher/victim backward. Extra victim queries
are offline diagnostic cost. The existing mechanism audit is a required control.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

if __name__ == "__main__":
    print("[destination control] Same source/amount; local interventions; no training/test/teacher.", flush=True)

import diagnose_vgg_mechanism as audit

fit, parent, nm, core, torch, heads = audit.fit, audit.parent, audit.nm, audit.core, audit.torch, audit.heads
VERSION = "fixed-source-destination-control-v1"
CONDITIONS = ("original", "second_choice", "spread")


@torch.no_grad()
def destination_plan(x, score, original, max_dt, condition):
    """Same ordered source vector and indivisible amount vector in all arms."""
    src, old_dst, amount = original
    if condition == "original" or not src.numel():
        return tuple(v.clone() for v in original)
    length, sites = x.shape[0], x[0].numel()
    source_t, site = src // sites, src % sites
    times = torch.arange(length, device=x.device)[:, None]
    allowed = (times-source_t[None]).abs() > 0
    if max_dt > 0:
        allowed &= (times-source_t[None]).abs() <= max_dt
    q = score.reshape(length, sites).float()
    if condition == "second_choice":
        choices = allowed & (times != (old_dst // sites)[None])
        # A one-option neighborhood cannot be changed; keep its original target.
        changed = choices.any(0)
        td = q[:, site].masked_fill(~choices, float("-inf")).argmax(0)
        dst = torch.where(changed, td*sites+site, old_dst)
    elif condition == "spread":
        # Remove ALL fixed outgoing amounts before assigning inflow. Different
        # sites are independent, so process one source per site in parallel.
        # Within each site preserve the original selector's source order.
        load = x.flatten().clone().float()
        load.index_add_(0, src, -amount.float())
        ordered = torch.argsort(site, stable=True)
        _, counts = torch.unique_consecutive(site[ordered], return_counts=True)
        starts = counts.cumsum(0)-counts
        ranks = torch.arange(len(src), device=x.device)-torch.repeat_interleave(starts, counts)
        dst = torch.empty_like(old_dst)
        for rank in range(int(counts.max())):
            positions = ordered[ranks == rank]
            j, source = site[positions], source_t[positions]
            valid = (times-source[None]).abs() > 0
            if max_dt > 0:
                valid &= (times-source[None]).abs() <= max_dt
            occupancy = load.reshape(length, sites)[:, j].masked_fill(~valid, float("inf"))
            least = occupancy == occupancy.min(0).values[None]
            # Lowest final load, then highest frozen selector q, then earliest t.
            td = q[:, j].masked_fill(~least, float("-inf")).argmax(0)
            target = td*sites+j
            dst[positions] = target
            load.index_add_(0, target, amount[positions].float())
    else:
        raise ValueError("unknown prespecified destination condition")
    return src.clone(), dst, amount.clone()


def plan_stats(x, plan):
    src, dst, amount = plan
    selected = int(amount.sum())
    _, inverse = torch.unique(dst, return_inverse=True)
    inflow = torch.zeros(int(inverse.max())+1 if inverse.numel() else 0, device=x.device)
    inflow.index_add_(0, inverse, amount.float())
    return {"selected": selected,
            "destination_collision_fraction": float((inflow-1).clamp_min(0).sum())/selected if selected else 0.,
            "destination_occupied_before_fraction": float(amount[x.flatten()[dst] > 0].sum())/selected if selected else 0.,
            "max_destination_inflow": float(inflow.max()) if inflow.numel() else 0.}


def same_snapshot(measured, saved):
    for key in ("input_sha256", "spikes", "synops"):
        if measured[key] != saved[key]:
            raise ValueError("original trajectory no longer matches mechanism audit: " + key)
    old = {(r["kind"], r["layer"]): r for r in saved["layers"]}
    if len(old) != len(measured["layers"]):
        raise ValueError("profiled layer set changed")
    for row in measured["layers"]:
        previous = old[row["kind"], row["layer"]]
        if row["output_sum"] != previous["output_sum"]:
            raise ValueError("original per-layer output changed: " + row["layer"])


def serialize_plan(plan):
    return {key: value.detach().cpu().tolist() for key, value in zip(("src", "dst", "amount"), plan)}


@torch.no_grad()
def observe(victim, meter, x, extract=False):
    with audit.Profiler(victim, meter) as profiler:
        if extract:
            state = heads.extract_state(victim, meter, x)
            logits = state["logits"]
        else:
            state = None
            with meter.record():
                logits = victim(x)
    if len(profiler.snapshots) != 1:
        raise AssertionError("one observation must use exactly one victim forward")
    return profiler.snapshots[0], int(logits.argmax(1)[0]), state


@torch.no_grad()
def controlled_attack(a, victim, meter, actor, first, label, index, rho, reference):
    if reference["row"]["idx"] != index or reference["row"]["rho"] != rho:
        raise ValueError("wrong reference image/rho")
    refs = reference["snapshots"]
    if len(refs) != a.steps+1:
        raise ValueError("incomplete reference trajectory")
    cache = {}
    for snap in refs:
        key = snap["input_sha256"]
        if key in cache:
            same_snapshot(snap, cache[key])
        cache[key] = snap
    current, clean_pred, trials = first.clone(), None, []
    calls = {"victim": 0, "actor": 0}

    def vh(*_):
        calls["victim"] += 1

    def ah(*_):
        calls["actor"] += 1

    hv, ha = victim.register_forward_hook(vh), actor.register_forward_hook(ah)
    actor.eval()
    extra_forwards, reused = 0, 0
    try:
        for step in range(a.steps):
            before, pred, state = observe(victim, meter, current, extract=True)
            same_snapshot(before, refs[step])
            if clean_pred is None:
                clean_pred = pred
            k, context = core.schedule(first, rho, step, a.steps)
            q, residual = actor(current, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])
            original = heads.actor_plan(current[0], q[0], residual[0], k, a.max_dt)
            fit.validate_plan(current[0], original, k, a.max_dt)
            original_after = core.rt.apply_plan(current[0], original).unsqueeze(0)
            reference_action = reference["actions"][step]
            if (fit.teacher.input_sha(original_after) != refs[step+1]["input_sha256"] or
                    reference_action["input_before_sha256"] != fit.teacher.input_sha(current) or
                    reference_action["selected"] != k):
                raise ValueError("original chosen action differs from mechanism audit")
            for condition in CONDITIONS:
                plan = destination_plan(current[0], q[0], original, a.max_dt, condition)
                if not torch.equal(plan[0], original[0]) or not torch.equal(plan[2], original[2]):
                    raise AssertionError("controlled branch changed source or movement amount")
                fit.validate_plan(current[0], plan, k, a.max_dt)
                after = core.rt.apply_plan(current[0], plan).unsqueeze(0)
                core.rt.check_retiming(first, after)
                checksum = fit.teacher.input_sha(after)
                new_forward = 0
                if checksum in cache:
                    measured = cache[checksum]
                    reused += int(condition != "original")
                else:
                    measured, _, _ = observe(victim, meter, after)
                    cache[checksum] = measured
                    extra_forwards += 1
                    new_forward = 1
                selected = int(plan[2].sum())
                changed = int(plan[2][plan[1] != original[1]].sum())
                clean, original_measured = refs[0], refs[step+1]
                rows = []
                by_layer = {(r["kind"], r["layer"]): r for r in original_measured["layers"]}
                pre_layer = {(r["kind"], r["layer"]): r for r in before["layers"]}
                for layer in measured["layers"]:
                    key = layer["kind"], layer["layer"]
                    delta = layer["output_sum"]-by_layer[key]["output_sum"]
                    item = {"kind": layer["kind"], "layer": layer["layer"], "order": layer["order"],
                            "output_change_vs_original": delta,
                            "spike_change_vs_original_pp": 100*delta/clean["spikes"] if key[0] == "lif" else 0.,
                            "synops_change_vs_original_pp": 100*delta/clean["synops"] if key[0] == "synops" else 0.,
                            "spike_increment_from_before_pp": 100*(layer["output_sum"]-pre_layer[key]["output_sum"])/clean["spikes"] if key[0] == "lif" else 0.}
                    if key[0] == "lif":
                        item["reset_reconstruction_valid"] = layer["reset_reconstruction_valid"]
                    for metric in ("positive_input_sum", "positive_input_time_concentration", "reset_excess_per_spike"):
                        left, right = layer.get(metric), by_layer[key].get(metric)
                        item[metric+"_change_vs_original"] = left-right if left is not None and right is not None else None
                    rows.append(item)
                trials.append({"idx": int(index), "rho": rho, "step": step+1, "condition": condition,
                               "requested": k, **plan_stats(current[0], plan),
                               "changed_destination_fraction": changed/selected if selected else 0.,
                               "spike_increment_from_before_pp": 100*(measured["spikes"]-before["spikes"])/clean["spikes"],
                               "synops_increment_from_before_pp": 100*(measured["synops"]-before["synops"])/clean["synops"],
                               "spike_change_vs_original_pp": 100*(measured["spikes"]-original_measured["spikes"])/clean["spikes"],
                               "synops_change_vs_original_pp": 100*(measured["synops"]-original_measured["synops"])/clean["synops"],
                               "both_no_worse_than_original": int(measured["spikes"] >= original_measured["spikes"] and measured["synops"] >= original_measured["synops"]),
                               "pareto_improves_original": int(measured["spikes"] >= original_measured["spikes"] and measured["synops"] >= original_measured["synops"] and (measured["spikes"] > original_measured["spikes"] or measured["synops"] > original_measured["synops"])),
                               "both_non_decreasing_from_before": int(measured["spikes"] >= before["spikes"] and measured["synops"] >= before["synops"]),
                               "event_time_concentration_after": measured["event_time_concentration"],
                               "new_diagnostic_forwards": new_forward, "input_after_sha256": checksum,
                               "plan": serialize_plan(plan), "layer_differences": rows})
            # Counterfactual branches NEVER alter the next original visited state.
            current = original_after
        final, pred, _ = observe(victim, meter, current)
        same_snapshot(final, refs[-1])
    finally:
        hv.remove()
        ha.remove()
    if calls != {"victim": a.steps+1+extra_forwards, "actor": a.steps}:
        raise AssertionError("diagnostic query accounting differs")
    clean = refs[0]
    row = {"idx": index, "rho": rho, "label": int(label), "clean_ok": int(clean_pred == int(label)),
           "adv_ok": int(pred == int(label)), "keep": int(pred == clean_pred),
           "spikes_clean": clean["spikes"], "spikes_adv": final["spikes"],
           "synops_clean": clean["synops"], "synops_adv": final["synops"],
           "spike_ratio": core.relative(final["spikes"], clean["spikes"]),
           "synops_ratio": core.relative(final["synops"], clean["synops"]),
           "rho_eff": float(core.rt.rho_eff(first, current)[0]), "victim_backward": 0,
           "selector_forwards": a.steps, "victim_forwards_final_measurement": 1}
    if row != reference["row"]:
        raise AssertionError("original attack outputs changed during controlled diagnostic")
    return {"original_row": row, "trials": trials, "execution": {
        "victim_forwards_total": calls["victim"], "original_path_forwards": a.steps+1,
        "extra_diagnostic_forwards": extra_forwards, "reused_branch_observations": reused,
        "selector_forwards": calls["actor"], "victim_backward": 0}}


def publish(out, records, a):
    rows, layers, costs = [], [], []
    for record in records:
        for attack in record["attacks"]:
            original = attack["original_row"]
            costs.append({"idx": record["idx"], "rho": original["rho"], **attack["execution"]})
            for trial in attack["trials"]:
                row = {k: v for k, v in trial.items() if k not in ("plan", "layer_differences")}
                rows.append(row)
                layers.extend({"idx": row["idx"], "rho": row["rho"], "step": row["step"],
                               "condition": row["condition"], **layer} for layer in trial["layer_differences"])
    audit.write_rows(out / "trials.csv", rows)
    audit.write_rows(out / "layer_differences.csv", layers)
    audit.write_rows(out / "execution.csv", costs)

    def grouped(data, keys, filename):
        groups = {}
        for row in data:
            groups.setdefault(tuple(row[k] for k in keys), []).append(row)
        summary = []
        for key, group in groups.items():
            numbers = [k for k in dict.fromkeys(k for r in group for k in r)
                       if k not in (*keys, "idx") and any(isinstance(r.get(k), (float, int)) for r in group)]
            summary.append({**dict(zip(keys, key)), "n": len(group),
                            **{"mean_"+k: audit.mean(r.get(k) for r in group) for k in numbers}})
        audit.write_rows(out / filename, summary)
    grouped(rows, ("rho", "step", "condition"), "step_summary.csv")
    grouped(layers, ("rho", "step", "condition", "kind", "layer", "order"), "layer_summary.csv")
    grouped(costs, ("rho",), "execution_summary.csv")
    originals = [attack["original_row"] for r in records for attack in r["attacks"]]
    core.write_csv(out / "original_summary.csv", core.summarize(originals, a.rho_values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--model", choices=("vgg", "simple"), default="vgg")
    parser.add_argument("--expected_epoch", type=int, default=4)
    parser.add_argument("--reference_root")
    parser.add_argument("--fit_root")
    parser.add_argument("--out_root")
    parser.add_argument("--reference_capacity")
    parser.add_argument("--reference_heads")
    parser.add_argument("--log_every", type=int, default=1)
    cli = parser.parse_args()
    cli.stage = "evaluate"
    prepared = parent.prepare(cli)
    args, _, _, _, _, signature = prepared
    _, job, _, training = audit.evaluation.pilot_job(prepared, cli.fit_root)
    root, a = Path(args.out_root), job["a"]
    if job["signature"]["epoch"] != cli.expected_epoch:
        raise ValueError("frozen selected epoch differs")
    reference = (Path(cli.reference_root) if cli.reference_root else root / "mechanism_audit_v1") / cli.model
    meta, done = nm.read_json(reference / "run.json"), nm.read_json(reference / "done.json")
    if (done["manifest"] != meta or not done["selected_validation_reproduced"] or
            meta["source_sha256"] != core.sha(audit.__file__) or meta["experiment"] != signature or
            meta["selected"] != job["signature"] or meta["training"] != training or
            meta["helper_sha256"] != core.sha(audit.evaluation.__file__) or
            meta["val_ids"] != job["identity"]["val_ids"]):
        raise ValueError("completed mechanism reference differs from current actor/runtime/source")
    out = (Path(cli.out_root) if cli.out_root else root / "destination_control_v1") / cli.model
    refs = [reference / f"sample{idx:05d}.json" for idx in meta["val_ids"]]
    manifest = {"format": VERSION, "source_sha256": core.sha(__file__), "audit_sha256": core.sha(audit.__file__),
                "reference_manifest_sha256": core.sha(reference / "run.json"),
                "reference_records_sha256": [core.sha(p) for p in refs], "selected": job["signature"],
                "experiment": signature, "conditions": list(CONDITIONS), "val_ids": meta["val_ids"],
                "control": "hold ordered src and amount fixed; vary destinations only; continue original path",
                "selection": "all conditions reported; no winner chosen for deployment",
                "test_access": False, "parameter_training": False, "teacher_queries": 0,
                "warning": "one-step effects at original visited states, NOT a new full attack evaluation"}
    if out.exists() and any(out.iterdir()) and not (out / "run.json").exists():
        raise ValueError("output exists without frozen identity")
    audit.evaluation.subset.save_or_match(out / "run.json", manifest)
    dataset = core.make_dataset(a, train=True)
    split = nm.read_json(root / "capacity" / cli.model / "split.json")
    if nm.split_for(a, dataset) != split or split["val_ids"] != meta["val_ids"]:
        raise ValueError("saved TRAIN-validation split differs")
    records, actor, victim, meter = [], None, None, None
    started = time.monotonic()
    try:
        for position, (index, ref_path) in enumerate(zip(meta["val_ids"], refs), 1):
            x, label = dataset[index]
            checksum = fit.teacher.input_sha(x)
            old = nm.read_json(ref_path)
            if old["idx"] != index or old["label"] != int(label) or old["input_sha256"] != checksum:
                raise ValueError("original validation input differs")
            path = out / f"sample{index:05d}.json"
            if path.exists():
                record = nm.read_json(path)
                if record["idx"] != index or record["label"] != int(label) or record["input_sha256"] != checksum:
                    raise ValueError("cached destination intervention input differs")
            else:
                if actor is None:
                    torch.manual_seed(a.seed)
                    actor = heads.load_actor(job["best"], a.device, job["identity"])
                    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
                    meter = heads.WorkloadMeter(victim)
                attacks = []
                first = x.unsqueeze(0).to(a.device).float()
                for rho in a.rho_values:
                    ref = next(r for r in old["attacks"] if r["row"]["rho"] == rho)
                    result = controlled_attack(a, victim, meter, actor, first, label, index, rho, ref)
                    attacks.append(result)
                    print(f"[destination control] {cli.model} {position}/{len(refs)} rho={rho}; "
                          f"extra F={result['execution']['extra_diagnostic_forwards']}", flush=True)
                record = {"idx": index, "label": int(label), "input_sha256": checksum, "attacks": attacks}
                core.atomic_json(path, record)
            records.append(record)
            publish(out, records, a)
            nm.frozen.verify_signature(job)
            print(f"[destination control] saved {position}/{len(refs)}; elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        core.atomic_json(out / "done.json", {"manifest": manifest, "original_trajectory_reproduced": True})
        print("[destination control] Complete: " + str(out), flush=True)
    finally:
        del actor, victim, meter, dataset
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
