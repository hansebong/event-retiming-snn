"""Observe the frozen full-quota VGG actor on its saved TRAIN-validation IDs.

No training, teacher, gradients through the victim, candidate search or new
attack decisions. Hook the unchanged heads.attack and observe its existing
state forwards + final measurement. Per-layer/time currents, spikes, source
plans, destination inflow, reconstructed hard-reset excess and pooling border
loss are diagnostic associations, NOT causal interventions.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time
from unittest.mock import patch

if __name__ == "__main__":
    print("[mechanism] Frozen actor; TRAIN validation only; no training/teacher.", flush=True)

import torch.nn as nn
from spikingjelly.activation_based import neuron
import eval_fullquota_dagger_subset as evaluation

fit, parent, nm, core, torch, heads = (evaluation.fit, evaluation.parent, evaluation.nm,
                                     evaluation.core, evaluation.torch, evaluation.heads)
VERSION = "frozen-vgg-mechanism-audit-v1"


def mean(values):
    valid = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(valid) / len(valid) if valid else None


def write_rows(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    core.write_csv(path, [{k: r.get(k) for k in keys} for r in rows])


def time_sum(x):
    return x.detach().float().flatten(1).sum(1).cpu().tolist()


def concentration(x):
    """Mean temporal concentration per active nonnegative cell, not global time."""
    x = x.detach().float().clamp_min(0).flatten(1)
    total = x.sum(0)
    active = total > 0
    return float((x.square().sum(0)[active] / total[active].square()).mean()) if bool(active.any()) else None


@torch.no_grad()
def lif_record(module, current, spikes):
    if current.shape[1] != 1 or module.v_reset is None:
        raise ValueError("diagnostic expects batch one and hard-reset LIF")
    v = torch.full_like(current[0], float(module.v_reset))
    mismatch, excess = 0, []
    for t in range(current.shape[0]):
        # Same arithmetic as the LIF charge rule; use the ACTUAL emitted spikes
        # to update the reconstructed membrane, and report reconstruction error.
        if module.decay_input:
            h = v + (current[t] - (v - float(module.v_reset))) / float(module.tau)
        else:
            h = v - (v - float(module.v_reset)) / float(module.tau) + current[t]
        expected = (h >= float(module.v_threshold)).to(spikes)
        mismatch += int((expected != spikes[t]).sum())
        excess.append(float(((h - float(module.v_threshold)).clamp_min(0) * spikes[t]).sum()))
        v = h * (1 - spikes[t]) + float(module.v_reset) * spikes[t]
    final = module.v.detach()
    v_error = float((v - final).abs().max())
    valid = mismatch == 0 and bool(torch.allclose(v, final, atol=1e-5, rtol=1e-5))
    output = float(spikes.sum())
    by_time = time_sum(spikes)
    return {"kind": "lif", "input_sum": float(current.sum()), "output_sum": output,
            "positive_input_sum": float(current.clamp_min(0).sum()),
            "negative_input_magnitude": float((-current).clamp_min(0).sum()),
            "positive_input_time_concentration": concentration(current),
            "output_peak_time_fraction": max(by_time) / output if output else None,
            "active_output_cells": int((spikes.sum(0) > 0).sum()),
            "reset_reconstruction_valid": int(valid), "spike_reconstruction_mismatches": mismatch,
            "final_v_max_abs_error": v_error,
            "reset_excess_sum": sum(excess) if valid else None,
            "reset_excess_per_spike": sum(excess) / output if valid and output else None,
            "input_sum_by_time": time_sum(current), "positive_input_sum_by_time": time_sum(current.clamp_min(0)),
            "output_sum_by_time": by_time, "reset_excess_by_time": excess if valid else None}


@torch.no_grad()
def pool_record(module, x, out):
    row = {"kind": "pool", "input_sum": float(x.sum()), "output_sum": float(out.sum()),
           "input_height": x.shape[-2], "input_width": x.shape[-1],
           "output_height": out.shape[-2], "output_width": out.shape[-1],
           "input_sum_by_time": time_sum(x), "output_sum_by_time": time_sum(out)}
    pair = lambda value: tuple(value) if isinstance(value, (list, tuple)) else (value, value)
    if (isinstance(module, nn.AvgPool2d) and pair(module.kernel_size) == (2, 2)
            and pair(module.stride) == (2, 2) and pair(module.padding) == (0, 0) and not module.ceil_mode):
        h, w = x.shape[-2:]
        retained = x[..., :h//2*2, :w//2*2]
        discarded = float(x.sum() - retained.sum())
        row.update(pool_discarded_border_sum=discarded,
                   pool_discarded_border_fraction=discarded / float(x.sum()) if float(x.sum()) else None,
                   pool_scaled_output_minus_retained=float(out.sum()*4 - retained.sum()))
    return row


class Profiler:
    def __init__(self, victim, meter):
        self.victim, self.meter = victim, meter
        self.handles, self.snapshots = [], []
        self.names = {id(m): name for name, m in victim.named_modules()}
        groups = [group for _, group in meter.consumers]
        if len(groups) != len(set(groups)):
            raise ValueError("consumer groups must each identify one module; residual blocks need another adapter")

    def start(self, module, args):
        self.layers = []
        self.input_sha = fit.teacher.input_sha(args[0])
        self.event_concentration = concentration(args[0][0])

    def observe_layer(self, module, args, out):
        x = args[0].detach()
        if isinstance(module, neuron.LIFNode):
            row = lif_record(module, x, out.detach())
        else:
            row = pool_record(module, x, out.detach())
        self.layers.append({"layer": self.names[id(module)], "order": len(self.layers), **row})

    def finish(self, module, args, out):
        layers = list(self.layers)
        for consumer, group in self.meter.consumers:
            value = self.meter.synops_tb[group].detach()
            layers.append({"layer": self.names[id(consumer)], "order": group, "kind": "synops",
                           "output_sum": float(value.sum()), "output_sum_by_time": time_sum(value)})
        snapshot = {"input_sha256": self.input_sha, "spikes": float(self.meter.spikes[0]),
                    "synops": float(self.meter.synops[0]), "event_time_concentration": self.event_concentration,
                    "layers": layers}
        for kind, key in (("lif", "spikes"), ("synops", "synops")):
            if not math.isclose(sum(r["output_sum"] for r in layers if r["kind"] == kind), snapshot[key], rel_tol=1e-6, abs_tol=1e-5):
                raise AssertionError("layer measurements do not reconcile with original workload meter")
        self.snapshots.append(snapshot)

    def __enter__(self):
        self.handles.append(self.victim.register_forward_pre_hook(self.start))
        for module in self.victim.modules():
            if isinstance(module, (neuron.LIFNode, nn.AvgPool2d, nn.MaxPool2d, nn.AdaptiveAvgPool2d)):
                self.handles.append(module.register_forward_hook(self.observe_layer))
        self.handles.append(self.victim.register_forward_hook(self.finish))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()


@torch.no_grad()
def audit_attack(a, victim, meter, actor, first, label, index, rho):
    actions, calls = [], {"actor": 0}
    original_plan = heads.actor_plan

    def actor_hook(*_):
        calls["actor"] += 1

    def observe_plan(x, destination, source, k, max_dt):
        plan = original_plan(x, destination, source, k, max_dt)
        fit.validate_plan(x, plan, k, max_dt)
        src, dst, amount = plan
        after = core.rt.apply_plan(x, plan)
        _, inverse = torch.unique(dst, return_inverse=True)
        inflow = torch.zeros(int(inverse.max())+1 if inverse.numel() else 0, device=x.device)
        inflow.index_add_(0, inverse, amount.float())
        selected = int(amount.sum())
        _, priority = heads.destination_and_priority(destination, source, max_dt)
        negative = int(amount[priority.flatten()[src] < 0].sum())
        gross = sum(r["selected"] for r in actions) + selected
        net = float((after.unsqueeze(0)-first).abs().sum()) / 2
        actions.append({"idx": int(index), "rho": rho, "step": len(actions)+1, "requested": int(k),
                        "selected": selected, "source_cap": fit.teacher.capacity.minimum_capacity_cap(x, k),
                        "source_voxels": src.numel(), "unique_destinations": inflow.numel(),
                        "max_destination_inflow": float(inflow.max()) if inflow.numel() else 0.,
                        "destination_collision_fraction": float((inflow-1).clamp_min(0).sum()) / selected if selected else 0.,
                        "destination_occupied_before_fraction": float(amount[x.flatten()[dst] > 0].sum()) / selected if selected else 0.,
                        "selector_priority_negative_fraction": negative / selected if selected else 0.,
                        "gross_after": gross, "net_after": net, "gross_minus_net_after": gross-net,
                        "input_before_sha256": fit.teacher.input_sha(x),
                        "input_after_sha256": fit.teacher.input_sha(after)})
        return plan

    actor.eval()
    handle = actor.register_forward_hook(actor_hook)
    try:
        with Profiler(victim, meter) as profiler, patch.object(heads, "actor_plan", observe_plan):
            row = heads.attack(a, victim, meter, actor, first, label, index, rho)
    finally:
        handle.remove()
    snapshots = profiler.snapshots
    if len(snapshots) != a.steps+1 or len(actions) != a.steps or calls["actor"] != a.steps:
        raise AssertionError("diagnostic changed the victim/selector call counts")
    for step, action in enumerate(actions):
        if (snapshots[step]["input_sha256"] != action["input_before_sha256"] or
                snapshots[step+1]["input_sha256"] != action["input_after_sha256"]):
            raise AssertionError("observed forward is not the original chosen trajectory")
    for key, start, end in (("spikes", "spikes_clean", "spikes_adv"), ("synops", "synops_clean", "synops_adv")):
        if snapshots[0][key] != row[start] or snapshots[-1][key] != row[end]:
            raise AssertionError("diagnostic endpoints differ from the original attack")
    return {"row": row, "actions": actions, "snapshots": snapshots,
            "victim_forwards": len(snapshots), "selector_forwards": calls["actor"], "victim_backward": 0}


def publish(out, records, a, model, epoch):
    attacks = [attack for record in records for attack in record["attacks"]]
    rows = [attack["row"] for attack in attacks]
    core.write_csv(out / "samples.csv", rows)
    core.write_csv(out / "summary.csv", [{"model": model, "epoch": epoch, **r} for r in core.summarize(rows, a.rho_values)])
    steps, layers, actions, differences = [], [], [], []
    for record in records:
        by_rho = {}
        clean_key = None
        for attack in record["attacks"]:
            row, snaps = attack["row"], attack["snapshots"]
            current_clean = (snaps[0]["input_sha256"], snaps[0]["spikes"], snaps[0]["synops"])
            if clean_key is not None and current_clean != clean_key:
                raise ValueError("paired rho trajectories do not have the same clean baseline")
            clean_key = current_clean
            rho = row["rho"]
            by_rho[rho] = attack
            actions.extend(attack["actions"])
            clean = snaps[0]
            base_layers = {(r["kind"], r["layer"]): r for r in clean["layers"]}
            for step, snap in enumerate(snaps):
                previous = snaps[max(0, step-1)]
                steps.append({"idx": row["idx"], "rho": rho, "step": step,
                              "spike_increase_pct": 100*(snap["spikes"]/clean["spikes"]-1),
                              "synops_increase_pct": 100*(snap["synops"]/clean["synops"]-1),
                              "incremental_spikes_pct_clean": 100*(snap["spikes"]-previous["spikes"])/clean["spikes"],
                              "incremental_synops_pct_clean": 100*(snap["synops"]-previous["synops"])/clean["synops"],
                              "event_time_concentration": snap["event_time_concentration"]})
                for layer in snap["layers"]:
                    base = base_layers[layer["kind"], layer["layer"]]
                    delta = layer["output_sum"] - base["output_sum"]
                    scalar = {k: v for k, v in layer.items() if not isinstance(v, list)}
                    layers.append({"idx": row["idx"], "rho": rho, "step": step, **scalar,
                                   "output_delta": delta,
                                   "output_ratio_clean": layer["output_sum"]/base["output_sum"] if base["output_sum"] else None,
                                   "spike_contribution_pct_clean": 100*delta/clean["spikes"] if layer["kind"] == "lif" else 0.,
                                   "synops_contribution_pct_clean": 100*delta/clean["synops"] if layer["kind"] == "synops" else 0.})
        for low, high in zip(a.rho_values, a.rho_values[1:]):
            left, right = by_rho[low]["snapshots"][-1], by_rho[high]["snapshots"][-1]
            clean = by_rho[low]["snapshots"][0]
            left_layers = {(r["kind"], r["layer"]): r for r in left["layers"]}
            for layer in right["layers"]:
                prior = left_layers[layer["kind"], layer["layer"]]
                delta = layer["output_sum"]-prior["output_sum"]
                item = {"idx": record["idx"], "rho_low": low, "rho_high": high,
                        "kind": layer["kind"], "layer": layer["layer"], "order": layer["order"],
                        "output_change": delta,
                        "spike_change_contribution_pp": 100*delta/clean["spikes"] if layer["kind"] == "lif" else 0.,
                        "synops_change_contribution_pp": 100*delta/clean["synops"] if layer["kind"] == "synops" else 0.}
                for key in ("input_sum", "positive_input_sum", "reset_excess_sum", "reset_excess_per_spike",
                            "positive_input_time_concentration", "pool_discarded_border_sum"):
                    item[key+"_change"] = layer[key]-prior[key] if layer.get(key) is not None and prior.get(key) is not None else None
                differences.append(item)
    write_rows(out / "steps.csv", steps)
    write_rows(out / "layers.csv", layers)
    write_rows(out / "actions.csv", actions)
    write_rows(out / "rho_layer_differences.csv", differences)

    def grouped(data, keys, filename):
        groups = {}
        for item in data:
            groups.setdefault(tuple(item[k] for k in keys), []).append(item)
        result = []
        for key, group in groups.items():
            numerical = [k for k in dict.fromkeys(k for r in group for k in r)
                         if k not in (*keys, "idx") and any(isinstance(r.get(k), (int, float)) for r in group)]
            result.append({**dict(zip(keys, key)), "n": len(group),
                           **{"mean_"+k: mean(r.get(k) for r in group) for k in numerical}})
        write_rows(out / filename, result)
    grouped(steps, ("rho", "step"), "step_summary.csv")
    grouped(actions, ("rho", "step"), "action_summary.csv")
    grouped(layers, ("rho", "step", "kind", "layer", "order"), "layer_summary.csv")
    grouped(differences, ("rho_low", "rho_high", "kind", "layer", "order"), "rho_layer_summary.csv")


def check_validation(out, reference, rhos):
    with reference.open(encoding="utf-8-sig", newline="") as stream:
        expected = {float(r["rho"]): r for r in csv.DictReader(stream) if r["comparison"] == "selected"}
    with (out / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        measured = list(csv.DictReader(stream))
    for row in measured:
        old = expected[float(row["rho"])]
        for key in ("n", "mean_clean_ok", "mean_adv_ok", "mean_keep", "mean_spike_ratio", "mean_synops_ratio", "mean_rho_eff"):
            if not math.isclose(float(row[key]), float(old[key]), rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError("diagnostic differs from saved selected validation: " + key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--model", choices=("vgg", "simple"), default="vgg")
    parser.add_argument("--expected_epoch", type=int, default=4)
    parser.add_argument("--out_root")
    parser.add_argument("--fit_root")
    parser.add_argument("--reference_capacity")
    parser.add_argument("--reference_heads")
    parser.add_argument("--log_every", type=int, default=1)
    cli = parser.parse_args()
    cli.stage = "evaluate"
    prepared = parent.prepare(cli)
    args, _, _, _, _, signature = prepared
    _, job, _, training = evaluation.pilot_job(prepared, cli.fit_root)
    a, root = job["a"], Path(args.out_root)
    if job["signature"]["epoch"] != cli.expected_epoch:
        raise ValueError("selected epoch differs from the requested frozen diagnostic")
    fit_folder = (Path(cli.fit_root) if cli.fit_root else root / "fullquota_dagger_pilot_v1") / cli.model
    reference = fit_folder / "selected_validation.csv"
    split = nm.read_json(root / "capacity" / cli.model / "split.json")
    if split["val_ids"] != job["identity"]["val_ids"] or not set(split["val_ids"]).isdisjoint(split["train_ids"]):
        raise ValueError("saved train/validation split differs")
    out = (Path(cli.out_root) if cli.out_root else root / "mechanism_audit_v1") / cli.model
    manifest = {"format": VERSION, "source_sha256": core.sha(__file__), "experiment": signature,
                "helper_sha256": core.sha(evaluation.__file__), "training": training, "selected": job["signature"],
                "val_ids": split["val_ids"], "reference_sha256": core.sha(reference),
                "rule": "observe unchanged heads.attack; existing steps+1 victim calls; no teacher/training",
                "test_access": False, "causal_interventions": False,
                "reset_note": "hard-reset excess is interpreted only when reconstruction checks pass"}
    meta = out / "run.json"
    if out.exists() and any(out.iterdir()) and not meta.exists():
        raise ValueError("diagnostic output exists without manifest")
    evaluation.subset.save_or_match(meta, manifest)
    dataset = core.make_dataset(a, train=True)
    if nm.split_for(a, dataset) != split:
        raise ValueError("saved TRAIN dataset split differs")
    records, actor, victim, meter = [], None, None, None
    started = time.monotonic()
    try:
        for position, index in enumerate(split["val_ids"], 1):
            x, label = dataset[index]
            checksum = fit.teacher.input_sha(x)
            path = out / f"sample{index:05d}.json"
            if path.exists():
                record = nm.read_json(path)
                if record["idx"] != index or record["label"] != int(label) or record["input_sha256"] != checksum:
                    raise ValueError("cached diagnostic input differs")
            else:
                if actor is None:
                    torch.manual_seed(a.seed)
                    actor = heads.load_actor(job["best"], a.device, job["identity"])
                    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
                    meter = heads.WorkloadMeter(victim)
                first = x.unsqueeze(0).to(a.device).float()
                attacks = []
                for rho in a.rho_values:
                    attacks.append(audit_attack(a, victim, meter, actor, first, label, index, rho))
                    print(f"[mechanism] {cli.model} {position}/{len(split['val_ids'])} rho={rho} observed", flush=True)
                record = {"idx": index, "label": int(label), "input_sha256": checksum, "attacks": attacks}
                core.atomic_json(path, record)
            records.append(record)
            publish(out, records, a, cli.model, cli.expected_epoch)
            nm.frozen.verify_signature(job)
            print(f"[mechanism] saved {position}/{len(split['val_ids'])}; elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        check_validation(out, reference, a.rho_values)
        core.atomic_json(out / "done.json", {"manifest": manifest, "selected_validation_reproduced": True})
        print("[mechanism] Complete; saved validation matched: " + str(out), flush=True)
    finally:
        del actor, victim, meter, dataset
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
