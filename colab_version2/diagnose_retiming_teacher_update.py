"""Compare selector and adaptive teachers under the existing greedy move rules.

Use existing real samples/checkpoints; no parameter training. Default selector
mode has no victim backward. Optional teachers use BPTT, explicitly accounted for.
Run beside data.py, retiming.py, selector.py, and victim.py in Colab.
Diagnostic hooks and reductions add overhead: these runs are NOT timing results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron
from torch.utils.data import DataLoader, Subset

import retiming as rt
from data import NUM_CLASSES, add_common_args, check_common_args, make_dataset
from selector import load_selector
from victim import WorkloadMeter, build_victim, extract_state


def ratio(numerator, denominator):
    # A silent epsilon would hide silent layers. CSV writes NaN for undefined ratios.
    return float(numerator) / float(denominator) if denominator else math.nan


def tensor_sum(x):
    return float(x.detach().sum().item())


@torch.no_grad()
def diagnose_retiming(x0, rho, steps, score_fn, max_per_voxel=1, max_dt=4):
    """Instrument rt.retime itself. Batch size is intentionally one.

    A gross-minus-net gap does not identify individual event histories. It can
    contain within-plan cancellation, cross-step cancellation, and repeated moves.
    """
    if x0.shape[0] != 1:
        raise ValueError("diagnosis requires batch_size=1")
    rt.check_retiming(x0, x0)
    steps = max(int(steps), 1)
    total_budget = int(rt.budget(x0, rho)[0])
    events = tensor_sum(x0)
    rows = []
    gross = 0
    original_plan = rt.plan_greedy

    def observed_score(xc):
        s = len(rows)
        request = total_budget * (s + 1) // steps - total_budget * s // steps
        cap = xc[0].round().long()
        if max_per_voxel > 0:
            cap = cap.clamp(max=int(max_per_voxel))
        capacity = int(cap.sum().item())
        net = tensor_sum((x0 - xc).clamp_min(0))
        rows.append({
            "step": s + 1,
            "events": events,
            "requested": request,
            "occupied_sources": int((xc[0] > 0).sum().item()),
            "source_capacity": capacity,
            "capacity_limited": int(request > capacity),
            "selected": 0,
            "unspent": request,
            "selected_over_requested": ratio(0, request),
            "selected_over_capacity": ratio(0, capacity),
            "gross_cumulative": gross,
            "gross_fraction": ratio(gross, events),
            "net_step": 0.0,
            "net_cumulative": net,
            "rho_eff_after": ratio(net, max(events, 1.0)),
            "gross_minus_net": gross - net,
            "selected_positive_gain": 0,
            "selected_zero_gain": 0,
            "selected_negative_gain": 0,
            "predicted_utility": 0.0,
            "destination_max_inflow": 0,
            "destinations_with_multiple_inflow": 0,
        })
        score = score_fn(xc)
        if not bool(torch.isfinite(score).all()):
            raise ValueError("non-finite selector scores: cannot interpret source capacity")
        return score

    def observed_plan(x, score, k, max_per_voxel=0, dest_rank=0, max_dt=0):
        nonlocal gross
        plan = original_plan(x, score, k, max_per_voxel, dest_rank, max_dt)
        src, dst, amt = plan
        row = rows[-1]
        if int(k) != row["requested"]:
            raise AssertionError("unexpected retime plan schedule")
        selected = int(amt.sum().item())
        # With finite scores, rank zero and T >= 2, every occupied source has
        # an allowed destination under this script's max_dt settings.
        if selected != min(int(k), row["source_capacity"]):
            raise AssertionError("planner capacity differs from the diagnosed rule")
        after = rt.apply_plan(x, plan)
        rt.check_retiming(x.unsqueeze(0), after.unsqueeze(0))
        gross += selected
        net = tensor_sum((x0[0] - after).clamp_min(0))
        gain = score.reshape(-1)[dst].float() - score.reshape(-1)[src].float()
        _, dst_group = torch.unique(dst, return_inverse=True)
        incoming = torch.zeros(int(dst_group.max()) + 1 if dst_group.numel() else 0,
                               device=amt.device, dtype=amt.dtype)
        incoming.index_add_(0, dst_group, amt)
        row.update({
            "selected": selected,
            "unspent": int(k) - selected,
            "selected_over_requested": ratio(selected, k),
            "selected_over_capacity": ratio(selected, row["source_capacity"]),
            "gross_cumulative": gross,
            "gross_fraction": ratio(gross, events),
            "net_step": tensor_sum((x - after).clamp_min(0)),
            "net_cumulative": net,
            "rho_eff_after": ratio(net, max(events, 1.0)),
            "gross_minus_net": gross - net,
            "selected_positive_gain": int(amt[gain > 0].sum().item()),
            "selected_zero_gain": int(amt[gain == 0].sum().item()),
            "selected_negative_gain": int(amt[gain < 0].sum().item()),
            "predicted_utility": tensor_sum(gain * amt),
            "destination_max_inflow": int(incoming.max().item()) if incoming.numel() else 0,
            "destinations_with_multiple_inflow": int((incoming > 1).sum().item()),
        })
        return plan

    # Only a read-only observer is substituted; the original planner and retime
    # still make and apply every decision. Restored even if evaluation fails.
    with patch.object(rt, "plan_greedy", observed_plan):
        adv = rt.retime(x0, rho, "greedy", steps=steps, score_fn=observed_score,
                        max_per_voxel=max_per_voxel, max_dt=max_dt)
    rt.check_retiming(x0, adv)
    if len(rows) != steps or not math.isclose(
        rows[-1]["rho_eff_after"], float(rt.rho_eff(x0, adv)[0]), abs_tol=1e-6
    ):
        raise AssertionError("trace does not match final retiming")
    return adv, rows


class LayerProbe:
    """Keep scalar reductions only, never layer tensors or persistent hooks."""

    def __init__(self, victim):
        self.modules = [(name, mod) for name, mod in victim.named_modules()
                        if isinstance(mod, (neuron.LIFNode, nn.MaxPool2d,
                                            nn.AvgPool2d, nn.AdaptiveAvgPool2d))]

    @contextmanager
    def capture(self):
        rows, handles = [], []

        def hook(name):
            def record(mod, inputs, output):
                x = inputs[0]
                lif = isinstance(mod, neuron.LIFNode)
                rows.append({
                    "layer": name,
                    "kind": "lif" if lif else "pool",
                    "module": type(mod).__name__,
                    "input_sum": tensor_sum(x),
                    "output_sum": tensor_sum(output),
                    "input_nonzero": int(torch.count_nonzero(x).item()),
                    "output_nonzero": int(torch.count_nonzero(output).item()),
                    "input_shape": "x".join(map(str, x.shape)),
                    "output_shape": "x".join(map(str, output.shape)),
                })
            return record

        try:
            for name, mod in self.modules:
                handles.append(mod.register_forward_hook(hook(name)))
            yield rows
        finally:
            for handle in handles:
                handle.remove()


def checked_snapshot(logits, spikes, synops, layers):
    snap = {"pred": int(logits.argmax(1)[0]), "spikes": float(spikes[0].detach()),
            "synops": float(synops[0].detach()), "layers": layers}
    counted = sum(row["output_sum"] for row in layers if row["kind"] == "lif")
    if not math.isclose(counted, snap["spikes"], rel_tol=1e-6, abs_tol=1e-4):
        raise AssertionError("layer spike totals differ from WorkloadMeter")
    return snap


@torch.no_grad()
def snapshot(victim, meter, probe, x, features):
    with probe.capture() as layers:
        if features:
            state = extract_state(victim, meter, x)
            logits, spikes, synops = state["logits"], state["spikes"], state["synops"]
        else:
            state = None
            with meter.record():
                logits = victim(x)
            spikes, synops = meter.spikes, meter.synops
    return checked_snapshot(logits, spikes, synops, layers), state


def teacher_score(victim, meter, x, objective, probe=None):
    """One victim forward + one input BPTT. Does not train model parameters.

    A clean-normalization constant would rescale this single-sample gradient,
    not change greedy ranking. Optimize total actual meter spikes/SynOps here;
    report clean-relative ratios in the existing summaries.
    """
    if objective not in ("spikes", "synops"):
        raise ValueError("teacher objective must be spikes or synops")
    with torch.enable_grad():
        xv = x.detach().clone().requires_grad_(True)
        with (probe.capture() if probe is not None else nullcontext(None)) as layers:
            with meter.record():
                logits = victim(xv)
                spikes, synops = meter.spikes, meter.synops
                obj = (spikes if objective == "spikes" else synops).sum()
        snap = checked_snapshot(logits, spikes, synops, layers) if layers is not None else None
        gradient = torch.autograd.grad(obj, xv)[0].detach()
    return gradient, snap


@torch.no_grad()
def diagnose_sample(victim, meter, selector, probe, x, rho, steps, cap, max_dt, mode="selector"):
    snapshots = []

    def score_fn(xc):
        if mode == "selector":
            snap, state = snapshot(victim, meter, probe, xc, features=True)
            score = selector(xc, state["stem"], state["glob"], state.get("deep"))
        elif mode in ("teacher_synops", "teacher_spikes"):
            score, snap = teacher_score(victim, meter, xc, mode.removeprefix("teacher_"), probe)
        else:
            raise ValueError("unknown diagnostic mode: " + mode)
        snapshots.append(snap)
        return score

    adv, movements = diagnose_retiming(x, rho, steps, score_fn, cap, max_dt)
    final, _ = snapshot(victim, meter, probe, adv, features=False)
    snapshots.append(final)
    clean = snapshots[0]
    clean_layers = {row["layer"]: row for row in clean["layers"]}
    layer_rows = []
    for after_step, snap in enumerate(snapshots):
        for layer in snap["layers"]:
            base = clean_layers[layer["layer"]]
            layer_rows.append({
                "after_step": after_step, **layer,
                "clean_input_sum": base["input_sum"],
                "clean_output_sum": base["output_sum"],
                "input_delta": layer["input_sum"] - base["input_sum"],
                "output_delta": layer["output_sum"] - base["output_sum"],
                "input_ratio_clean": ratio(layer["input_sum"], base["input_sum"]),
                "output_ratio_clean": ratio(layer["output_sum"], base["output_sum"]),
            })
    for i, row in enumerate(movements):
        before, after = snapshots[i:i + 2]
        row.update({
            "spikes_after": after["spikes"],
            "synops_after": after["synops"],
            "spike_delta_step": after["spikes"] - before["spikes"],
            "synops_delta_step": after["synops"] - before["synops"],
            "spike_ratio_clean": ratio(after["spikes"], clean["spikes"]),
            "synops_ratio_clean": ratio(after["synops"], clean["synops"]),
        })
    sample = {
        "pred_clean": clean["pred"], "pred_adv": final["pred"],
        "keep": int(clean["pred"] == final["pred"]),
        "spikes_clean": clean["spikes"], "spikes_adv": final["spikes"],
        "synops_clean": clean["synops"], "synops_adv": final["synops"],
        "spike_ratio": ratio(final["spikes"], clean["spikes"]),
        "synops_ratio": ratio(final["synops"], clean["synops"]),
        "rho_eff": float(rt.rho_eff(x, adv)[0]),
        "requested_total": sum(row["requested"] for row in movements),
        "selected_total": sum(row["selected"] for row in movements),
        "unspent_total": sum(row["unspent"] for row in movements),
        "gross_fraction": movements[-1]["gross_fraction"],
        "gross_minus_net": movements[-1]["gross_minus_net"],
        "capacity_limited_steps": sum(row["capacity_limited"] for row in movements),
        "victim_backward": 0 if mode == "selector" else steps,
        "victim_forwards_attack": steps,
        "selector_forwards": steps if mode == "selector" else 0,
        "victim_forwards_final_measurement": 1,
    }
    return adv, movements, layer_rows, sample


class CSVLog:
    def __init__(self, path):
        self.file = path.open("x", newline="", encoding="utf-8-sig")
        self.writer = None

    def close(self):
        self.file.close()

    def append(self, rows):
        for row in rows:
            if self.writer is None:
                self.writer = csv.DictWriter(self.file, fieldnames=list(row))
                self.writer.writeheader()
            self.writer.writerow(row)
        self.file.flush()


def average(rows, field):
    values = [float(r[field]) for r in rows if math.isfinite(float(r[field]))]
    return sum(values) / len(values) if values else math.nan


def aggregate(rows, keys, fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, group in sorted(grouped.items()):
        out = dict(zip(keys, key))
        out["n"] = len(group)
        out.update({"mean_" + field: average(group, field) for field in fields})
        if "requested" in group[0]:
            out["selected_over_requested_agg"] = ratio(
                sum(r["selected"] for r in group), sum(r["requested"] for r in group))
        if "spikes_clean" in group[0]:
            out["spike_ratio_agg"] = ratio(sum(r["spikes_adv"] for r in group),
                                           sum(r["spikes_clean"] for r in group))
            out["synops_ratio_agg"] = ratio(sum(r["synops_adv"] for r in group),
                                            sum(r["synops_clean"] for r in group))
        result.append(out)
    return result


def save_csv(path, rows):
    log = CSVLog(path)
    try:
        log.append(rows)
    finally:
        log.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.set_defaults(dataset="DVS128Gesture", workers=0)
    p.add_argument("--selector", default="", help="required when modes includes selector")
    p.add_argument("--modes", default="selector",
                   help="comma list: selector,teacher_synops,teacher_spikes; teachers use BPTT")
    p.add_argument("--rhos", default="0.1,0.2,0.3")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--max_dt", type=int, default=4)
    p.add_argument("--max_per_voxel", type=int, default=1)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--split", choices=("train", "test"), default="test")
    p.add_argument("--n", type=int, default=264)
    p.add_argument("--out_dir", required=True, help="new directory; never overwrite a prior run")
    p.add_argument("--check_equivalence", action="store_true",
                   help="first sample at each rho: rerun original attack and assert identical input")
    a = p.parse_args()
    modes = [v.strip() for v in a.modes.split(",")]
    allowed_modes = {"selector", "teacher_synops", "teacher_spikes"}
    if not modes or len(set(modes)) != len(modes) or any(v not in allowed_modes for v in modes):
        p.error("modes must be distinct values from selector,teacher_synops,teacher_spikes")
    if "selector" in modes and not a.selector:
        p.error("--selector is required for selector mode")
    if a.dataset == "synthetic":
        p.error("use your existing real dataset, not synthetic samples")
    if a.n < 1 or a.steps < 1 or a.max_dt < 0 or a.max_per_voxel < 0:
        p.error("n/steps must be positive; max_dt/cap must be nonnegative")
    try:
        rhos = [float(v.strip()) for v in a.rhos.split(",")]
    except ValueError:
        p.error("rhos must be comma-separated numbers")
    if not rhos or any(not math.isfinite(v) or v < 0 or v > 1 for v in rhos) or len(set(rhos)) != len(rhos):
        p.error("rhos must be distinct finite values between zero and one")
    check_common_args(a)
    torch.manual_seed(a.seed)
    victim = build_victim(a.checkpoint, NUM_CLASSES[a.dataset], a.device, alpha=a.alpha)
    selector = load_selector(a.selector, a.device) if "selector" in modes else None
    if selector is not None and int(selector.meta.get("T", a.T)) != a.T:
        raise SystemExit("selector T differs from checkpoint T")
    meter, probe = WorkloadMeter(victim), LayerProbe(victim)
    dataset = make_dataset(a, train=a.split == "train")
    indices = list(range(min(a.n, len(dataset))))
    if not indices:
        raise SystemExit("empty dataset split")
    loader = DataLoader(Subset(dataset, indices), batch_size=1, num_workers=a.workers)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=False)
    sources = ["diagnose_retiming.py", "data.py", "retiming.py", "victim.py", "selector.py",
               "lif_resnet18.py", "lif_vggsnn.py", "lif_simplenet.py"]
    meta = {
        "args": vars(a), "dataset_indices": indices,
        "arch": victim.net.arch_name,
        "input_scale": getattr(victim.net, "input_scale", 1.0),
        "input_norm": getattr(victim.net, "input_norm", None),
        "observed_modules": {name: type(mod).__name__ for name, mod in probe.modules},
        "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in sources},
        "notes": [
            "Original retime and plan_greedy apply all plans; no acceptance/rejection added.",
            "Current source-voxel cap and per-step current-time max_dt are retained, not corrected original-event constraints.",
            "Teachers are adaptive local gradient references, not proven optimal upper bounds.",
            "Net movement is a histogram difference, not unique moved event identities.",
            "Gain means selector scores or teacher surrogate first-order scores, not measured workload changes.",
            "Pooling input/output sums are signal sums; fractional pool outputs are not spike counts.",
            "Selector has no victim backward; teacher modes each use one input BPTT per step. No parameter training.",
            "Fanout setup also uses the existing meter's geometric autograd calculation, separate from victim BPTT.",
            "Diagnostic overhead is not attack latency. Final measurement adds one victim forward.",
            "Equivalence checks repeat each mode on the first sample per rho, with its forwards and teacher BPTT accounted separately.",
            "NaN means an undefined ratio with a zero denominator; inspect absolute deltas instead.",
        ],
    }
    (out / "run.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("arch={} input_scale={} output={}".format(meta["arch"], meta["input_scale"], out), flush=True)
    all_steps, all_layers, all_samples = [], [], []
    with ExitStack() as stack:
        logs = {}
        for name in ("steps", "layers", "samples"):
            logs[name] = CSVLog(out / (name + ".csv"))
            stack.callback(logs[name].close)
        for i, (x, y) in enumerate(loader):
            x, label = x.to(a.device), int(y[0])
            for rho in rhos:
                for mode in modes:
                    adv, movements, layers, sample = diagnose_sample(
                        victim, meter, selector, probe, x, rho, a.steps, a.max_per_voxel, a.max_dt, mode)
                    checked = bool(a.check_equivalence and i == 0)
                    if checked:
                        if mode == "selector":
                            from attack_eval import selector_score_fn
                            reference_score = selector_score_fn(victim, meter, selector)
                        else:
                            reference_score = lambda xc: teacher_score(
                                victim, meter, xc, mode.removeprefix("teacher_"))[0]
                        with torch.no_grad():
                            reference = rt.retime(x, rho, "greedy", steps=a.steps,
                                                 score_fn=reference_score,
                                                 max_per_voxel=a.max_per_voxel, max_dt=a.max_dt)
                        if not torch.equal(adv, reference):
                            raise AssertionError("diagnostic changed reference output for " + mode)
                    tags = {"idx": indices[i], "mode": mode, "rho": rho, "label": label}
                    movements = [{**tags, **r} for r in movements]
                    layers = [{**tags, **r} for r in layers]
                    sample.update({"clean_ok": int(sample["pred_clean"] == label),
                                   "adv_ok": int(sample["pred_adv"] == label),
                                   "equivalence_checked": int(checked),
                                   "equivalence_extra_victim_forwards": a.steps if checked else 0,
                                   "equivalence_extra_selector_forwards": a.steps if checked and mode == "selector" else 0,
                                   "equivalence_extra_victim_backward": a.steps if checked and mode != "selector" else 0})
                    sample = {**tags, **sample}
                    logs["steps"].append(movements)
                    logs["layers"].append(layers)
                    logs["samples"].append([sample])
                    all_steps.extend(movements)
                    all_layers.extend(layers)
                    all_samples.append(sample)
            print("completed sample {}/{}".format(i + 1, len(indices)), flush=True)
    save_csv(out / "step_summary.csv", aggregate(
        all_steps, ("mode", "rho", "step"), ("requested", "occupied_sources", "source_capacity",
        "selected", "unspent", "capacity_limited", "gross_fraction", "rho_eff_after",
        "gross_minus_net", "selected_negative_gain", "spike_ratio_clean", "synops_ratio_clean")))
    save_csv(out / "layer_summary.csv", aggregate(
        all_layers, ("mode", "rho", "after_step", "kind", "layer", "module"),
        ("clean_input_sum", "clean_output_sum", "input_sum", "output_sum", "input_delta",
         "output_delta", "input_ratio_clean", "output_ratio_clean")))
    save_csv(out / "summary.csv", aggregate(
        all_samples, ("mode", "rho"), ("clean_ok", "adv_ok", "keep", "spike_ratio", "synops_ratio",
        "rho_eff", "gross_fraction", "requested_total", "selected_total", "unspent_total",
        "capacity_limited_steps", "gross_minus_net", "victim_backward", "victim_forwards_attack",
        "selector_forwards", "victim_forwards_final_measurement")))
    print("Saved steps/layers/samples and summaries. No training performed.", flush=True)


if __name__ == "__main__":
    main()
