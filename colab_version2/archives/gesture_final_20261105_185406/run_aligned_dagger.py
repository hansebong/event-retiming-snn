"""A separate, resumable DAgger retraining experiment for Gesture VGG/SimpleNet.

Experimental constraints: native resized count frames, source cap configurable,
current-time max_dt per step; no destination-inflow cap or original-event tracking.
This is not the originally described destination-cap threat model. Victim models
and preprocessing are unchanged. Fit never uses the test split. Evaluate runs a
frozen selector with zero victim BPTT. Teacher collection uses input BPTT.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

import retiming as rt
from data import NUM_CLASSES, add_common_args, check_common_args, make_dataset
from selector import TinySelector, load_selector, masked_mse, normalize_target, site_mask
from victim import WorkloadMeter, build_victim, extract_state

VERSION = "aligned-dagger-v1"
MODEL_DIRS = {"vgg": "spiking_vggsnn", "simple": "simplenet"}
CONTEXT = ("rho", "step_progress", "scheduled_remaining_fraction")


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def atomic_save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def write_csv(path, rows):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as file:
        if rows:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    os.replace(tmp, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_mean(values):
    values = [float(v) for v in values if math.isfinite(float(v))]
    if not values:
        raise ValueError("no finite workload ratios: inspect clean workload counts")
    return sum(values) / len(values)


def relative(value, clean):
    return float(value) / float(clean) if clean else math.nan


def schedule(x, rho, step, steps):
    """Same chunk schedule as rt.retime; explicitly expose the planned budget."""
    total = int(rt.budget(x, rho)[0])
    prior = total * step // steps
    k = total * (step + 1) // steps - prior
    context = [float(rho), step / float(steps),
               (total - prior) / max(float(x.sum()), 1.0)]
    return k, context


def conditioned_glob(glob, context):
    context = torch.as_tensor(context, dtype=glob.dtype, device=glob.device)
    if context.ndim == 1:
        context = context.unsqueeze(0)
    if context.shape != (glob.shape[0], len(CONTEXT)):
        raise ValueError("invalid budget context shape")
    return torch.cat([glob, context.unsqueeze(-1).expand(-1, -1, glob.shape[-1])], 1)


def teacher_gradient(victim, meter, x, objective):
    if objective not in ("synops", "spikes"):
        raise ValueError("unknown teacher objective")
    with torch.enable_grad():
        xv = x.detach().clone().requires_grad_(True)
        with meter.record():
            victim(xv)
            objective_value = (meter.synops if objective == "synops" else meter.spikes).sum()
        gradient = torch.autograd.grad(objective_value, xv)[0].detach()
    if not bool(torch.isfinite(gradient).all()):
        raise ValueError("non-finite teacher gradient")
    return gradient


def save_student(path, model, protocol, epoch, score):
    atomic_save(path, {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "n_glob": model.n_glob, "hidden": model.hidden,
        "n_deep": model.n_deep, "wide_time": model.wide_time,
        "T": protocol["T"], "protocol": protocol,
        "context_channels": list(CONTEXT), "requires_aligned_runner": True,
        "epoch": epoch, "val_score": score,
    })


def load_student(path, device, protocol):
    model = load_selector(str(path), device)
    if model.meta.get("protocol") != protocol or model.meta.get("context_channels") != list(CONTEXT):
        raise ValueError("student protocol mismatch; do not mix old or differently configured selectors")
    return model


@torch.no_grad()
def collect(a, victim, meter, ds, ids, directory, protocol, student=None):
    """Record every pre-action prefix. DAgger acts with student, labels with teacher."""
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / "done.json"
    if done.exists():
        return
    for position, index in enumerate(ids):
        x, label = ds[index]
        x = x.unsqueeze(0).to(a.device).float()
        rt.check_retiming(x, x)
        rho = a.rho_values[position % len(a.rho_values)]
        first = x.clone()
        for step in range(a.steps):
            path = directory / f"sample{index:05d}_step{step}.pt"
            # Stored post-action input permits exact prefix resumption with no
            # re-running decisions or gradients for already complete records.
            if path.exists():
                existing = torch.load(path, map_location="cpu", weights_only=False)
                if existing["protocol"] != protocol or existing["rho"] != rho:
                    raise ValueError("incompatible collection record: " + str(path))
                x = existing["x_after"].unsqueeze(0).to(a.device).float()
                continue
            state = extract_state(victim, meter, x)
            gradient = teacher_gradient(victim, meter, x, a.objective)
            # Empty sites never supply events and retiming never changes site.
            # Mask them before half storage so irrelevant gradients cannot overflow.
            target = normalize_target(gradient, x) * site_mask(x)
            k, context = schedule(first, rho, step, a.steps)
            if student is None:
                score = gradient
            else:
                score = student(x, state["stem"], conditioned_glob(state["glob"], context), state["deep"])
            plan = rt.plan_greedy(x[0], score[0], k, a.source_cap, max_dt=a.max_dt)
            after = rt.apply_plan(x[0], plan).unsqueeze(0)
            rt.check_retiming(first, after)
            if float(torch.maximum(x.max(), after.max())) > 2**31 - 1:
                raise ValueError("event count exceeds int32")
            record = {
                "x": x[0].to(torch.int32).cpu(),
                "x_after": after[0].to(torch.int32).cpu(),
                "stem": state["stem"][0].half().cpu(),
                "glob": state["glob"][0].float().cpu(),
                "deep": state["deep"][0].half().cpu(),
                "target": target[0].half().cpu(),
                "context": torch.tensor(context), "k": k,
                "idx": index, "label": int(label), "rho": rho, "step": step,
                "protocol": protocol,
            }
            for key in ("stem", "glob", "deep", "target"):
                if not bool(torch.isfinite(record[key]).all()):
                    raise ValueError("non-finite stored feature: " + key)
            atomic_save(path, record)
            x = after
        print(f"{directory.name}: image {position + 1}/{len(ids)}", flush=True)
    atomic_json(done, {"images": len(ids), "records": len(ids) * a.steps, "protocol": protocol})


class Records(Dataset):
    def __init__(self, directories, protocol):
        self.paths = []
        for directory in directories:
            done = Path(directory) / "done.json"
            if not done.exists():
                raise ValueError("collection is incomplete: " + str(directory))
            info = json.loads(done.read_text(encoding="utf-8"))
            if info["protocol"] != protocol:
                raise ValueError("collection protocol mismatch")
            paths = sorted(Path(directory).glob("sample*_step*.pt"))
            if len(paths) != info["records"]:
                raise ValueError("collection record count mismatch")
            self.paths.extend(paths)
        if not self.paths:
            raise ValueError("empty training records")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        blob = torch.load(self.paths[index], map_location="cpu", weights_only=False)
        return {key: blob[key] for key in ("x", "stem", "glob", "deep", "target", "context", "k")}


def plan_loss(pred, target, x, ks, a):
    # Normalize each SPO+ plan loss by selected move count, so images with many
    # events and larger rho do not dominate solely by their event totals.
    loss = pred.new_zeros(())
    for b, k in enumerate(ks.tolist()):
        optimal = rt.plan_greedy(x[b], target[b], k, a.source_cap, max_dt=a.max_dt)
        reflected = rt.plan_greedy(x[b], (2 * pred[b] - target[b]).detach(), k,
                                   a.source_cap, max_dt=a.max_dt)
        w0 = rt.plan_vector(optimal, x[b]).detach()
        w1 = rt.plan_vector(reflected, x[b]).detach()
        loss = loss + (((2 * pred[b] - target[b]) * w1).sum()
                       - 2 * (pred[b] * w0).sum() + (target[b] * w0).sum()) / max(int(k), 1)
    return loss / max(len(ks), 1) + a.mse_weight * masked_mse(pred, target, x)


@torch.no_grad()
def attack_sample(a, victim, meter, student, x, label, index, rho):
    """Only this path is used for validation/evaluation; never calls teacher BPTT."""
    first = x.clone()
    clean = None
    calls = 0

    def score_fn(current):
        nonlocal calls, clean
        state = extract_state(victim, meter, current)
        if clean is None:
            clean = (int(state["logits"].argmax(1)[0]), float(state["spikes"][0]), float(state["synops"][0]))
        _, context = schedule(first, rho, calls, a.steps)
        calls += 1
        return student(current, state["stem"], conditioned_glob(state["glob"], context), state["deep"])

    adv = rt.retime(x, rho, "greedy", steps=a.steps, score_fn=score_fn,
                    max_per_voxel=a.source_cap, max_dt=a.max_dt)
    rt.check_retiming(first, adv)
    with meter.record():
        logits = victim(adv)
    if calls != a.steps:
        raise AssertionError("unexpected selector call count")
    pred, spikes, synops = int(logits.argmax(1)[0]), float(meter.spikes[0]), float(meter.synops[0])
    return {
        "idx": index, "rho": rho, "label": int(label),
        "clean_ok": int(clean[0] == int(label)), "adv_ok": int(pred == int(label)),
        "keep": int(pred == clean[0]),
        "spikes_clean": clean[1], "spikes_adv": spikes,
        "synops_clean": clean[2], "synops_adv": synops,
        "spike_ratio": relative(spikes, clean[1]), "synops_ratio": relative(synops, clean[2]),
        "rho_eff": float(rt.rho_eff(first, adv)[0]),
        "victim_backward": 0, "selector_forwards": calls,
        "victim_forwards_attack": calls, "victim_forwards_final_measurement": 1,
    }


def summarize(rows, rhos):
    result = []
    for rho in rhos:
        group = [row for row in rows if row["rho"] == rho]
        out = {"rho": rho, "n": len(group)}
        for key in ("clean_ok", "adv_ok", "keep", "spike_ratio", "synops_ratio", "rho_eff"):
            out["mean_" + key] = finite_mean(row[key] for row in group)
        out["spike_ratio_agg"] = relative(sum(r["spikes_adv"] for r in group), sum(r["spikes_clean"] for r in group))
        out["synops_ratio_agg"] = relative(sum(r["synops_adv"] for r in group), sum(r["synops_clean"] for r in group))
        result.append(out)
    return result


@torch.no_grad()
def evaluate(a, victim, meter, student, ds, ids):
    student.eval()
    rows = []
    for index in ids:
        x, label = ds[index]
        x = x.unsqueeze(0).to(a.device).float()
        for rho in a.rho_values:
            rows.append(attack_sample(a, victim, meter, student, x, label, index, rho))
    return rows, summarize(rows, a.rho_values)


def validation_score(summary):
    values = [row["mean_spike_ratio"] for row in summary]
    if not all(math.isfinite(v) for v in values):
        raise ValueError("invalid validation spike ratios")
    drop = sum(max(0., left - right) for left, right in zip(values, values[1:])) / max(len(values) - 1, 1)
    # This rewards average measured spike increase and penalizes decreases as rho
    # grows. Flat curves receive no penalty; strict monotonicity is not guaranteed.
    return sum(values) / len(values) - drop, drop


def train(a, victim, meter, ds, val_ids, directories, output, protocol, initialize=None):
    output.mkdir(parents=True, exist_ok=True)
    if (output / "done.json").exists():
        return output / "best.pt"
    records = Records(directories, protocol)
    example = records[0]
    torch.manual_seed(a.seed)
    model = TinySelector(example["glob"].shape[0] + len(CONTEXT), hidden=a.hidden,
                         n_deep=example["deep"].shape[0], wide_time=True).to(a.device)
    if initialize is not None:
        model.load_state_dict(load_student(initialize, a.device, protocol).state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    first_epoch, best, log = 1, -math.inf, []
    last = output / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location=a.device, weights_only=False)
        if saved["protocol"] != protocol:
            raise ValueError("training resume protocol mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        first_epoch, best, log = saved["epoch"] + 1, saved["best"], saved["log"]
    elif initialize is not None:
        # Keep the base policy as a candidate: a DAgger round is not assumed to
        # improve actual validation behavior simply because its loss decreases.
        _, summary = evaluate(a, victim, meter, model, ds, val_ids)
        best, drop = validation_score(summary)
        for row in summary:
            log.append({"epoch": 0, "selection_score": best, "monotonic_drop": drop, **row})
        save_student(output / "best.pt", model, protocol, 0, best)
        write_csv(output / "validation.csv", log)
    for epoch in range(first_epoch, a.epochs + 1):
        model.train()
        loader = DataLoader(records, batch_size=a.batch_size, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(a.seed + epoch))
        losses = []
        for batch in loader:
            x, stem, glob, deep, target = [batch[key].to(a.device).float()
                                         for key in ("x", "stem", "glob", "deep", "target")]
            glob = conditioned_glob(glob, batch["context"].to(a.device))
            pred = model(x, stem, glob, deep)
            loss = plan_loss(pred, target, x, batch["k"], a)
            if not bool(torch.isfinite(loss)):
                raise ValueError("non-finite selector loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        print(f"{output.name}: epoch {epoch}/{a.epochs} loss={finite_mean(losses):.6f}", flush=True)
        if epoch == 1 or epoch % a.val_every == 0 or epoch == a.epochs:
            _, summary = evaluate(a, victim, meter, model, ds, val_ids)
            score, drop = validation_score(summary)
            for row in summary:
                log.append({"epoch": epoch, "selection_score": score, "monotonic_drop": drop, **row})
            write_csv(output / "validation.csv", log)
            print(f"validation score={score:.6f} measured_drop={drop:.6f}", flush=True)
            if score > best:
                best = score
                save_student(output / "best.pt", model, protocol, epoch, score)
        atomic_save(last, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "epoch": epoch,
                           "best": best, "log": log, "protocol": protocol})
    if not (output / "best.pt").exists():
        raise ValueError("training ended without a validated checkpoint")
    atomic_json(output / "done.json", {"protocol": protocol, "best": best})
    return output / "best.pt"


def protocol_for(a, checkpoint):
    fields = ("dataset", "T", "seed", "rho_values", "steps", "max_dt", "source_cap", "objective",
              "n_collect", "n_dagger", "n_val", "epochs", "val_every", "batch_size", "hidden", "lr", "mse_weight")
    source_files = [Path(__file__).name, "data.py", "victim.py", "selector.py", "retiming.py",
                    "lif_resnet18.py", "lif_vggsnn.py", "lif_simplenet.py"]
    return {"version": VERSION, **{key: getattr(a, key) for key in fields},
            "checkpoint_sha256": sha(checkpoint), "context_channels": list(CONTEXT),
            "source_sha256": {name: sha(Path(__file__).with_name(name)) for name in source_files},
            "constraints": "native resized counts; source cap; current-time per-step max_dt; destination inflow unbounded"}


def run_model(a, name):
    checkpoint = Path(a.checkpoint_root) / MODEL_DIRS[name] / "checkpoint_max.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    a = copy.deepcopy(a)
    a.checkpoint = str(checkpoint)
    check_common_args(a)
    protocol = protocol_for(a, checkpoint)
    out = Path(a.out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "protocol.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("output contains a different protocol; choose a new out_root")
    elif a.stage == "evaluate":
        raise ValueError("no fitted protocol in output directory")
    else:
        atomic_json(config_path, protocol)
    torch.manual_seed(a.seed)
    victim = build_victim(a.checkpoint, NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = WorkloadMeter(victim)
    if a.stage == "evaluate":
        student = load_student(out / "dagger" / "best.pt", a.device, protocol)
        test_ds = make_dataset(a, train=False)
        test_out = out / "test"
        test_out.mkdir(exist_ok=False)
        rows, summary = evaluate(a, victim, meter, student, test_ds, range(min(a.n_test, len(test_ds))))
        write_csv(test_out / "samples.csv", rows)
        write_csv(test_out / "summary.csv", summary)
        atomic_json(test_out / "run.json", {"protocol": protocol, "n_test": a.n_test,
                                            "victim_backward": 0, "checkpoint": str(out / "dagger" / "best.pt")})
        return
    ds = make_dataset(a, train=True)
    if a.n_val + a.n_collect > len(ds):
        raise ValueError("not enough training images for disjoint train/validation sets")
    permutation = torch.randperm(len(ds), generator=torch.Generator().manual_seed(a.seed)).tolist()
    val_ids = permutation[:a.n_val]
    train_ids = permutation[a.n_val:a.n_val + a.n_collect]
    split = {"dataset_length": len(ds), "train_ids": train_ids,
             "dagger_ids": train_ids[:a.n_dagger], "val_ids": val_ids}
    split_path = out / "split.json"
    if split_path.exists() and json.loads(split_path.read_text(encoding="utf-8")) != split:
        raise ValueError("dataset split changed")
    atomic_json(split_path, split)
    collect(a, victim, meter, ds, train_ids, out / "oracle", protocol)
    base = train(a, victim, meter, ds, val_ids, [out / "oracle"], out / "base", protocol)
    student = load_student(base, a.device, protocol)
    collect(a, victim, meter, ds, train_ids[:a.n_dagger], out / "visited", protocol, student)
    train(a, victim, meter, ds, val_ids, [out / "oracle", out / "visited"],
          out / "dagger", protocol, initialize=base)
    print(f"{name}: fit complete. Frozen selector: {out / 'dagger' / 'best.pt'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.set_defaults(dataset="DVS128Gesture", workers=0)
    p.add_argument("--checkpoint_root", required=True, help="dvsgesture directory containing model subdirectories")
    p.add_argument("--out_root", required=True, help="separate experimental output, preferably persistent Drive")
    p.add_argument("--models", default="vgg,simple")
    p.add_argument("--stage", choices=("fit", "evaluate"), default="fit")
    p.add_argument("--rhos", default="0.1,0.2,0.3")
    p.add_argument("--source_cap", type=int, required=True,
                   help="EXPERIMENT: 0 removes outgoing cap; no destination inflow cap is implemented")
    p.add_argument("--max_dt", type=int, default=4)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--objective", choices=("synops", "spikes"), default="synops")
    p.add_argument("--n_collect", type=int, default=400)
    p.add_argument("--n_dagger", type=int, default=200)
    p.add_argument("--n_val", type=int, default=16)
    p.add_argument("--n_test", type=int, default=264)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--val_every", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--hidden", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--mse_weight", type=float, default=0.1)
    a = p.parse_args()
    if a.dataset != "DVS128Gesture":
        p.error("this experiment is scoped to DVS128Gesture")
    models = [v.strip() for v in a.models.split(",")]
    if not models or len(set(models)) != len(models) or any(v not in MODEL_DIRS for v in models):
        p.error("models must be distinct values from vgg,simple")
    try:
        a.rho_values = [float(v) for v in a.rhos.split(",")]
    except ValueError:
        p.error("invalid rhos")
    if not a.rho_values or a.rho_values != sorted(set(a.rho_values)) or any(
            not math.isfinite(v) or not 0 < v <= 1 for v in a.rho_values):
        p.error("rhos must be distinct increasing finite values in (0,1]")
    if min(a.steps, a.n_collect, a.n_dagger, a.n_val, a.n_test, a.epochs,
           a.val_every, a.batch_size, a.hidden) < 1 or a.n_dagger > a.n_collect:
        p.error("counts must be positive and n_dagger <= n_collect")
    if (a.source_cap < 0 or a.max_dt < 0 or not math.isfinite(a.lr) or a.lr <= 0
            or not math.isfinite(a.mse_weight) or a.mse_weight < 0):
        p.error("cap/max_dt/mse_weight must be nonnegative and lr positive")
    print("EXPERIMENTAL source cap={}, destination inflow unbounded; current-time per-step max_dt={}".format(
        a.source_cap, a.max_dt), flush=True)
    for name in models:
        run_model(a, name)


if __name__ == "__main__":
    main()
