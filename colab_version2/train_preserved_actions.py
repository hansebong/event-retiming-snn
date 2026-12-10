"""Action-aligned refinement with frozen-guide retention; original deployment.

Reuse completed batch-corrected TRAIN records. Replace absolute source BCE,
destination CE and normalized gradient MSE with mismatch-only ranking losses
and reference-output retention. Exact matching guide actions at reference
outputs have zero loss/gradient. Do not infer a guarantee of preserving all
actions during shared-network training or of improved victim workloads.

Fit 3 epochs on saved records. Only if validation selects a new actor, collect
fresh TRAIN DAgger states and fit 2 further epochs. No test access. Same loss,
teacher, architecture, constraints and runtime for all model profiles.
"""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import random
import sys
from unittest.mock import patch

if __name__ == "__main__":
    print("[preserved actions] Reusing saved TRAIN labels; unchanged attack runtime.", flush=True)

import audit_batch_imitation as audit
import torch.nn.functional as F

repair, parent, nm, core, torch, heads, fit = (audit.repair, audit.parent, audit.nm, audit.core,
                                            audit.torch, audit.heads, audit.fit)
VERSION = "mismatch-ranking-guide-retention-v1"


def prepare_runtime_transfer(cli):
    """Validate source artifacts against their recorded environment, then measure locally."""
    bridge = parent.bridge
    source = nm.read_json(Path(cli.experiment_root) / "experiment.json")
    saved_runtime = source["measured_baseline_continuation"]["runtime"]
    prepare_clean, baseline_inputs = nm.prepare, bridge.baseline_inputs
    current_runtime = {}

    def clean_source_identity(args):
        *inputs, signature = prepare_clean(args)
        current_runtime["torch_version"] = signature["torch_version"]
        return (*inputs, {**signature, "torch_version": source["torch_version"]})

    def measured_source_identity(args):
        with patch.object(nm, "prepare", clean_source_identity):
            *inputs, policy = baseline_inputs(args)
        current_runtime.update(policy["runtime"])
        source_runtime = dict(policy["runtime"])
        for key in ("gpu_name", "cuda_version", "cudnn_version"):
            source_runtime[key] = saved_runtime[key]
        return (*inputs, {**policy, "runtime": source_runtime})

    # The stored identities identify the reused artifacts. All new forwards,
    # validation and DAgger collection use the real current runtime.
    with patch.object(bridge, "baseline_inputs", measured_source_identity):
        prepared = parent.prepare(cli)
    return prepared, {
        "source": {"torch_version": source["torch_version"], **saved_runtime},
        "current": {**current_runtime, "python_version": sys.version.split()[0],
                    "spikingjelly_version": nm.package_version("spikingjelly"),
                    "tonic_version": nm.package_version("tonic")},
    }


def action_loss(outputs, entry, a, margin_fraction=.05, retention_weight=.1, guide_weight=1.):
    q, residual = outputs
    record = entry["record"]
    x = record["x"].unsqueeze(0).to(q.device).float()
    fit.validate_plan(x[0], record["plan"], record["k"], a.max_dt)
    tq = entry["reference_q"].to(q.device).float()
    tr = entry["reference_r"].to(q.device).float()
    src, dst, amount = [v.to(q.device).long() for v in record["plan"]]
    td, priority = heads.destination_and_priority(q[0], residual[0], a.max_dt)
    _, ref_priority = heads.destination_and_priority(tq[0], tr[0], a.max_dt)
    available = x[0].flatten() > 0
    zero = q.sum()*0 + residual.sum()*0
    with torch.no_grad():
        predicted = heads.actor_plan(x[0], q[0], residual[0], record["k"], a.max_dt)
        ps, _, pa = predicted
        target_mass = torch.zeros(x[0].numel(), device=q.device)
        chosen_mass = torch.zeros_like(target_mass)
        target_mass[src] = amount.float()
        chosen_mass[ps] = pa.float()
        missing = (target_mass-chosen_mass).clamp_min(0)
        excessive = (chosen_mass-target_mass).clamp_min(0)
    # Compare under-selected teacher sources with over-selected student sources.
    # The sets are disjoint, including when a cap>1 source is partially filled.
    source_loss = zero
    if bool((missing > 0).any()):
        if not bool((excessive > 0).any()):
            raise AssertionError("equal full quotas must balance missing/excess source units")
        p = priority.flatten()
        lo, hi = missing > 0, excessive > 0
        scale = ref_priority.flatten()[available].std(unbiased=False).detach().clamp_min(1e-3)
        margin = margin_fraction*scale
        left = (F.relu(p[hi].max()-p[lo]+margin)*missing[lo]).sum()/missing.sum()
        right = (F.relu(p[hi]-p[lo].min()+margin)*excessive[hi]).sum()/excessive.sum()
        source_loss = (left+right)/2
    destination_loss = zero
    if src.numel():
        length, sites = x.shape[1], x[0, 0].numel()
        source_t, site, target_t = src//sites, src%sites, dst//sites
        wrong = td.flatten()[src] != target_t
        if bool(wrong.any()):
            logits = q[0].reshape(length, -1)[:, site].transpose(0, 1)
            times = torch.arange(length, device=q.device)[None]
            allowed = (times-source_t[:, None]).abs() > 0
            if a.max_dt > 0:
                allowed &= (times-source_t[:, None]).abs() <= a.max_dt
            allowed &= times != target_t[:, None]
            other = logits.masked_fill(~allowed, float("-inf")).max(1).values
            desired = logits.gather(1, target_t[:, None]).squeeze(1)
            active = (x.sum(1, keepdim=True) > 0).expand_as(tq)
            centered_ref = tq-tq.mean(1, keepdim=True)
            margin = margin_fraction*centered_ref[active].std(unbiased=False).detach().clamp_min(1e-3)
            w = amount.float()*wrong
            destination_loss = (F.relu(other-desired+margin)*w).sum()/w.sum().clamp_min(1)
    active = (x.sum(1, keepdim=True) > 0).expand_as(q)
    source_active = x > 0
    centered_q, centered_ref = q-q.mean(1, keepdim=True), tq-tq.mean(1, keepdim=True)
    retain_q = ((centered_q-centered_ref)[active].square().mean()
                / centered_ref[active].square().mean().detach().clamp_min(1.)) if bool(active.any()) else zero
    retain_r = ((residual-tr)[source_active].square().mean()
                / tr[source_active].square().mean().detach().clamp_min(1.)) if bool(source_active.any()) else zero
    retention = retain_q+retain_r
    weight = guide_weight if record["field"] == "guide_actor" else retention_weight
    total = source_loss+destination_loss+weight*retention
    return total, {"source_ranking_loss": float(source_loss.detach()),
                   "destination_ranking_loss": float(destination_loss.detach()),
                   "reference_retention_loss": float(retention.detach()), "total_loss": float(total.detach()),
                   "move_overlap": heads.move_overlap((src, dst, amount), predicted, x[0])}


def source_inputs(prepared, source_root):
    args, _, _, _, _, signature = prepared
    _, job, _, provenance = repair.previous.pilot_job(prepared)
    identity, done = nm.read_json(source_root / "identity.json"), nm.read_json(source_root / "done.json")
    if (identity != done["identity"] or identity["format"] != repair.VERSION or identity["experiment"] != signature
            or identity["parent_selected"] != job["signature"] or identity["parent_provenance"] != provenance
            or identity["source_sha256"] != core.sha(repair.__file__) or done["best_sha256"] != core.sha(source_root / "best.pt")):
        raise ValueError("saved teacher/guide provenance differs")
    for module in (repair.previous, fit, core, heads, fit.teacher):
        if identity["helpers_sha256"][Path(module.__file__).name] != core.sha(module.__file__):
            raise ValueError("saved teacher helper changed")
    inventory = []
    for directory, ids in (("teacher_paths", identity["teacher_ids"]),
                           ("student_visited", identity["dagger_ids"] if done["trained"] else [])):
        for index in ids:
            path = source_root / directory / f"sample{index:05d}.pt"
            inventory.append({"path": str(path), "sha256": core.sha(path), "idx": index,
                              "guide": "parent" if directory == "teacher_paths" else "rollout"})
    return job, identity, done, inventory


@torch.no_grad()
def cache_entries(paths, reference, a, expected_identity):
    entries = []
    reference.eval()
    for path in paths:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if blob["identity"] != expected_identity or blob["idx"] in expected_identity["val_ids"]:
            raise ValueError("record is not from the frozen TRAIN aggregate")
        for record in blob["records"]:
            q, r = reference(*fit.inputs(record, a.device))
            entries.append({"record": record, "reference_q": q.cpu().float(), "reference_r": r.cpu().float()})
    return entries


def blob_for(actor, state, identity, epoch, score):
    return {**repair.blob_for(actor, state, identity, epoch, score), "training_variant": VERSION}


@torch.no_grad()
def imitation_report(actor, entries, a, epoch):
    actor.eval()
    groups = {}
    for entry in entries:
        record = entry["record"]
        q, r = actor(*fit.inputs(record, a.device))
        x = record["x"].to(a.device).float()
        label = tuple(v.to(a.device).long() for v in record["plan"])
        predicted = heads.actor_plan(x, q[0], r[0], record["k"], a.max_dt)
        reference = heads.actor_plan(x, entry["reference_q"][0].to(a.device), entry["reference_r"][0].to(a.device), record["k"], a.max_dt)
        groups.setdefault(record["field"], []).append((heads.move_overlap(label, reference, x), heads.move_overlap(label, predicted, x)))
    return [{"epoch": epoch, "field": field, "records": len(values),
             "mean_reference_overlap": core.finite_mean(v[0] for v in values),
             "mean_actor_overlap": core.finite_mean(v[1] for v in values)} for field, values in groups.items()]


def publish(out, saved, actor):
    core.atomic_save(out / "best.pt", blob_for(actor, saved["best_state"], saved["identity"], saved["best_epoch"], saved["best_score"]))
    core.write_csv(out / "validation.csv", saved["log"])
    core.write_csv(out / "training.csv", saved["training"])
    core.write_csv(out / "imitation.csv", saved["imitation"])
    comparison = []
    for name, epoch in (("before", 0), ("selected", saved["best_epoch"])):
        comparison.extend({"comparison": name, **r} for r in saved["log"] if r["epoch"] == epoch)
    core.write_csv(out / "selected_validation.csv", comparison)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment_root", required=True)
    p.add_argument("--model", choices=("vgg", "simple", "resnet"), default="vgg")
    p.add_argument("--source_root")
    p.add_argument("--out_root")
    p.add_argument("--reference_capacity")
    p.add_argument("--reference_heads")
    p.add_argument("--base_epochs", type=int, default=3)
    p.add_argument("--dagger_epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=.0001)
    p.add_argument("--log_every", type=int, default=32)
    p.add_argument("--allow_runtime_change", action="store_true",
                   help="reuse saved TRAIN artifacts and remeasure validation on the current GPU")
    cli = p.parse_args()
    if min(cli.base_epochs, cli.dagger_epochs, cli.log_every) < 1 or not math.isfinite(cli.lr) or cli.lr <= 0:
        p.error("invalid training settings")
    cli.stage = "evaluate"
    if cli.allow_runtime_change:
        prepared, execution_environment = prepare_runtime_transfer(cli)
        print(f"[preserved actions] Current runtime: {execution_environment['current']}", flush=True)
        default_output = "preserved_actions_runtime_v1"
    else:
        prepared = parent.prepare(cli)
        default_output = "preserved_actions_v1"
    args, _, _, _, _, signature = prepared
    root = Path(args.out_root)
    source = (Path(cli.source_root) if cli.source_root else root / "batch_corrected_dagger_v1") / cli.model
    job, source_identity, source_done, inventory = source_inputs(prepared, source)
    a = job["a"]
    out = (Path(cli.out_root) if cli.out_root else root / default_output) / cli.model
    identity = {"format": VERSION, "source_sha256": core.sha(__file__), "experiment": signature,
                "helpers_sha256": {Path(m.__file__).name: core.sha(m.__file__) for m in (audit, repair, fit, heads, core)},
                "parent_selected": job["signature"], "source_identity_sha256": core.sha(source / "identity.json"),
                "source_done_sha256": core.sha(source / "done.json"), "inventory": inventory,
                "rollout_sha256": core.sha(source / "rollout.pt") if source_done["trained"] else None,
                "val_ids": source_identity["val_ids"], "fresh_ids": source_identity["dagger_ids"],
                "base_epochs": cli.base_epochs, "dagger_epochs": cli.dagger_epochs, "lr": cli.lr,
                "margin_fraction": .05, "retention_weight": .1, "guide_weight": 1.,
                "loss": "mismatch-only source/destination ranking + frozen guide score retention; no CE/BCE/normalized target MSE",
                "fresh_gate": "validation selects epoch>0 after saved-state fitting",
                "runtime": "original heads.attack/PlanHeads/quotas/constraints", "test_access": False}
    if cli.allow_runtime_change:
        identity["execution_environment"] = execution_environment
    if out.exists() and any(out.iterdir()) and not (out / "identity.json").exists():
        raise ValueError("output exists without identity")
    repair.previous.subset.save_or_match(out / "identity.json", identity)
    if (out / "done.json").exists():
        done = nm.read_json(out / "done.json")
        if done["identity"] != identity or core.sha(out / "best.pt") != done["best_sha256"]:
            raise ValueError("completed result changed")
        print("[preserved actions] Already complete: " + str(out / "selected_validation.csv"), flush=True)
        return
    dataset = core.make_dataset(a, train=True)
    split = nm.read_json(root / "capacity" / cli.model / "split.json")
    if nm.split_for(a, dataset) != split or split["val_ids"] != identity["val_ids"]:
        raise ValueError("TRAIN-validation split differs")
    torch.manual_seed(a.seed)
    actor = heads.load_actor(job["best"], a.device, job["identity"])
    reference = copy.deepcopy(actor).eval()
    old_guide = heads.load_actor(source / "rollout.pt", a.device, source_identity) if source_done["trained"] else reference
    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = heads.WorkloadMeter(victim)
    try:
        saved_path = out / "saved_entries.pt"
        if saved_path.exists():
            stored = torch.load(saved_path, map_location="cpu", weights_only=False)
            if stored["identity"] != identity:
                raise ValueError("stored reference features differ")
            entries = stored["entries"]
        else:
            entries = []
            for item in inventory:
                if core.sha(item["path"]) != item["sha256"]:
                    raise ValueError("source training bundle changed")
                guide = reference if item["guide"] == "parent" else old_guide
                entries.extend(cache_entries([item["path"]], guide, a, source_identity))
            core.atomic_save(saved_path, {"identity": identity, "entries": entries})
        optimizer = torch.optim.Adam(actor.parameters(), lr=cli.lr)
        last_path = out / "last.pt"
        if last_path.exists():
            saved = torch.load(last_path, map_location=a.device, weights_only=False)
            if saved["identity"] != identity:
                raise ValueError("resume identity differs")
            actor.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
        else:
            print(f"[preserved actions] Measuring epoch 0 on {len(identity['val_ids'])} validation samples.", flush=True)
            _, summary = heads.evaluate(a, victim, meter, actor, dataset, identity["val_ids"])
            score, drop = core.validation_score(summary)
            log = [{"model": cli.model, "epoch": 0, "phase": "parent", "score": score, "drop": drop,
                    **r, "victim_backward": 0, "selector_forwards": a.steps} for r in summary]
            saved = {"identity": identity, "epoch": 0, "best_epoch": 0, "best_score": score,
                     "best_state": fit.cpu_state(actor), "model": fit.cpu_state(actor),
                     "optimizer": optimizer.state_dict(), "log": log, "training": [],
                     "imitation": imitation_report(actor, entries, a, 0)}
            core.atomic_save(last_path, saved)
        publish(out, saved, actor)
        fresh_entries = None
        fresh_done = False
        total = cli.base_epochs+cli.dagger_epochs
        for epoch in range(saved["epoch"]+1, total+1):
            if epoch > cli.base_epochs and fresh_entries is None:
                rollout = out / "rollout.pt"
                if not rollout.exists():
                    if saved["best_epoch"] == 0:
                        print("[preserved actions] No validation improvement; fresh DAgger skipped.", flush=True)
                        break
                    core.atomic_save(rollout, blob_for(actor, saved["best_state"], identity, saved["best_epoch"], saved["best_score"]))
                rollout_blob = torch.load(rollout, map_location="cpu", weights_only=False)
                if rollout_blob["identity"] != identity or rollout_blob["epoch"] > cli.base_epochs:
                    raise ValueError("fresh DAgger guide must be frozen before extra fitting")
                guide = heads.load_actor(rollout, a.device, identity)
                cached = out / "fresh_entries.pt"
                if cached.exists():
                    store = torch.load(cached, map_location="cpu", weights_only=False)
                    if store["identity"] != identity or store["rollout_sha256"] != core.sha(rollout):
                        raise ValueError("fresh DAgger reference differs")
                    fresh_entries = store["entries"]
                else:
                    paths = repair.collect(a, victim, meter, guide, dataset, identity["fresh_ids"], out / "fresh_visited",
                                           identity, core.sha(rollout))
                    fresh_entries = cache_entries(paths, guide, a, identity)
                    core.atomic_save(cached, {"identity": identity, "rollout_sha256": core.sha(rollout), "entries": fresh_entries})
                del guide
                fresh_done = True
            phase = "saved_state_fit" if epoch <= cli.base_epochs else "fresh_dagger_fit"
            aggregate = entries+(fresh_entries or [])
            order = list(range(len(aggregate)))
            random.Random(a.seed+epoch).shuffle(order)
            torch.manual_seed(a.seed+epoch)
            actor.train()
            stats = []
            for position, index in enumerate(order, 1):
                entry = aggregate[index]
                loss, row = action_loss(actor(*fit.inputs(entry["record"], a.device)), entry, a)
                if not bool(torch.isfinite(loss)):
                    raise ValueError("nonfinite action-ranking loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                stats.append(row)
                if position % cli.log_every == 0 or position == len(order):
                    print(f"[preserved actions] epoch {epoch}/{total} {phase}: {position}/{len(order)}", flush=True)
            _, summary = heads.evaluate(a, victim, meter, actor, dataset, identity["val_ids"])
            score, drop = core.validation_score(summary)
            saved["log"].extend({"model": cli.model, "epoch": epoch, "phase": phase, "score": score, "drop": drop,
                                  **r, "victim_backward": 0, "selector_forwards": a.steps} for r in summary)
            saved["training"].append({"epoch": epoch, "phase": phase,
                                      **{key: core.finite_mean(r[key] for r in stats) for key in stats[0]}})
            saved["imitation"].extend(imitation_report(actor, entries, a, epoch))
            if score > saved["best_score"]:
                saved.update(best_score=score, best_epoch=epoch, best_state=fit.cpu_state(actor))
            saved.update(epoch=epoch, model=fit.cpu_state(actor), optimizer=optimizer.state_dict())
            core.atomic_save(last_path, saved)
            publish(out, saved, actor)
            nm.frozen.verify_signature(job)
            print(f"[preserved actions] score={score:.6f}; selected epoch={saved['best_epoch']}", flush=True)
        fresh_done = fresh_done or (out / "fresh_entries.pt").exists()
        nm.frozen.verify_signature(job)
        core.atomic_json(out / "done.json", {"identity": identity, "best_epoch": saved["best_epoch"],
            "best_score": saved["best_score"], "best_sha256": core.sha(out / "best.pt"),
            "last_epoch": saved["epoch"], "fresh_dagger_collected": fresh_done, "test_evaluated": False})
        print("[preserved actions] Complete: " + str(out / "selected_validation.csv"), flush=True)
    finally:
        del actor, reference, old_guide, victim, meter, dataset
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
