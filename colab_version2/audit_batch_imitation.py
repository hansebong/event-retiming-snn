"""Read-only imitation audit on saved TRAIN features and action labels.

No raw dataset construction, victim forward/backward, teacher or optimization.
Compare the parent actor and last trained actor on exactly the same stored
features; include the actual collection guide as a reference. Stored feature
quantization and offline-state scope mean this is not an attack evaluation.
"""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

if __name__ == "__main__":
    print("[imitation audit] Saved TRAIN features + tiny selectors only; zero victim queries.", flush=True)

import train_batch_corrected_dagger as repair

parent, nm, core, torch, heads, fit = repair.parent, repair.nm, repair.core, repair.torch, repair.heads, repair.fit
VERSION = "batch-corrected-imitation-audit-v1"


@torch.no_grad()
def measure(actor, record, a, mse_weight):
    x, stem, glob, deep = fit.inputs(record, a.device)
    q, residual = actor(x, stem, glob, deep)
    loss, stats = fit.decision_loss((q, residual), record, a, mse_weight)
    teacher = tuple(v.to(a.device).long() for v in record["plan"])
    ts, td, ta = teacher
    selected = heads.actor_plan(x[0], q[0], residual[0], record["k"], a.max_dt)
    ss, _, sa = selected
    available = torch.zeros(x[0].numel(), device=a.device)
    available[ss] = sa.float()
    denominator = int(ta.sum())
    best_t, _ = heads.destination_and_priority(q[0], residual[0], a.max_dt)
    sites = x[0, 0].numel()
    source_overlap = float(torch.minimum(available[ts], ta.float()).sum()/denominator) if denominator else None
    dest_accuracy = float((ta.float()*(best_t.flatten()[ts] == td//sites)).sum()/denominator) if denominator else None
    active = (x.sum(1, keepdim=True) > 0).expand_as(q)
    centered = q-q.mean(1, keepdim=True)
    return {"total_loss": float(loss), **stats, "source_overlap": source_overlap,
            "destination_accuracy_on_teacher_sources": dest_accuracy,
            "centered_q_std": float(centered[active].std(unbiased=False)) if bool(active.any()) else None,
            "source_residual_std": float(residual[active].std(unbiased=False)) if bool(active.any()) else None}


def summarize(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    metrics = ("total_loss", "source_loss", "destination_loss", "mse", "move_overlap", "source_overlap",
               "destination_accuracy_on_teacher_sources", "centered_q_std", "source_residual_std")
    result = []
    for key, group in groups.items():
        values = {}
        for metric in metrics:
            valid = [float(r[metric]) for r in group if r.get(metric) is not None and math.isfinite(float(r[metric]))]
            values["mean_"+metric] = sum(valid)/len(valid) if valid else None
        result.append({**dict(zip(keys, key)), "records": len(group), **values})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--model", choices=("vgg", "simple", "resnet"), default="vgg")
    parser.add_argument("--repair_root")
    parser.add_argument("--out_root")
    parser.add_argument("--reference_capacity")
    parser.add_argument("--reference_heads")
    parser.add_argument("--log_every", type=int, default=24)
    cli = parser.parse_args()
    cli.stage = "evaluate"
    prepared = parent.prepare(cli)
    args, _, _, _, _, signature = prepared
    _, job, _, provenance = repair.previous.pilot_job(prepared)
    root, a = Path(args.out_root), job["a"]
    source = (Path(cli.repair_root) if cli.repair_root else root / "batch_corrected_dagger_v1") / cli.model
    identity, done = nm.read_json(source / "identity.json"), nm.read_json(source / "done.json")
    if (identity != done["identity"] or identity["format"] != repair.VERSION or identity["experiment"] != signature
            or identity["parent_selected"] != job["signature"] or identity["parent_provenance"] != provenance
            or identity["source_sha256"] != core.sha(repair.__file__)
            or done["best_sha256"] != core.sha(source / "best.pt")):
        raise ValueError("completed repair identity differs")
    for module in (repair.previous, fit, core, heads, fit.teacher):
        if identity["helpers_sha256"][Path(module.__file__).name] != core.sha(module.__file__):
            raise ValueError("repair helper changed")
    inventory = []
    for collection, ids in (("teacher_path", identity["teacher_ids"]),
                            ("student_visited", identity["dagger_ids"] if done["trained"] else [])):
        directory = "teacher_paths" if collection == "teacher_path" else "student_visited"
        for index in ids:
            path = source / directory / f"sample{index:05d}.pt"
            inventory.append({"path": str(path), "sha256": core.sha(path), "idx": index, "collection": collection})
    out = (Path(cli.out_root) if cli.out_root else root / "batch_imitation_audit_v1") / cli.model
    manifest = {"format": VERSION, "source_sha256": core.sha(__file__), "repair_identity_sha256": core.sha(source / "identity.json"),
                "repair_completion_sha256": core.sha(source / "done.json"), "last_sha256": core.sha(source / "last.pt"),
                "parent": job["signature"], "inventory": inventory, "device": str(a.device),
                "feature_scope": "same saved TRAIN features, including stored half precision; no fresh victim states",
                "victim_forwards": 0, "victim_backward": 0, "teacher_queries": 0, "optimization_steps": 0}
    rollout_path = source / "rollout.pt"
    manifest["rollout_sha256"] = core.sha(rollout_path) if done["trained"] else None
    if out.exists() and any(out.iterdir()) and not (out / "run.json").exists():
        raise ValueError("audit output exists without identity")
    repair.previous.subset.save_or_match(out / "run.json", manifest)
    if (out / "done.json").exists():
        print("[imitation audit] Already complete: " + str(out / "summary.csv"), flush=True)
        return
    last = torch.load(source / "last.pt", map_location="cpu", weights_only=False)
    if last["identity"] != identity:
        raise ValueError("last checkpoint identity differs")
    original = heads.load_actor(job["best"], a.device, job["identity"])
    trained = copy.deepcopy(original)
    trained.load_state_dict(last["model"], strict=True)
    trained.eval()
    guide = heads.load_actor(rollout_path, a.device, identity) if done["trained"] else original
    rows = []
    for position, item in enumerate(inventory, 1):
        value = torch.load(item["path"], map_location="cpu", weights_only=False)
        if (value["identity"] != identity or value["idx"] != item["idx"] or value["collection"] != item["collection"]
                or value["idx"] in identity["val_ids"]):
            raise ValueError("audit state is not from its saved TRAIN collection")
        for record in value["records"]:
            policies = (("parent", original), ("last", trained),
                        ("collection_guide", original if value["collection"] == "teacher_path" else guide))
            measurements = {}
            for policy, actor in policies:
                if id(actor) not in measurements:
                    measurements[id(actor)] = measure(actor, record, a, identity["mse_weight"])
                rows.append({"policy": policy, "collection": value["collection"], "field": record["field"],
                             "idx": record["idx"], "rho": record["rho"], "step": record["step"],
                             **measurements[id(actor)]})
        if position % 4 == 0 or position == len(inventory):
            print(f"[imitation audit] {position}/{len(inventory)} saved images; no victim calls", flush=True)
    core.write_csv(out / "records.csv", rows)
    core.write_csv(out / "summary.csv", summarize(rows, ("collection", "policy")))
    core.write_csv(out / "by_field.csv", summarize(rows, ("collection", "field", "policy")))
    nm.frozen.verify_signature(job)
    core.atomic_json(out / "done.json", {"manifest": manifest, "last_epoch": last["epoch"], "selected_epoch": done["best_epoch"]})
    print("[imitation audit] Complete: " + str(out / "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
