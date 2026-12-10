"""Small direct-plan distillation trial on already saved capacity-DAgger states.

No new teacher data or victim BPTT. This is offline refinement on an existing
DAgger state aggregate, NOT an additional on-policy DAgger collection round.
Destination scores retain the old network. A zero-initialized source residual
head preserves its initial planner; direct source/destination labels then train
the decisions rather than only their first-order utility. Effect is unproven.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

if __name__ == "__main__":
    print("[plan heads] File loaded; importing runtime libraries.", flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import run_aligned_dagger as core
import check_capacity_cap as capacity
from selector import TinySelector, build_features, masked_mse
from victim import WorkloadMeter, build_victim, extract_state

VERSION = "direct-plan-heads-v1"


class PlanHeads(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.n_glob, self.n_deep = base.n_glob, base.n_deep
        self.hidden, self.wide_time = base.hidden, base.wide_time
        self.net = copy.deepcopy(base.net)
        self.source_head = nn.Conv3d(base.hidden, 1, 1).to(next(base.parameters()).device)
        nn.init.zeros_(self.source_head.weight)
        nn.init.zeros_(self.source_head.bias)

    def forward(self, x, stem, glob, deep):
        b, t, c, h, w = x.shape
        feat = build_features(x, stem, glob, deep if self.n_deep else None)
        modules = list(self.net.children())
        for mod in modules[:-1]:
            feat = mod(feat)
        destination = modules[-1](feat)
        residual = self.source_head(feat)
        convert = lambda y: y.reshape(b, c, t, h, w).transpose(1, 2).contiguous()
        return convert(destination), convert(residual)


def destination_and_priority(destination, residual, max_dt):
    length = destination.shape[0]
    sf = destination.reshape(length, -1).float()
    if max_dt > 0:
        td, valid = core.rt._dest_local(sf, max_dt, 0)
    else:
        td = core.rt._dest_indices(sf, 0)
        valid = torch.ones_like(td, dtype=torch.bool)
    priority = sf.gather(0, td) - sf + residual.reshape_as(sf).float()
    return td, priority.masked_fill(~valid, float("-inf"))


@torch.no_grad()
def actor_plan(x, destination, residual, k, max_dt):
    td, priority = destination_and_priority(destination, residual, max_dt)
    sites = x[0].numel()
    cap = capacity.minimum_capacity_cap(x, k)
    available = x.round().long().clamp(max=cap).flatten()
    gain = priority.flatten().masked_fill(available <= 0, float("-inf"))
    order = torch.argsort(gain, descending=True)
    counts = available[order] * torch.isfinite(gain[order])
    take = (int(k) - (counts.cumsum(0) - counts)).clamp(min=0).minimum(counts)
    mask = take > 0
    src = order[mask]
    return src, td.flatten()[src] * sites + src % sites, take[mask]


def move_overlap(teacher, student, x):
    ts, td, ta = teacher
    ss, sd, sa = student
    if not ta.numel():
        return math.nan
    amount = torch.zeros(x.numel(), device=x.device, dtype=torch.float32)
    destination = torch.full((x.numel(),), -1, device=x.device, dtype=torch.long)
    amount[ts], destination[ts] = ta.float(), td
    matched = torch.minimum(amount[ss], sa.float()) * (destination[ss] == sd)
    return float(matched.sum() / ta.sum().clamp_min(1))


def decision_loss(destination, residual, target, x, ks, max_dt, mse_weight):
    source_losses, destination_losses, overlaps = [], [], []
    for b, k in enumerate(ks.tolist()):
        cap = capacity.minimum_capacity_cap(x[b], k)
        teacher = core.rt.plan_greedy(x[b], target[b], k, cap, max_dt=max_dt)
        src, dst, amt = teacher
        _, priority = destination_and_priority(destination[b], residual[b], max_dt)
        eligible = x[b].reshape_as(priority) > 0
        positive = torch.zeros_like(eligible).flatten()
        positive[src] = True
        positive = positive.reshape_as(eligible)
        negative = eligible & ~positive
        if bool(positive.any()) and bool(negative.any()):
            source_losses.append((F.softplus(-priority[positive]).mean()
                                  + F.softplus(priority[negative]).mean()) / 2)
        if src.numel():
            length, sites = x.shape[1], x[b, 0].numel()
            source_t, site = src // sites, src % sites
            logits = destination[b].reshape(length, -1)[:, site].transpose(0, 1)
            dist = (torch.arange(length, device=x.device)[None] - source_t[:, None]).abs()
            allowed = dist > 0
            if max_dt > 0:
                allowed &= dist <= max_dt
            dest_t = dst // sites
            if not bool(allowed[torch.arange(len(src), device=x.device), dest_t].all()):
                raise AssertionError("teacher destination violates locality")
            ce = F.cross_entropy(logits.masked_fill(~allowed, float("-inf")), dest_t, reduction="none")
            destination_losses.append((ce * amt.float()).sum() / amt.sum().clamp_min(1))
        with torch.no_grad():
            predicted = actor_plan(x[b], destination[b], residual[b], k, max_dt)
            overlaps.append(move_overlap(teacher, predicted, x[b]))
    zero = destination.sum() * 0 + residual.sum() * 0
    source_loss = torch.stack(source_losses).mean() if source_losses else zero
    dest_loss = torch.stack(destination_losses).mean() if destination_losses else zero
    mse = masked_mse(destination, target, x)
    total = source_loss + dest_loss + mse_weight * mse
    valid = [v for v in overlaps if math.isfinite(v)]
    return total, {"source_loss": float(source_loss.detach()), "destination_loss": float(dest_loss.detach()),
                   "mse": float(mse.detach()), "move_overlap": sum(valid) / len(valid) if valid else math.nan}


@torch.no_grad()
def attack(a, victim, meter, actor, first, label, index, rho):
    current, clean = first.clone(), None
    for step in range(a.steps):
        state = extract_state(victim, meter, current)
        if clean is None:
            clean = (int(state["logits"].argmax(1)[0]), float(state["spikes"][0]), float(state["synops"][0]))
        k, context = core.schedule(first, rho, step, a.steps)
        destination, residual = actor(current, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])
        plan = actor_plan(current[0], destination[0], residual[0], k, a.max_dt)
        current = core.rt.apply_plan(current[0], plan).unsqueeze(0)
        core.rt.check_retiming(first, current)
    with meter.record():
        logits = victim(current)
    pred, spikes, synops = int(logits.argmax(1)[0]), float(meter.spikes[0]), float(meter.synops[0])
    return {"idx": index, "rho": rho, "label": int(label),
            "clean_ok": int(clean[0] == int(label)), "adv_ok": int(pred == int(label)), "keep": int(pred == clean[0]),
            "spikes_clean": clean[1], "spikes_adv": spikes, "synops_clean": clean[2], "synops_adv": synops,
            "spike_ratio": core.relative(spikes, clean[1]), "synops_ratio": core.relative(synops, clean[2]),
            "rho_eff": float(core.rt.rho_eff(first, current)[0]), "victim_backward": 0,
            "selector_forwards": a.steps, "victim_forwards_final_measurement": 1}


@torch.no_grad()
def evaluate(a, victim, meter, actor, dataset, ids):
    actor.eval()
    rows = []
    for index in ids:
        x, label = dataset[index]
        for rho in a.rho_values:
            rows.append(attack(a, victim, meter, actor, x.unsqueeze(0).to(a.device).float(), label, index, rho))
    return rows, core.summarize(rows, a.rho_values)


def save_actor(path, actor, identity, epoch, score):
    core.atomic_save(path, {"format": VERSION, "state_dict": {k: v.detach().cpu() for k, v in actor.state_dict().items()},
                           "n_glob": actor.n_glob, "n_deep": actor.n_deep, "hidden": actor.hidden,
                           "wide_time": actor.wide_time, "identity": identity, "epoch": epoch, "val_score": score})


def load_actor(path, device, identity):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob.get("format") != VERSION or blob["identity"] != identity:
        raise ValueError("plan-head checkpoint identity mismatch")
    base = TinySelector(blob["n_glob"], blob["hidden"], blob["n_deep"], blob["wide_time"]).to(device)
    actor = PlanHeads(base)
    actor.load_state_dict(blob["state_dict"], strict=True)
    return actor.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent_root", required=True, help="existing capacity-aligned pilot output")
    p.add_argument("--out_root", required=True, help="new output directory")
    p.add_argument("--checkpoint_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--model", choices=("vgg", "simple"), default="vgg")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--stage", choices=("fit", "evaluate"), default="fit")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=.0005)
    p.add_argument("--mse_weight", type=float, default=.1)
    p.add_argument("--n_test", type=int, default=264)
    args = p.parse_args()
    if args.epochs < 1 or args.n_test < 1 or not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.mse_weight) or args.mse_weight < 0:
        p.error("invalid epoch/lr/mse/test settings")
    parent = Path(args.parent_root) / args.model
    protocol = json.loads((parent / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("planner_policy") != "minimum_feasible_source_cap":
        raise ValueError("parent must be the capacity-aligned pilot")
    for name, digest in protocol["source_sha256"].items():
        if core.sha(Path(core.__file__).with_name(name)) != digest:
            raise ValueError("parent feature/training source changed: " + name)
    if core.sha(capacity.__file__) != protocol["planner_sha256"]:
        raise ValueError("capacity planner changed")
    a = argparse.Namespace(**protocol)
    a.device, a.data_root, a.workers = args.device, args.data_root, 0
    checkpoint = Path(args.checkpoint_root) / core.MODEL_DIRS[args.model] / "checkpoint_max.pth"
    a.checkpoint = str(checkpoint)
    core.check_common_args(a)
    if core.sha(checkpoint) != protocol["checkpoint_sha256"]:
        raise ValueError("victim checkpoint changed")
    split = json.loads((parent / "split.json").read_text(encoding="utf-8"))
    if not set(split["val_ids"]).isdisjoint(split["train_ids"]):
        raise ValueError("validation overlaps training")
    parent_weights = parent / "dagger" / "best.pt"
    identity = {"format": VERSION, "input_protocol": protocol, "parent_sha256": core.sha(parent_weights),
                "split_sha256": core.sha(parent / "split.json"), "source_sha256": core.sha(__file__),
                "epochs": args.epochs, "lr": args.lr, "mse_weight": args.mse_weight,
                "teacher_queries": 0, "data": "fixed existing oracle and DAgger visited records; no new collection"}
    out = Path(args.out_root) / args.model
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "identity.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != identity:
            raise ValueError("output identity differs; use a new out_root")
    elif args.stage == "evaluate":
        raise ValueError("no fitted plan-head checkpoint")
    else:
        core.atomic_json(manifest, identity)
    torch.manual_seed(a.seed)
    victim = build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = WorkloadMeter(victim)
    if args.stage == "evaluate":
        actor = load_actor(out / "best.pt", a.device, identity)
        dataset = core.make_dataset(a, train=False)
        test = out / "test"
        test.mkdir(exist_ok=False)
        rows, summary = evaluate(a, victim, meter, actor, dataset, range(min(args.n_test, len(dataset))))
        core.write_csv(test / "samples.csv", rows)
        core.write_csv(test / "summary.csv", summary)
        return
    if (out / "done.json").exists():
        print("[plan heads] Already complete: " + str(out / "best.pt"), flush=True)
        return
    dataset = core.make_dataset(a, train=True)
    if len(dataset) != split["dataset_length"]:
        raise ValueError("training dataset changed")
    records = core.Records([parent / "oracle", parent / "visited"], protocol)
    actor = PlanHeads(core.load_student(parent_weights, a.device, protocol)).to(a.device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    first_epoch, log, training = 1, [], []
    last = out / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location=a.device, weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("resume identity mismatch")
        actor.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        first_epoch, best, log, training = saved["epoch"] + 1, saved["best"], saved["log"], saved["training"]
    else:
        _, summary = evaluate(a, victim, meter, actor, dataset, split["val_ids"])
        best, drop = core.validation_score(summary)
        log = [{"epoch": 0, "selection_score": best, "monotonic_drop": drop, **r} for r in summary]
        save_actor(out / "best.pt", actor, identity, 0, best)
        core.write_csv(out / "validation.csv", log)
        print(f"[plan heads] Initial measured validation score={best:.6f}", flush=True)
    started = time.monotonic()
    for epoch in range(first_epoch, args.epochs + 1):
        actor.train()
        loader = DataLoader(records, batch_size=1, shuffle=True, num_workers=0,
                            generator=torch.Generator().manual_seed(a.seed + epoch))
        epoch_stats = []
        for batch_index, batch in enumerate(loader, 1):
            x, stem, glob, deep, target = [batch[key].to(a.device).float() for key in ("x", "stem", "glob", "deep", "target")]
            glob = core.conditioned_glob(glob, batch["context"].to(a.device))
            destination, residual = actor(x, stem, glob, deep)
            loss, stats = decision_loss(destination, residual, target, x, batch["k"], a.max_dt, args.mse_weight)
            if not bool(torch.isfinite(loss)):
                raise ValueError("non-finite direct-plan loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_stats.append(stats)
            if batch_index % 64 == 0 or batch_index == len(loader):
                print(f"[plan heads] epoch {epoch}/{args.epochs}, saved records {batch_index}/{len(loader)}, elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        scheduler.step()
        summary_stats = {key: core.finite_mean(r[key] for r in epoch_stats) for key in epoch_stats[0]}
        training.append({"epoch": epoch, **summary_stats})
        core.write_csv(out / "training.csv", training)
        _, summary = evaluate(a, victim, meter, actor, dataset, split["val_ids"])
        score, drop = core.validation_score(summary)
        log.extend({"epoch": epoch, "selection_score": score, "monotonic_drop": drop, **r} for r in summary)
        core.write_csv(out / "validation.csv", log)
        if score > best:
            best = score
            save_actor(out / "best.pt", actor, identity, epoch, score)
        core.atomic_save(last, {"identity": identity, "model": actor.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), "epoch": epoch, "best": best, "log": log, "training": training})
        print(f"[plan heads] epoch {epoch}/{args.epochs}, source={summary_stats['source_loss']:.4f}, destination={summary_stats['destination_loss']:.4f}, move_overlap={summary_stats['move_overlap']:.4f}, val_score={score:.6f}, elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
    core.atomic_json(out / "done.json", {"identity": identity, "best": best})
    print("[plan heads] Complete: " + str(out / "best.pt"), flush=True)


if __name__ == "__main__":
    main()
