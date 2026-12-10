"""Small NEW-method pilot: verified action labels and optional movement amounts.

Warm-start the existing per-victim plan-head selector. Add one pooled five-way
amount head (noop, 1/8, 1/4, 1/2, full step quota). Finite verification occurs
only while making training labels. Student deployment still has four selector
calls and no victim backward or candidate checks. Saved-state refinement is
followed by one genuine student-rollout DAgger collection round. Training and
selection use the official TRAIN split only. This script has no test mode.

This changes the method, not the victim. A nondecreasing teacher at one state
does not guarantee a learned student improves, or that independent rho runs
are monotone. Keep all old results and report this pilot as a separate version.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import math
from pathlib import Path
import random
import time

if __name__ == "__main__":
    print("[optional pilot] Loading training-only pilot; no test evaluation.", flush=True)

import run_nmnist_selected_model as parent
import torch.nn as nn
import torch.nn.functional as F

nm, core, torch = parent.nm, parent.core, parent.torch
heads = nm.heads
VERSION = "optional-verified-dagger-pilot-v1"
FRACTIONS = (0., .125, .25, .5, 1.)
FEATURE_KEYS = ("x", "stem", "glob", "deep", "context")


class OptionalHeads(nn.Module):
    def __init__(self, base):
        super().__init__()
        for name in ("n_glob", "n_deep", "hidden", "wide_time"):
            setattr(self, name, getattr(base, name))
        self.net = copy.deepcopy(base.net)
        self.source_head = copy.deepcopy(base.source_head)
        self.amount_head = nn.Conv3d(self.hidden, len(FRACTIONS), 1).to(next(base.parameters()).device)
        nn.init.zeros_(self.amount_head.weight)
        nn.init.zeros_(self.amount_head.bias)
        with torch.no_grad():
            self.amount_head.bias[-1] = 1.  # argmax=full; exactly preserves the old actor initially

    def forward(self, x, stem, glob, deep):
        b, t, c, h, w = x.shape
        feature = heads.build_features(x, stem, glob, deep if self.n_deep else None)
        modules = list(self.net.children())
        for module in modules[:-1]:
            feature = module(feature)
        convert = lambda y: y.reshape(b, c, t, h, w).transpose(1, 2).contiguous()
        destination = convert(modules[-1](feature))
        source = convert(self.source_head(feature))
        amount = self.amount_head(feature).mean((2, 3, 4)).reshape(b, c, -1).mean(1)
        return destination, source, amount


def quota(k, choice):
    if not 0 <= int(choice) < len(FRACTIONS) or k < 0:
        raise ValueError("invalid amount class/quota")
    return 0 if choice == 0 or k == 0 else max(1, int(k * FRACTIONS[choice]))


@torch.no_grad()
def plan(x, destination, source, amount, k, max_dt):
    choice = int(amount.argmax())
    selected_k = quota(int(k), choice)
    if selected_k == 0:
        empty = torch.empty(0, device=x.device, dtype=torch.long)
        return (empty, empty.clone(), empty.clone()), choice
    return heads.actor_plan(x, destination, source, selected_k, max_dt), choice


def tensors(record, device):
    x, stem, glob, deep, context = [record[key].unsqueeze(0).to(device).float() for key in FEATURE_KEYS]
    return x, stem, core.conditioned_glob(glob, context), deep


def state_record(x, state, context, k, index, label, rho, step):
    result = {"x": x[0].detach().cpu().to(torch.int32), "context": torch.tensor(context),
              "k": int(k), "idx": int(index), "label": int(label), "rho": float(rho), "step": int(step)}
    for key in ("stem", "glob", "deep"):
        value = state[key][0].detach().cpu()
        result[key] = value.float() if key == "glob" else value.half()
    return result


@torch.no_grad()
def observe(victim, meter, x):
    with meter.record():
        logits = victim(x)
    return {"spikes": float(meter.spikes[0]), "synops": float(meter.synops[0]),
            "pred": int(logits.argmax(1)[0])}


def rank(before, after, moves):
    return (after["spikes"] - before["spikes"], after["synops"] - before["synops"], -moves)


@torch.no_grad()
def verified_label(a, victim, meter, x, teacher_score, destination, source, k, before=None):
    """Select exact source/destination/amount labels, not a regenerated gradient plan."""
    before_calls = int(before is None)
    before = observe(victim, meter, x) if before is None else before
    empty = torch.empty(0, dtype=torch.long, device=x.device)
    best_plan, best_choice, best_actual = (empty, empty.clone(), empty.clone()), 0, before
    best_rank = rank(before, before, 0)
    best_kind, trials, seen = "noop", 0, set()
    for choice in range(1, len(FRACTIONS)):
        size = quota(int(k), choice)
        if size == 0:
            continue
        cap = heads.capacity.minimum_capacity_cap(x[0], size)
        options = (
            ("teacher", core.rt.plan_greedy(x[0], teacher_score[0], size, cap, max_dt=a.max_dt)),
            ("student_rank", heads.actor_plan(x[0], destination[0], source[0], size, a.max_dt)),
        )
        for kind, candidate in options:
            if not candidate[0].numel():
                continue
            key = hashlib.sha256(torch.cat(candidate).cpu().numpy().tobytes()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            after_input = core.rt.apply_plan(x[0], candidate).unsqueeze(0)
            core.rt.check_retiming(x, after_input)
            after = observe(victim, meter, after_input)
            trials += 1
            moves = int(candidate[2].sum())
            if moves > size or size > k:
                raise AssertionError("verified candidate exceeded its quota")
            acceptable = after["spikes"] >= before["spikes"] and after["synops"] >= before["synops"]
            value = rank(before, after, moves)
            if acceptable and value > best_rank:
                best_plan, best_choice, best_actual, best_rank, best_kind = candidate, choice, after, value, kind
    return {"action_class": best_choice, "plan": tuple(t.cpu() for t in best_plan),
            "teacher_measurement": {"before": before, "after": best_actual, "candidate_kind": best_kind,
                                    "selected_moves": int(best_plan[2].sum()),
                                    "victim_forwards": before_calls + trials, "candidate_forwards": trials}}


def decision_loss(outputs, record, a):
    destination, source, amount = outputs
    x = record["x"].unsqueeze(0).to(destination.device).float()
    src, dst, counts = [v.to(destination.device).long() for v in record["plan"]]
    choice = int(record["action_class"])
    amount_loss = F.cross_entropy(amount, torch.tensor([choice], device=amount.device))
    _, priority = heads.destination_and_priority(destination[0], source[0], a.max_dt)
    eligible = (x[0].reshape_as(priority) > 0) & torch.isfinite(priority)
    positive = torch.zeros_like(eligible).flatten()
    positive[src] = True
    positive = positive.reshape_as(eligible) & eligible
    negative = eligible & ~positive
    losses = []
    if bool(positive.any()):
        losses.append(F.softplus(-priority[positive]).mean())
    if bool(negative.any()):
        losses.append(F.softplus(priority[negative]).mean())  # includes ALL-negative/noop states
    zero = destination.sum() * 0 + source.sum() * 0
    source_loss = torch.stack(losses).mean() if losses else zero
    destination_loss = zero
    if src.numel():
        length, sites = x.shape[1], x[0, 0].numel()
        source_t, site, dest_t = src // sites, src % sites, dst // sites
        if not bool((src % sites == dst % sites).all()):
            raise AssertionError("teacher changed event position/polarity")
        logits = destination[0].reshape(length, -1)[:, site].transpose(0, 1)
        distance = (torch.arange(length, device=x.device)[None] - source_t[:, None]).abs()
        allowed = distance > 0
        if a.max_dt > 0:
            allowed &= distance <= a.max_dt
        if not bool(allowed[torch.arange(len(src), device=x.device), dest_t].all()):
            raise AssertionError("teacher destination exceeds current-time locality")
        ce = F.cross_entropy(logits.masked_fill(~allowed, float("-inf")), dest_t, reduction="none")
        destination_loss = (ce * counts.float()).sum() / counts.sum().clamp_min(1)
    return amount_loss + source_loss + destination_loss, {
        "amount_loss": float(amount_loss.detach()), "source_loss": float(source_loss.detach()),
        "destination_loss": float(destination_loss.detach()),
        "amount_class_accuracy": float(int(amount.argmax(1)[0]) == choice)}


@torch.no_grad()
def attack(a, victim, meter, actor, first, label, index, rho):
    current, clean, spent, noops = first.clone(), None, 0, 0
    for step in range(a.steps):
        state = heads.extract_state(victim, meter, current)
        if clean is None:
            clean = {"spikes": float(state["spikes"][0]), "synops": float(state["synops"][0]),
                     "pred": int(state["logits"].argmax(1)[0])}
        k, context = core.schedule(first, rho, step, a.steps)
        output = actor(current, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])
        move, choice = plan(current[0], output[0][0], output[1][0], output[2][0], k, a.max_dt)
        spent += int(move[2].sum())
        noops += int(choice == 0 or not move[0].numel())
        current = core.rt.apply_plan(current[0], move).unsqueeze(0)
        core.rt.check_retiming(first, current)
    actual = observe(victim, meter, current)
    budget = int(core.rt.budget(first, rho)[0])
    if spent > budget:
        raise AssertionError("student exceeded gross movement budget")
    return {"idx": int(index), "rho": rho, "label": int(label),
            "clean_ok": int(clean["pred"] == int(label)), "adv_ok": int(actual["pred"] == int(label)),
            "keep": int(actual["pred"] == clean["pred"]),
            "spikes_clean": clean["spikes"], "spikes_adv": actual["spikes"],
            "synops_clean": clean["synops"], "synops_adv": actual["synops"],
            "spike_ratio": core.relative(actual["spikes"], clean["spikes"]),
            "synops_ratio": core.relative(actual["synops"], clean["synops"]),
            "rho_eff": float(core.rt.rho_eff(first, current)[0]), "selected_moves": spent,
            "unspent": budget - spent, "noop_steps": noops, "victim_backward": 0,
            "selector_forwards": a.steps, "victim_forwards_attack": a.steps,
            "victim_forwards_final_measurement": 1}


@torch.no_grad()
def validate(a, victim, meter, actor, dataset, ids):
    actor.eval()
    rows = []
    for index in ids:
        x, label = dataset[index]
        for rho in a.rho_values:
            rows.append(attack(a, victim, meter, actor, x.unsqueeze(0).to(a.device).float(), label, index, rho))
    summary = core.summarize(rows, a.rho_values)
    for item in summary:
        group = [r for r in rows if r["rho"] == item["rho"]]
        for key in ("selected_moves", "unspent", "noop_steps"):
            item["mean_" + key] = core.finite_mean(r[key] for r in group)
    return rows, summary


def validation_score(summary):
    spikes = [r["mean_spike_ratio"] for r in summary]
    synops = [r["mean_synops_ratio"] for r in summary]
    drops = [sum(max(0., left-right) for left, right in zip(values, values[1:])) / max(len(values)-1, 1)
             for values in (spikes, synops)]
    score = sum(min(s, o) for s, o in zip(spikes, synops)) / len(spikes) - sum(drops) / 2
    return score, drops


def cpu_state(actor):
    return {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()}


def best_blob(identity, state, epoch, score, actor):
    return {"format": VERSION, "identity": identity, "state_dict": state, "epoch": epoch, "val_score": score,
            **{key: getattr(actor, key) for key in ("n_glob", "n_deep", "hidden", "wide_time")}}


def load_pilot(path, base_actor, identity, device):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob.get("format") != VERSION or blob["identity"] != identity:
        raise ValueError("optional policy checkpoint identity differs")
    actor = OptionalHeads(base_actor).to(device)
    actor.load_state_dict(blob["state_dict"], strict=True)
    return actor.eval(), blob


@torch.no_grad()
def label_saved(a, victim, meter, base, references, protocol, out):
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for position, item in enumerate(references, 1):
        source = Path(item["path"])
        if core.sha(source) != item["sha256"]:
            raise ValueError("original training state changed")
        path = out / f"record{position:04d}.pt"
        if not path.exists():
            original = torch.load(source, map_location="cpu", weights_only=False)
            if (original["protocol"] != protocol or original["idx"] != item["idx"] or
                    original["step"] != item["step"]):
                raise ValueError("saved state belongs to another training protocol")
            record = {key: original[key] for key in (*FEATURE_KEYS, "k", "idx", "label", "rho", "step")}
            x, stem, glob, deep = tensors(record, a.device)
            destination, source_score = base(x, stem, glob, deep)
            label = verified_label(a, victim, meter, x, original["target"].unsqueeze(0).to(a.device).float(),
                                   destination, source_score, record["k"])
            record.update(label)
            record.update(source_sha256=item["sha256"], collection="verified_saved_state",
                          teacher_backward=0, label_selector_forwards=1)
            core.atomic_save(path, record)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["source_sha256"] != item["sha256"]:
            raise ValueError("verified label source changed")
        paths.append(path)
        if position % 16 == 0 or position == len(references):
            print(f"[optional pilot] Verified saved states {position}/{len(references)}", flush=True)
    return paths


@torch.no_grad()
def collect_visited(a, victim, meter, actor, dataset, ids, out, actor_sha):
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for position, index in enumerate(ids):
        x, label = dataset[index]
        first = x.unsqueeze(0).to(a.device).float()
        first_sha = hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
        current = first.clone()
        rho = a.rho_values[position % len(a.rho_values)]
        for step in range(a.steps):
            path = out / f"sample{index:05d}_step{step}.pt"
            if path.exists():
                record = torch.load(path, map_location="cpu", weights_only=False)
                if record["rollout_sha256"] != actor_sha or record["first_input_sha256"] != first_sha or record["rho"] != rho:
                    raise ValueError("on-policy DAgger rollout identity differs")
                current = record["x_after"].unsqueeze(0).to(a.device).float()
            else:
                state = heads.extract_state(victim, meter, current)
                before = {"spikes": float(state["spikes"][0]), "synops": float(state["synops"][0]),
                          "pred": int(state["logits"].argmax(1)[0])}
                k, context = core.schedule(first, rho, step, a.steps)
                output = actor(current, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])
                gradient = core.teacher_gradient(victim, meter, current, "synops")
                teacher = verified_label(a, victim, meter, current, gradient, output[0], output[1], k, before)
                action, action_class = plan(current[0], output[0][0], output[1][0], output[2][0], k, a.max_dt)
                after = core.rt.apply_plan(current[0], action).unsqueeze(0)
                core.rt.check_retiming(first, after)
                record = state_record(current, state, context, k, index, label, rho, step)
                record.update(teacher)
                record.update(x_after=after[0].cpu().to(torch.int32), rollout_sha256=actor_sha,
                              first_input_sha256=first_sha, collection="new_student_rollout_dagger",
                              teacher_backward=1, teacher_gradient_forwards=1, state_forwards=1,
                              label_selector_forwards=1, rollout_action_class=action_class)
                core.atomic_save(path, record)
                current = after
            paths.append(path)
        print(f"[optional pilot] New on-policy DAgger images {position+1}/{len(ids)}", flush=True)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--model", choices=("vgg", "resnet", "simple"), default="vgg")
    parser.add_argument("--out_root")
    parser.add_argument("--n_oracle_images", type=int, default=16)
    parser.add_argument("--n_old_visited_images", type=int, default=8)
    parser.add_argument("--n_new_visited_images", type=int, default=8)
    parser.add_argument("--base_epochs", type=int, default=3)
    parser.add_argument("--dagger_epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=.0005)
    parser.add_argument("--reference_capacity")
    parser.add_argument("--reference_heads")
    parser.add_argument("--log_every", type=int, default=16)
    cli = parser.parse_args()
    if min(cli.n_oracle_images, cli.n_old_visited_images, cli.n_new_visited_images,
           cli.base_epochs, cli.dagger_epochs, cli.log_every) < 1 or not math.isfinite(cli.lr) or cli.lr <= 0:
        parser.error("invalid pilot size/epochs/lr")
    cli.stage = "fit"
    prepared = parent.prepare(cli)
    args, _, _, _, profile, signature = prepared
    job = parent.selected_job(prepared)
    a, root = job["a"], Path(args.out_root)
    p = job["identity"]["input_protocol"]
    split_path = root / "capacity" / cli.model / "split.json"
    split = nm.read_json(split_path)
    if not set(split["train_ids"]).isdisjoint(split["val_ids"]):
        raise ValueError("training and validation overlap")
    if (max(cli.n_oracle_images, cli.n_new_visited_images) > len(split["train_ids"]) or
            cli.n_old_visited_images > len(split["dagger_ids"])):
        raise ValueError("pilot exceeds saved training IDs")
    references = []
    for phase, ids in (("oracle", split["train_ids"][:cli.n_oracle_images]),
                       ("visited", split["dagger_ids"][:cli.n_old_visited_images])):
        for index in ids:
            for step in range(a.steps):
                path = root / "capacity" / cli.model / phase / f"sample{index:05d}_step{step}.pt"
                references.append({"path": str(path), "sha256": core.sha(path), "idx": index, "step": step})
    out_root = Path(cli.out_root) if cli.out_root else root / "optional_moves_pilot_v1"
    out = out_root / cli.model
    if out.resolve() in (root.resolve(), (root / "heads" / cli.model).resolve(), (root / "capacity" / cli.model).resolve()):
        raise ValueError("use a separate pilot output directory")
    identity = {"format": VERSION, "source_sha256": core.sha(__file__),
                "parent_controller_sha256": core.sha(parent.__file__), "experiment": signature,
                "parent_actor": job["signature"], "split_sha256": core.sha(split_path), "saved_states": references,
                "new_rollout_ids": split["train_ids"][:cli.n_new_visited_images], "validation_ids": split["val_ids"],
                "fractions": FRACTIONS, "base_epochs": cli.base_epochs, "dagger_epochs": cli.dagger_epochs,
                "lr": cli.lr, "selection_rule": "mean min(spike_ratio,synops_ratio) minus mean positive adjacent-rho drops",
                "saved_label_rule": "stored half-precision normalized teacher field and frozen actor ranking; finite verified plans",
                "new_dagger_rule": "current student rollout; current SynOps input gradient and current actor ranking; finite verified plans",
                "context": "same scheduled per-step quotas; unused moves are not redistributed",
                "test_access": False, "victim_parameter_training": False,
                "student_guarantee": "no guarantee of measured gain or cross-rho monotonicity"}
    # JSON round-trip types: keep tuple/list equality stable across restarts.
    identity["fractions"] = list(FRACTIONS)
    meta = out / "identity.json"
    if meta.exists():
        if nm.read_json(meta) != identity:
            raise ValueError("pilot identity changed; preserve this run and use a new output root")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("pilot output exists without identity")
        out.mkdir(parents=True, exist_ok=True)
        core.atomic_json(meta, identity)
    if (out / "done.json").exists():
        nm.frozen.verify_signature(job)
        print("[optional pilot] Already complete: " + str(out / "validation.csv"), flush=True)
        return
    dataset = core.make_dataset(a, train=True)
    if nm.split_for(a, dataset) != split:
        raise ValueError("original training split/data changed")
    torch.manual_seed(a.seed)
    base = heads.load_actor(job["best"], a.device, job["identity"])
    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = heads.WorkloadMeter(victim)
    paths = label_saved(a, victim, meter, base, references, p, out / "verified_saved")
    actor = OptionalHeads(base).to(a.device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=cli.lr)
    last = out / "last.pt"
    if last.exists():
        saved = torch.load(last, map_location=a.device, weights_only=False)
        if saved["identity"] != identity:
            raise ValueError("pilot resume identity differs")
        actor.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
    else:
        _, summary = validate(a, victim, meter, actor, dataset, split["val_ids"])
        score, drops = validation_score(summary)
        log = [{"model": cli.model, "epoch": 0, "phase": "original_actor", "score": score,
                "spike_drop": drops[0], "synops_drop": drops[1], **r} for r in summary]
        saved = {"identity": identity, "epoch": 0, "model": actor.state_dict(), "optimizer": optimizer.state_dict(),
                 "best_state": cpu_state(actor), "best_epoch": 0, "best_score": score, "log": log, "training": []}
        core.atomic_save(last, saved)
    # last.pt is authoritative; regenerate best.pt after an interrupted two-file save.
    def publish_best(state):
        core.atomic_save(out / "best.pt", best_blob(identity, state["best_state"], state["best_epoch"], state["best_score"], actor))
        core.write_csv(out / "validation.csv", state["log"])
        core.write_csv(out / "training.csv", state["training"])
    publish_best(saved)
    new_paths = None
    total_epochs = cli.base_epochs + cli.dagger_epochs
    for epoch in range(saved["epoch"] + 1, total_epochs + 1):
        phase = "verified_saved" if epoch <= cli.base_epochs else "new_dagger"
        if phase == "new_dagger" and new_paths is None:
            rollout_path = out / "rollout.pt"
            if not rollout_path.exists():
                core.atomic_save(rollout_path, best_blob(identity, saved["best_state"], saved["best_epoch"], saved["best_score"], actor))
            rollout, blob = load_pilot(rollout_path, base, identity, a.device)
            if blob["epoch"] > cli.base_epochs:
                raise ValueError("DAgger rollout must be frozen before its extra fitting epochs")
            new_paths = collect_visited(a, victim, meter, rollout, dataset, identity["new_rollout_ids"],
                                        out / "new_visited", core.sha(rollout_path))
            del rollout
        # Cache this small pilot aggregate in RAM instead of re-reading Drive every update.
        records = [torch.load(path, map_location="cpu", weights_only=False) for path in paths + (new_paths or [])]
        order = list(range(len(records)))
        random.Random(a.seed + epoch).shuffle(order)
        actor.train()
        stats = []
        started = time.monotonic()
        for position, index in enumerate(order, 1):
            record = records[index]
            output = actor(*tensors(record, a.device))
            loss, row = decision_loss(output, record, a)
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite optional-decision loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            stats.append(row)
            if position % 32 == 0 or position == len(order):
                print(f"[optional pilot] epoch {epoch}/{total_epochs} {phase}: {position}/{len(order)}, "
                      f"elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
        _, summary = validate(a, victim, meter, actor, dataset, split["val_ids"])
        score, drops = validation_score(summary)
        saved["log"].extend({"model": cli.model, "epoch": epoch, "phase": phase, "score": score,
                             "spike_drop": drops[0], "synops_drop": drops[1], **r} for r in summary)
        saved["training"].append({"epoch": epoch, "phase": phase,
                                  **{key: core.finite_mean(r[key] for r in stats) for key in stats[0]}})
        if score > saved["best_score"]:
            saved.update(best_score=score, best_epoch=epoch, best_state=cpu_state(actor))
        saved.update(epoch=epoch, model=actor.state_dict(), optimizer=optimizer.state_dict())
        core.atomic_save(last, saved)
        publish_best(saved)
        nm.frozen.verify_signature(job)
        print(f"[optional pilot] validation score={score:.6f}, selected epoch={saved['best_epoch']}", flush=True)
    if new_paths is None:
        # Recovery if the final epoch was saved but the completion report was not.
        rollout_path = out / "rollout.pt"
        rollout, blob = load_pilot(rollout_path, base, identity, a.device)
        if blob["epoch"] > cli.base_epochs:
            raise ValueError("invalid saved rollout epoch")
        new_paths = collect_visited(a, victim, meter, rollout, dataset, identity["new_rollout_ids"],
                                    out / "new_visited", core.sha(rollout_path))
        del rollout
    teacher_rows = []
    for path in paths + (new_paths or []):
        record = torch.load(path, map_location="cpu", weights_only=False)
        measured = record["teacher_measurement"]
        teacher_rows.append({"collection": record["collection"], "idx": record["idx"], "rho": record["rho"],
                             "step": record["step"], "action_class": record["action_class"],
                             "selected_fraction": FRACTIONS[record["action_class"]],
                             "selected_moves": measured["selected_moves"], "candidate_forwards": measured["candidate_forwards"],
                             "teacher_backward": record["teacher_backward"],
                             "delta_spikes": measured["after"]["spikes"] - measured["before"]["spikes"],
                             "delta_synops": measured["after"]["synops"] - measured["before"]["synops"]})
    core.write_csv(out / "teacher_labels.csv", teacher_rows)
    nm.frozen.verify_signature(job)
    core.atomic_json(out / "done.json", {"identity": identity, "best_epoch": saved["best_epoch"],
                                          "best_score": saved["best_score"], "test_evaluated": False})
    print("[optional pilot] TRAIN validation only. Complete: " + str(out / "validation.csv"), flush=True)


if __name__ == "__main__":
    main()
