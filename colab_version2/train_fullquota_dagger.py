"""Warm-start original PlanHeads with full-quota verified teacher actions.

One common teacher/loss/DAgger rule for resnet, vgg, and simple. The CLI binds
to the saved N-MNIST experiment; collection and training functions themselves
are dataset/model agnostic. No victim training, optional head, prefix feedback,
test access, or change to heads.attack/actor_plan. Offline teacher search and
training are a NEW recipe; deployment uses the existing four-step actor.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import time

if __name__ == "__main__":
    print("[fullquota fit] Original actor architecture/runtime; TRAIN data only.", flush=True)

import probe_fullquota_teacher as teacher
import torch.nn.functional as F

parent, nm, core, torch, heads = teacher.parent, teacher.nm, teacher.core, teacher.torch, teacher.heads
VERSION = "fullquota-action-dagger-pilot-v1"


@torch.no_grad()
def search_remaining(a, oracle, first, current, rho, start_step=0):
    """Same teacher as the validated probe, extended to scheduled suffixes.

Keep ORIGINAL first-input quotas/normalizers when labelling a visited state.
Each proposal spends the full scheduled quota. Intermediate losses are allowed;
only complete suffix endpoints are compared. No clean/prefix/noop substitution.
"""
    clean = oracle.observe(first)
    if min(clean["spikes"], clean["synops"]) <= 0 or not 0 <= start_step < a.steps:
        raise ValueError("invalid clean normalizer/search suffix")
    anchor = {"x": current, "actual": oracle.observe(current), "path": []}
    beam, leaves = [anchor], []
    for step in range(start_step, a.steps):
        k, context = core.schedule(first, rho, step, a.steps)
        children, next_anchor = {}, None
        for node in beam:
            x = node["x"]
            cap = teacher.capacity.minimum_capacity_cap(x, k)
            for kind, field in oracle.fields(x).items():
                plan = core.rt.plan_greedy(x[0], field[0], k, cap, max_dt=a.max_dt)
                validate_plan(x[0], plan, k, a.max_dt)
                after = core.rt.apply_plan(x[0], plan).unsqueeze(0)
                core.rt.check_retiming(first, after)
                actual = oracle.observe(after)
                action = {"x": x, "plan": tuple(v.detach().cpu().clone() for v in plan),
                          "field_score": field, "field": kind, "step": step, "k": k,
                          "context": context, "source_cap": cap, "actual_after": actual,
                          "input_before_sha256": teacher.input_sha(x),
                          "input_after_sha256": teacher.input_sha(after)}
                child = {"x": after, "actual": actual, "path": node["path"] + [action]}
                children.setdefault(teacher.input_sha(after), child)
                if node is anchor and kind == "synops":
                    next_anchor = child
        if next_anchor is None:
            raise AssertionError("original teacher path lost")
        children[teacher.input_sha(next_anchor["x"])] = next_anchor
        leaves, anchor = list(children.values()), next_anchor
        others = [n for n in leaves if teacher.input_sha(n["x"]) != teacher.input_sha(anchor["x"])]
        beam = [anchor] + sorted(others, key=lambda n: teacher.rank(n, clean), reverse=True)[:1]
    chosen = max((n for n in leaves if teacher.no_worse(n, anchor)), key=lambda n: teacher.rank(n, clean))
    expected = sum(core.schedule(first, rho, s, a.steps)[0] for s in range(start_step, a.steps))
    if sum(int(action["plan"][2].sum()) for action in chosen["path"]) != expected:
        raise AssertionError("teacher suffix did not spend the unchanged remaining quotas")
    return chosen, anchor


@torch.no_grad()
def validate_plan(x, plan, k, max_dt):
    src, dst, amount = [v.to(x.device).long() for v in plan]
    if not (len(src) == len(dst) == len(amount)) or int(amount.sum()) != int(k):
        raise ValueError("action label must spend exactly its original step quota")
    if not src.numel():
        return
    if (bool((src < 0).any()) or bool((dst < 0).any()) or
            bool((src >= x.numel()).any()) or bool((dst >= x.numel()).any()) or
            bool((amount <= 0).any()) or src.unique().numel() != src.numel()):
        raise ValueError("invalid action indices/amounts")
    sites = x[0].numel()
    distance = (src // sites - dst // sites).abs()
    if bool((src % sites != dst % sites).any()) or bool((distance == 0).any()):
        raise ValueError("action changed site/polarity or did not move in time")
    if max_dt > 0 and bool((distance > max_dt).any()):
        raise ValueError("action exceeds current-time max_dt")
    cap = teacher.capacity.minimum_capacity_cap(x, k)
    if bool((amount > x.flatten()[src].round().long().clamp(max=cap)).any()):
        raise ValueError("action exceeds source capacity")


def inputs(record, device):
    x, stem, glob, deep, context = [record[key].unsqueeze(0).to(device).float()
                                    for key in ("x", "stem", "glob", "deep", "context")]
    return x, stem, core.conditioned_glob(glob, context), deep


def state_record(action, state, index, label, rho, collection):
    x = action["x"]
    record = {"x": x[0].detach().cpu().to(torch.int32), "plan": action["plan"],
              "target": teacher.normalize_target(action["field_score"], x)[0].detach().cpu().float(),
              "idx": int(index), "label": int(label), "rho": float(rho), "step": action["step"],
              "k": action["k"], "context": torch.tensor(action["context"]), "field": action["field"],
              "source_cap": action["source_cap"], "collection": collection,
              "input_before_sha256": action["input_before_sha256"],
              "teacher_after_sha256": action["input_after_sha256"]}
    for key in ("stem", "glob", "deep"):
        value = state[key][0].detach().cpu()
        record[key] = value.float() if key == "glob" else value.half()
    for key in ("target", "stem", "glob", "deep"):
        if not bool(torch.isfinite(record[key]).all()):
            raise ValueError("nonfinite training feature: " + key)
    return record


@torch.no_grad()
def collect(a, victim, meter, dataset, ids, directory, identity, actor=None, actor_sha=None):
    """Commit all four states of an image atomically; resume completed images.

With actor=None, follow the searched full teacher path. With actor supplied,
follow ONLY its original full-quota actions and label each visited state with
the first action of a newly verified remaining-horizon teacher suffix.
"""
    directory.mkdir(parents=True, exist_ok=True)
    bundles, started = [], time.monotonic()
    collection = "teacher_path" if actor is None else "student_visited"
    if actor is not None:
        actor.eval()
    for position, index in enumerate(ids):
        x, label = dataset[index]
        rho = a.rho_values[position % len(a.rho_values)]
        checksum = teacher.input_sha(x)
        path = directory / f"sample{index:05d}.pt"
        if path.exists():
            bundle = torch.load(path, map_location="cpu", weights_only=False)
            if (bundle["identity"] != identity or bundle["idx"] != index or
                    bundle["first_input_sha256"] != checksum or bundle["label"] != int(label) or
                    bundle["rho"] != rho or bundle["rollout_sha256"] != actor_sha or
                    bundle["collection"] != collection or len(bundle["records"]) != a.steps):
                raise ValueError("saved training trajectory identity differs")
        else:
            first = x.unsqueeze(0).to(a.device).float()
            oracle = teacher.Oracle(victim, meter)
            records, outcomes = [], []
            if actor is None:
                chosen, anchor = search_remaining(a, oracle, first, first, rho)
                for action in chosen["path"]:
                    state = heads.extract_state(victim, meter, action["x"])
                    records.append(state_record(action, state, index, label, rho, collection))
                outcomes.append({"start_step": 0, "chosen": chosen["actual"], "anchor": anchor["actual"]})
            else:
                current = first.clone()
                for step in range(a.steps):
                    state = heads.extract_state(victim, meter, current)
                    k, context = core.schedule(first, rho, step, a.steps)
                    q, r = actor(current, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])
                    student_plan = heads.actor_plan(current[0], q[0], r[0], k, a.max_dt)
                    validate_plan(current[0], student_plan, k, a.max_dt)
                    after = core.rt.apply_plan(current[0], student_plan).unsqueeze(0)
                    chosen, anchor = search_remaining(a, oracle, first, current, rho, step)
                    record = state_record(chosen["path"][0], state, index, label, rho, collection)
                    record["student_after_sha256"] = teacher.input_sha(after)
                    records.append(record)
                    outcomes.append({"start_step": step, "chosen": chosen["actual"], "anchor": anchor["actual"]})
                    current = after
                    core.rt.check_retiming(first, current)
            bundle = {"identity": identity, "collection": collection, "idx": int(index), "label": int(label),
                      "rho": rho, "first_input_sha256": checksum, "rollout_sha256": actor_sha,
                      "records": records, "teacher_suffix_endpoints": outcomes,
                      "offline_search_forwards": oracle.forwards, "offline_search_backward": oracle.backward,
                      "feature_forwards": a.steps, "collection_selector_forwards": 0 if actor is None else a.steps}
            core.atomic_save(path, bundle)
        bundles.append(path)
        print(f"[fullquota fit] {collection} saved {position+1}/{len(ids)}: "
              f"teacher F={bundle['offline_search_forwards']} B={bundle['offline_search_backward']}; "
              f"elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
    return bundles


def decision_loss(outputs, record, a, mse_weight):
    """Supervise the stored chosen action; NEVER regenerate it from a half field."""
    destination, source = outputs
    x = record["x"].unsqueeze(0).to(destination.device).float()
    validate_plan(x[0], record["plan"], record["k"], a.max_dt)
    src, dst, amount = [v.to(destination.device).long() for v in record["plan"]]
    _, priority = heads.destination_and_priority(destination[0], source[0], a.max_dt)
    eligible = (x[0].reshape_as(priority) > 0) & torch.isfinite(priority)
    positive = torch.zeros_like(eligible).flatten()
    positive[src] = True
    positive = positive.reshape_as(eligible) & eligible
    negative = eligible & ~positive
    zero = destination.sum() * 0 + source.sum() * 0
    source_terms = []
    if bool(positive.any()):
        source_terms.append(F.softplus(-priority[positive]).mean())
    if bool(negative.any()):
        source_terms.append(F.softplus(priority[negative]).mean())
    source_loss = torch.stack(source_terms).mean() if source_terms else zero
    destination_loss = zero
    if src.numel():
        length, sites = x.shape[1], x[0, 0].numel()
        source_t, site, dest_t = src // sites, src % sites, dst // sites
        logits = destination[0].reshape(length, -1)[:, site].transpose(0, 1)
        distance = (torch.arange(length, device=x.device)[None] - source_t[:, None]).abs()
        allowed = distance > 0
        if a.max_dt > 0:
            allowed &= distance <= a.max_dt
        ce = F.cross_entropy(logits.masked_fill(~allowed, float("-inf")), dest_t, reduction="none")
        destination_loss = (ce * amount.float()).sum() / amount.sum().clamp_min(1)
    target = record["target"].unsqueeze(0).to(destination.device).float()
    mse = heads.masked_mse(destination, target, x)
    with torch.no_grad():
        predicted = heads.actor_plan(x[0], destination[0], source[0], record["k"], a.max_dt)
        overlap = heads.move_overlap((src, dst, amount), predicted, x[0])
    return source_loss + destination_loss + mse_weight * mse, {
        "source_loss": float(source_loss.detach()), "destination_loss": float(destination_loss.detach()),
        "mse": float(mse.detach()), "move_overlap": overlap}


def cpu_state(actor):
    return {key: value.detach().cpu().clone() for key, value in actor.state_dict().items()}


def actor_blob(identity, state, epoch, score, actor):
    return {"format": heads.VERSION, "training_variant": VERSION, "identity": identity,
            "state_dict": state, "epoch": epoch, "val_score": score,
            **{key: getattr(actor, key) for key in ("n_glob", "n_deep", "hidden", "wide_time")}}


def publish(out, saved, actor):
    core.atomic_save(out / "best.pt", actor_blob(saved["identity"], saved["best_state"],
                                                saved["best_epoch"], saved["best_score"], actor))
    core.write_csv(out / "validation.csv", saved["log"])
    core.write_csv(out / "training.csv", saved["training"])
    selected = []
    for description, epoch in (("before", 0), ("selected", saved["best_epoch"])):
        selected.extend({"comparison": description, **r} for r in saved["log"] if r["epoch"] == epoch)
    core.write_csv(out / "selected_validation.csv", selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--model", choices=("vgg", "simple", "resnet"), default="vgg")
    parser.add_argument("--out_root")
    parser.add_argument("--reference_capacity")
    parser.add_argument("--reference_heads")
    parser.add_argument("--n_teacher_images", type=int, default=18)
    parser.add_argument("--n_dagger_images", type=int, default=9)
    parser.add_argument("--base_epochs", type=int, default=3)
    parser.add_argument("--dagger_epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=.0001)
    parser.add_argument("--mse_weight", type=float, default=.1)
    parser.add_argument("--log_every", type=int, default=32)
    cli = parser.parse_args()
    if (min(cli.n_teacher_images, cli.n_dagger_images, cli.base_epochs, cli.dagger_epochs, cli.log_every) < 1
            or not math.isfinite(cli.lr) or cli.lr <= 0
            or not math.isfinite(cli.mse_weight) or cli.mse_weight < 0):
        parser.error("invalid pilot image/epoch/loss settings")
    cli.stage = "evaluate"
    prepared = parent.prepare(cli)
    args, _, _, _, _, signature = prepared
    job = parent.selected_job(prepared)
    a, root = job["a"], Path(args.out_root)
    split_path = root / "capacity" / cli.model / "split.json"
    split = nm.read_json(split_path)
    if (cli.n_teacher_images > len(split["train_ids"]) or cli.n_dagger_images > len(split["dagger_ids"])
            or not set(split["train_ids"]).isdisjoint(split["val_ids"])):
        raise ValueError("pilot exceeds saved training IDs or overlaps validation")
    out = (Path(cli.out_root) if cli.out_root else root / "fullquota_dagger_pilot_v1") / cli.model
    identity = {"format": VERSION, "source_sha256": core.sha(__file__), "experiment": signature,
                "helpers_sha256": {Path(module.__file__).name: core.sha(module.__file__)
                                   for module in (parent, core, heads, teacher, teacher.capacity)},
                "input_protocol": nm.read_json(root / "capacity" / cli.model / "protocol.json"),
                "parent_actor": job["signature"], "split_sha256": core.sha(split_path),
                "teacher_ids": split["train_ids"][:cli.n_teacher_images],
                "dagger_ids": split["dagger_ids"][:cli.n_dagger_images], "val_ids": split["val_ids"],
                "base_epochs": cli.base_epochs, "dagger_epochs": cli.dagger_epochs,
                "lr": cli.lr, "mse_weight": cli.mse_weight,
                "selection": "original core.validation_score: mean spike ratio minus positive adjacent rho drop",
                "teacher": "probe full-quota search; visited labels verify the remaining scheduled horizon",
                "student_runtime": "unchanged heads.attack, actor_plan, architecture, contexts and quotas",
                "victim_parameter_training": False, "test_access": False,
                "warning": "no guarantee of learned gain, cross-rho monotonicity or equal gains across architectures"}
    path = out / "identity.json"
    if path.exists():
        if nm.read_json(path) != identity:
            raise ValueError("pilot identity differs; preserve results and choose a new output root")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("pilot output exists without identity")
        out.mkdir(parents=True, exist_ok=True)
        core.atomic_json(path, identity)
    if (out / "done.json").exists():
        done = nm.read_json(out / "done.json")
        if (done["identity"] != identity or core.sha(out / "best.pt") != done["best_sha256"]):
            raise ValueError("completed pilot changed")
        nm.frozen.verify_signature(job)
        print("[fullquota fit] Already complete: " + str(out / "selected_validation.csv"), flush=True)
        return
    dataset = core.make_dataset(a, train=True)
    if nm.split_for(a, dataset) != split:
        raise ValueError("original training split/input protocol changed")
    torch.manual_seed(a.seed)
    actor = heads.load_actor(job["best"], a.device, job["identity"])
    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = heads.WorkloadMeter(victim)
    try:
        bundles = collect(a, victim, meter, dataset, identity["teacher_ids"], out / "teacher_paths", identity)
        optimizer = torch.optim.Adam(actor.parameters(), lr=cli.lr)
        last = out / "last.pt"
        if last.exists():
            saved = torch.load(last, map_location=a.device, weights_only=False)
            if saved["identity"] != identity:
                raise ValueError("pilot resume identity differs")
            actor.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
        else:
            _, summary = heads.evaluate(a, victim, meter, actor, dataset, split["val_ids"])
            score, drop = core.validation_score(summary)
            log = [{"model": cli.model, "epoch": 0, "phase": "original", "score": score, "drop": drop,
                    **r, "victim_backward": 0, "selector_forwards": a.steps,
                    "victim_forwards_total": a.steps+1} for r in summary]
            saved = {"identity": identity, "epoch": 0, "model": cpu_state(actor),
                     "optimizer": optimizer.state_dict(), "best_state": cpu_state(actor),
                     "best_epoch": 0, "best_score": score, "log": log, "training": []}
            core.atomic_save(last, saved)
        # last.pt is authoritative if interrupted between checkpoint/report writes.
        publish(out, saved, actor)
        visited_bundles = None
        total_epochs = cli.base_epochs + cli.dagger_epochs

        def visited():
            rollout_path = out / "rollout.pt"
            if not rollout_path.exists():
                core.atomic_save(rollout_path, actor_blob(identity, saved["best_state"], saved["best_epoch"],
                                                        saved["best_score"], actor))
            blob = torch.load(rollout_path, map_location="cpu", weights_only=False)
            if blob["identity"] != identity or blob["epoch"] > cli.base_epochs:
                raise ValueError("DAgger rollout must be frozen before extra DAgger fitting")
            rollout = heads.load_actor(rollout_path, a.device, identity)
            return collect(a, victim, meter, dataset, identity["dagger_ids"], out / "student_visited",
                           identity, rollout, core.sha(rollout_path))

        for epoch in range(saved["epoch"] + 1, total_epochs + 1):
            phase = "teacher_fit" if epoch <= cli.base_epochs else "dagger_fit"
            if phase == "dagger_fit" and visited_bundles is None:
                visited_bundles = visited()
            records = [record for path in bundles + (visited_bundles or [])
                       for record in torch.load(path, map_location="cpu", weights_only=False)["records"]]
            order = list(range(len(records)))
            random.Random(a.seed + epoch).shuffle(order)
            torch.manual_seed(a.seed + epoch)
            actor.train()
            stats, started = [], time.monotonic()
            for position, index in enumerate(order, 1):
                record = records[index]
                output = actor(*inputs(record, a.device))
                loss, values = decision_loss(output, record, a, cli.mse_weight)
                if not bool(torch.isfinite(loss)):
                    raise ValueError("nonfinite direct action loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                stats.append(values)
                if position % cli.log_every == 0 or position == len(order):
                    print(f"[fullquota fit] epoch {epoch}/{total_epochs} {phase}: {position}/{len(order)}; "
                          f"elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
            _, summary = heads.evaluate(a, victim, meter, actor, dataset, split["val_ids"])
            score, drop = core.validation_score(summary)
            saved["log"].extend({"model": cli.model, "epoch": epoch, "phase": phase, "score": score, "drop": drop,
                                  **r, "victim_backward": 0, "selector_forwards": a.steps,
                                  "victim_forwards_total": a.steps+1} for r in summary)
            saved["training"].append({"epoch": epoch, "phase": phase,
                                      **{key: core.finite_mean(r[key] for r in stats) for key in stats[0]}})
            if score > saved["best_score"]:
                saved.update(best_score=score, best_epoch=epoch, best_state=cpu_state(actor))
            saved.update(epoch=epoch, model=cpu_state(actor), optimizer=optimizer.state_dict())
            core.atomic_save(last, saved)
            publish(out, saved, actor)
            nm.frozen.verify_signature(job)
            print(f"[fullquota fit] validation score={score:.6f}, selected epoch={saved['best_epoch']}", flush=True)
        if visited_bundles is None:
            visited_bundles = visited()
        costs = []
        for path in bundles + visited_bundles:
            bundle = torch.load(path, map_location="cpu", weights_only=False)
            costs.append({"collection": bundle["collection"], "idx": bundle["idx"], "rho": bundle["rho"],
                          "records": len(bundle["records"]),
                          **{key: bundle[key] for key in ("offline_search_forwards", "offline_search_backward",
                                                        "feature_forwards", "collection_selector_forwards")}})
        core.write_csv(out / "collection_costs.csv", costs)
        nm.frozen.verify_signature(job)
        core.atomic_json(out / "done.json", {"identity": identity, "best_epoch": saved["best_epoch"],
                                              "best_score": saved["best_score"], "best_sha256": core.sha(out / "best.pt"),
                                              "test_evaluated": False})
        print("[fullquota fit] TRAIN validation complete: " + str(out / "selected_validation.csv"), flush=True)
    finally:
        del actor, meter, victim, dataset
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
