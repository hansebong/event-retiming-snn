"""Actor-anchored, batch-corrected full-quota teacher and short DAgger pilot.

Common rules for all three saved N-MNIST model profiles. Warm-start the latest
completed fullquota pilot; keep PlanHeads, heads.attack, schedule and constraints.
Generate new source AND destination sets with a joint clean-normalized workload
gradient. Recompute it after a tentative whole-batch move and replan at the
original state using the averaged field. Verify complete suffix endpoints and
retain the guiding actor path unless neither workload decreases. This does not
guarantee cross-rho monotonicity, student improvement or equal model gains.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import random
import time

if __name__ == "__main__":
    print("[batch corrected] TRAIN-only teacher repair and warm-start DAgger; unchanged attack runtime.", flush=True)

import eval_fullquota_dagger_subset as previous

fit, parent, nm, core, torch, heads = (previous.fit, previous.parent, previous.nm,
                                     previous.core, previous.torch, previous.heads)
VERSION = "actor-anchored-batch-corrected-dagger-v1"


class Oracle(fit.teacher.Oracle):
    def __init__(self, victim, meter, guide):
        super().__init__(victim, meter)
        self.guide = guide.eval()
        self.states, self.joint_gradients = {}, {}
        self.guide_forwards = 0

    @torch.no_grad()
    def state(self, x):
        key = fit.teacher.input_sha(x)
        if key not in self.states:
            self.forwards += 1
            value = heads.extract_state(self.victim, self.meter, x)
            self.states[key] = value
            self.measured[key] = {"spikes": float(value["spikes"][0]), "synops": float(value["synops"][0]),
                                  "pred": int(value["logits"].argmax(1)[0])}
        return self.states[key]

    def joint_field(self, x, clean):
        key = fit.teacher.input_sha(x)
        if key not in self.joint_gradients:
            self.forwards += 1
            self.backward += 1
            with torch.enable_grad():
                variable = x.detach().clone().requires_grad_(True)
                with self.meter.record():
                    self.victim(variable)
                    objective = .5*(self.meter.spikes.sum()/clean["spikes"]
                                    + self.meter.synops.sum()/clean["synops"])
                gradient = torch.autograd.grad(objective, variable)[0].detach()
            if not bool(torch.isfinite(gradient).all()):
                raise ValueError("nonfinite joint workload gradient")
            self.joint_gradients[key] = gradient
        return self.joint_gradients[key]


@torch.no_grad()
def search(a, oracle, first, current, rho, start_step=0):
    clean = oracle.observe(first)
    if min(clean["spikes"], clean["synops"]) <= 0 or not 0 <= start_step < a.steps:
        raise ValueError("invalid clean normalizers/suffix")
    anchor = {"x": current, "actual": oracle.observe(current), "path": []}
    beam, leaves = [anchor], []
    for step in range(start_step, a.steps):
        k, context = core.schedule(first, rho, step, a.steps)
        children, next_anchor = {}, None
        for node in beam:
            x = node["x"]
            state = oracle.state(x)
            oracle.guide_forwards += 1
            q, residual = oracle.guide(x, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])
            actor_plan = heads.actor_plan(x[0], q[0], residual[0], k, a.max_dt)
            cap = fit.teacher.capacity.minimum_capacity_cap(x, k)
            initial = oracle.joint_field(x, clean)
            predictor = core.rt.plan_greedy(x[0], initial[0], k, cap, max_dt=a.max_dt)
            fit.validate_plan(x[0], predictor, k, a.max_dt)
            tentative = core.rt.apply_plan(x[0], predictor).unsqueeze(0)
            core.rt.check_retiming(first, tentative)
            corrected = (initial + oracle.joint_field(tentative, clean)) / 2
            correction = core.rt.plan_greedy(x[0], corrected[0], k, cap, max_dt=a.max_dt)
            options = (("guide_actor", actor_plan, q), ("joint_before", predictor, initial),
                       ("batch_corrected", correction, corrected))
            for kind, plan, field in options:
                fit.validate_plan(x[0], plan, k, a.max_dt)
                after = core.rt.apply_plan(x[0], plan).unsqueeze(0)
                core.rt.check_retiming(first, after)
                actual = oracle.observe(after)
                action = {"x": x, "plan": tuple(v.detach().cpu().clone() for v in plan),
                          "field_score": field, "field": kind, "step": step, "k": k,
                          "context": context, "source_cap": cap, "actual_after": actual,
                          "input_before_sha256": fit.teacher.input_sha(x),
                          "input_after_sha256": fit.teacher.input_sha(after)}
                child = {"x": after, "actual": actual, "path": node["path"]+[action]}
                children.setdefault(fit.teacher.input_sha(after), child)
                if node is anchor and kind == "guide_actor":
                    next_anchor = child
        if next_anchor is None:
            raise AssertionError("guiding actor path was lost")
        children[fit.teacher.input_sha(next_anchor["x"])] = next_anchor
        leaves, anchor = list(children.values()), next_anchor
        alternatives = [n for n in leaves if fit.teacher.input_sha(n["x"]) != fit.teacher.input_sha(anchor["x"])]
        beam = [anchor] + sorted(alternatives, key=lambda n: fit.teacher.rank(n, clean), reverse=True)[:1]
    # Exact original actor wins ties; include only endpoints dominating it.
    candidates = [anchor] + [n for n in leaves if n is not anchor and fit.teacher.no_worse(n, anchor)]
    chosen = max(candidates, key=lambda n: fit.teacher.rank(n, clean))
    expected = sum(core.schedule(first, rho, s, a.steps)[0] for s in range(start_step, a.steps))
    if sum(int(r["plan"][2].sum()) for r in chosen["path"]) != expected:
        raise AssertionError("teacher did not spend original suffix quotas")
    return chosen, anchor, clean


@torch.no_grad()
def collect(a, victim, meter, guide, dataset, ids, directory, identity, rollout_sha=None):
    directory.mkdir(parents=True, exist_ok=True)
    paths, started = [], time.monotonic()
    guide.eval()
    collection = "teacher_path" if rollout_sha is None else "student_visited"
    for position, index in enumerate(ids):
        x, label = dataset[index]
        rho = a.rho_values[position % len(a.rho_values)]
        checksum, path = fit.teacher.input_sha(x), directory / f"sample{index:05d}.pt"
        if path.exists():
            blob = torch.load(path, map_location="cpu", weights_only=False)
            if (blob["identity"] != identity or blob["idx"] != index or blob["label"] != int(label) or
                    blob["input_sha256"] != checksum or blob["rho"] != rho or blob["rollout_sha256"] != rollout_sha):
                raise ValueError("saved collection identity differs")
        else:
            first = x.unsqueeze(0).to(a.device).float()
            oracle = Oracle(victim, meter, guide)
            records, endpoints = [], []
            if rollout_sha is None:
                chosen, anchor, clean = search(a, oracle, first, first, rho)
                for action in chosen["path"]:
                    records.append(fit.state_record(action, oracle.state(action["x"]), index, label, rho, collection))
                endpoints.append({"start_step": 0, "chosen": chosen["actual"], "anchor": anchor["actual"], "clean": clean})
            else:
                current = first.clone()
                for step in range(a.steps):
                    state = oracle.state(current)
                    k, context = core.schedule(first, rho, step, a.steps)
                    oracle.guide_forwards += 1
                    q, residual = guide(current, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])
                    plan = heads.actor_plan(current[0], q[0], residual[0], k, a.max_dt)
                    fit.validate_plan(current[0], plan, k, a.max_dt)
                    after = core.rt.apply_plan(current[0], plan).unsqueeze(0)
                    chosen, anchor, clean = search(a, oracle, first, current, rho, step)
                    record = fit.state_record(chosen["path"][0], state, index, label, rho, collection)
                    record["student_after_sha256"] = fit.teacher.input_sha(after)
                    records.append(record)
                    endpoints.append({"start_step": step, "chosen": chosen["actual"], "anchor": anchor["actual"], "clean": clean})
                    current = after
                    core.rt.check_retiming(first, current)
            blob = {"identity": identity, "idx": index, "label": int(label), "rho": rho,
                    "input_sha256": checksum, "rollout_sha256": rollout_sha, "collection": collection,
                    "records": records, "endpoints": endpoints, "offline_forwards": oracle.forwards,
                    "offline_backward": oracle.backward, "offline_selector_forwards": oracle.guide_forwards}
            core.atomic_save(path, blob)
        paths.append(path)
        print(f"[batch corrected] {collection} saved {position+1}/{len(ids)}; "
              f"F={blob['offline_forwards']} B={blob['offline_backward']}; "
              f"elapsed={(time.monotonic()-started)/60:.1f} min", flush=True)
    return paths


def blob_for(actor, state, identity, epoch, score):
    return {**fit.actor_blob(identity, state, epoch, score, actor), "training_variant": VERSION}


def publish(out, saved, actor):
    core.atomic_save(out / "best.pt", blob_for(actor, saved["best_state"], saved["identity"], saved["best_epoch"], saved["best_score"]))
    core.write_csv(out / "validation.csv", saved["log"])
    core.write_csv(out / "training.csv", saved["training"])
    rows = []
    for description, epoch in (("before", 0), ("selected", saved["best_epoch"])):
        rows.extend({"comparison": description, **r} for r in saved["log"] if r["epoch"] == epoch)
    core.write_csv(out / "selected_validation.csv", rows)


def has_training_gain(rows):
    return any(row["spike_gain_pp"] > 0 for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--model", choices=("vgg", "simple", "resnet"), default="vgg")
    parser.add_argument("--fit_root")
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
            or not math.isfinite(cli.lr) or cli.lr <= 0 or not math.isfinite(cli.mse_weight) or cli.mse_weight < 0):
        parser.error("invalid training settings")
    cli.stage = "evaluate"
    prepared = parent.prepare(cli)
    args, _, _, _, _, signature = prepared
    _, job, _, provenance = previous.pilot_job(prepared, cli.fit_root)
    root, a = Path(args.out_root), job["a"]
    split_path = root / "capacity" / cli.model / "split.json"
    split = nm.read_json(split_path)
    if (cli.n_teacher_images > len(split["train_ids"]) or cli.n_dagger_images > len(split["dagger_ids"])
            or not set(split["train_ids"]).isdisjoint(split["val_ids"])):
        raise ValueError("invalid training subset")
    out = (Path(cli.out_root) if cli.out_root else root / "batch_corrected_dagger_v1") / cli.model
    identity = {"format": VERSION, "source_sha256": core.sha(__file__), "experiment": signature,
                "parent_selected": job["signature"], "parent_provenance": provenance,
                "helpers_sha256": {Path(m.__file__).name: core.sha(m.__file__) for m in (previous, fit, core, heads, fit.teacher)},
                "split_sha256": core.sha(split_path), "teacher_ids": split["train_ids"][:cli.n_teacher_images],
                "dagger_ids": split["dagger_ids"][:cli.n_dagger_images], "val_ids": split["val_ids"],
                "base_epochs": cli.base_epochs, "dagger_epochs": cli.dagger_epochs, "lr": cli.lr, "mse_weight": cli.mse_weight,
                "teacher": "actor anchor + joint-before + batch-corrected; beam2; endpoint Pareto filter",
                "joint_objective": "0.5*(spikes/clean_spikes + synops/clean_synops)",
                "training_gate": "at least one TRAIN teacher endpoint strictly improves spikes over guiding actor",
                "selection": "unchanged core.validation_score; epoch0 included",
                "runtime": "unchanged heads.attack/actor_plan/PlanHeads/quotas; no model-specific layer weights",
                "test_access": False, "victim_parameter_training": False}
    meta = out / "identity.json"
    if out.exists() and any(out.iterdir()) and not meta.exists():
        raise ValueError("output exists without identity")
    previous.subset.save_or_match(meta, identity)
    if (out / "done.json").exists():
        done = nm.read_json(out / "done.json")
        if done["identity"] != identity or done["best_sha256"] != core.sha(out / "best.pt"):
            raise ValueError("completed pilot changed")
        print("[batch corrected] Already complete: " + str(out / "selected_validation.csv"), flush=True)
        return
    dataset = core.make_dataset(a, train=True)
    if nm.split_for(a, dataset) != split:
        raise ValueError("TRAIN split changed")
    torch.manual_seed(a.seed)
    actor = heads.load_actor(job["best"], a.device, job["identity"])
    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = heads.WorkloadMeter(victim)
    try:
        paths = collect(a, victim, meter, actor, dataset, identity["teacher_ids"], out / "teacher_paths", identity)
        teacher_rows = []
        for path in paths:
            value = torch.load(path, map_location="cpu", weights_only=False)
            endpoint = value["endpoints"][0]
            teacher_rows.append({"idx": value["idx"], "rho": value["rho"],
                "spike_gain_pp": 100*(endpoint["chosen"]["spikes"]-endpoint["anchor"]["spikes"])/endpoint["clean"]["spikes"],
                "synops_gain_pp": 100*(endpoint["chosen"]["synops"]-endpoint["anchor"]["synops"])/endpoint["clean"]["synops"]})
        core.write_csv(out / "train_teacher_gains.csv", teacher_rows)
        useful = has_training_gain(teacher_rows)
        optimizer = torch.optim.Adam(actor.parameters(), lr=cli.lr)
        last = out / "last.pt"
        if last.exists():
            saved = torch.load(last, map_location=a.device, weights_only=False)
            if saved["identity"] != identity:
                raise ValueError("resume identity differs")
            actor.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
        else:
            _, summary = heads.evaluate(a, victim, meter, actor, dataset, split["val_ids"])
            score, drop = core.validation_score(summary)
            log = [{"model": cli.model, "epoch": 0, "phase": "parent", "score": score, "drop": drop,
                    **r, "victim_backward": 0, "selector_forwards": a.steps} for r in summary]
            saved = {"identity": identity, "epoch": 0, "model": fit.cpu_state(actor), "optimizer": optimizer.state_dict(),
                     "best_state": fit.cpu_state(actor), "best_epoch": 0, "best_score": score, "log": log, "training": []}
            core.atomic_save(last, saved)
        publish(out, saved, actor)
        total = cli.base_epochs + cli.dagger_epochs if useful else 0
        visited_paths = None
        for epoch in range(saved["epoch"]+1, total+1):
            phase = "teacher_fit" if epoch <= cli.base_epochs else "dagger_fit"
            if phase == "dagger_fit" and visited_paths is None:
                rollout_path = out / "rollout.pt"
                if not rollout_path.exists():
                    core.atomic_save(rollout_path, blob_for(actor, saved["best_state"], identity, saved["best_epoch"], saved["best_score"]))
                blob = torch.load(rollout_path, map_location="cpu", weights_only=False)
                if blob["identity"] != identity or blob["epoch"] > cli.base_epochs:
                    raise ValueError("invalid frozen DAgger guide")
                guide = heads.load_actor(rollout_path, a.device, identity)
                visited_paths = collect(a, victim, meter, guide, dataset, identity["dagger_ids"], out / "student_visited",
                                        identity, core.sha(rollout_path))
                del guide
            records = [r for path in paths+(visited_paths or [])
                       for r in torch.load(path, map_location="cpu", weights_only=False)["records"]]
            order = list(range(len(records)))
            random.Random(a.seed+epoch).shuffle(order)
            torch.manual_seed(a.seed+epoch)
            actor.train()
            stats = []
            for position, index in enumerate(order, 1):
                record = records[index]
                loss, row = fit.decision_loss(actor(*fit.inputs(record, a.device)), record, a, cli.mse_weight)
                if not bool(torch.isfinite(loss)):
                    raise ValueError("nonfinite action loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                stats.append(row)
                if position % cli.log_every == 0 or position == len(order):
                    print(f"[batch corrected] epoch {epoch}/{total} {phase} {position}/{len(order)}", flush=True)
            _, summary = heads.evaluate(a, victim, meter, actor, dataset, split["val_ids"])
            score, drop = core.validation_score(summary)
            saved["log"].extend({"model": cli.model, "epoch": epoch, "phase": phase, "score": score, "drop": drop,
                                  **r, "victim_backward": 0, "selector_forwards": a.steps} for r in summary)
            saved["training"].append({"epoch": epoch, "phase": phase,
                                      **{key: core.finite_mean(r[key] for r in stats) for key in stats[0]}})
            if score > saved["best_score"]:
                saved.update(best_score=score, best_epoch=epoch, best_state=fit.cpu_state(actor))
            saved.update(epoch=epoch, model=fit.cpu_state(actor), optimizer=optimizer.state_dict())
            core.atomic_save(last, saved)
            publish(out, saved, actor)
            nm.frozen.verify_signature(job)
            print(f"[batch corrected] validation score={score:.6f}, selected epoch={saved['best_epoch']}", flush=True)
        costs = []
        for collection, ids in (("teacher_paths", identity["teacher_ids"]),
                                ("student_visited", identity["dagger_ids"] if useful else [])):
            for index in ids:
                value = torch.load(out / collection / f"sample{index:05d}.pt", map_location="cpu", weights_only=False)
                if value["identity"] != identity or len(value["records"]) != a.steps:
                    raise ValueError("incomplete collection at completion")
                costs.append({"collection": value["collection"], "idx": index, "rho": value["rho"],
                              **{key: value[key] for key in ("offline_forwards", "offline_backward", "offline_selector_forwards")}})
        core.write_csv(out / "collection_costs.csv", costs)
        nm.frozen.verify_signature(job)
        core.atomic_json(out / "done.json", {"identity": identity, "best_epoch": saved["best_epoch"],
            "best_score": saved["best_score"], "best_sha256": core.sha(out / "best.pt"),
            "trained": useful, "test_evaluated": False})
        print("[batch corrected] " + ("Fit complete" if useful else "No TRAIN spike improvement; fitting skipped")
              + ": " + str(out / "selected_validation.csv"), flush=True)
    finally:
        del actor, victim, meter, dataset
        if str(a.device).startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
