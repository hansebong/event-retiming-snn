
import argparse
from pathlib import Path

import train_preserved_actions as trainer

nm, core, heads, torch = trainer.nm, trainer.core, trainer.heads, trainer.torch
RHOS = (0.1, 0.2, 0.3)
# Each entry is (cumulative budget cap, rho given to the selector).
SCHEDULE = ((0.1, 0.1), (0.2, 0.2), (0.25, 0.3), (0.3, 0.3))


def measurement(state):
    return (int(state["logits"].argmax(1)[0]), float(state["spikes"][0]), float(state["synops"][0]))


@torch.no_grad()
def guarded_attack(a, victim, meter, actor, first, label, index, rho):
    current = first.clone()
    state = heads.extract_state(victim, meter, current)
    clean = retained = measurement(state)
    trace = []
    spent = 0
    for step in range(a.steps):
        k, context = core.schedule(first, rho, step, a.steps)
        destination, residual = actor(
            current, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"]
        )
        plan = heads.actor_plan(current[0], destination[0], residual[0], k, a.max_dt)
        trial = core.rt.apply_plan(current[0], plan).unsqueeze(0)
        core.rt.check_retiming(first, trial)
        if step + 1 < a.steps:
            trial_state = heads.extract_state(victim, meter, trial)
        else:
            with meter.record():
                logits = victim(trial)
            trial_state = {"logits": logits, "spikes": meter.spikes, "synops": meter.synops}
        observed = measurement(trial_state)
        moved = int(plan[2].sum())
        accept = observed[1] >= retained[1]
        trace.append({
            "idx": index, "rho": rho, "step": step + 1, "requested": k, "proposed": moved,
            "spikes_before": retained[1], "trial_spikes": observed[1], "accepted": int(accept),
        })
        if accept:
            current, state, retained = trial, trial_state, observed
            spent += moved

    budget = int(core.rt.budget(first, rho)[0])
    if spent > budget:
        raise AssertionError("유지한 이동의 합이 전체 예산을 넘었어.")
    rejected = [row for row in trace if not row["accepted"]]
    pred, spikes, synops = retained
    return {
        "idx": index, "rho": rho, "label": int(label),
        "clean_ok": int(clean[0] == int(label)), "adv_ok": int(pred == int(label)),
        "keep": int(pred == clean[0]), "spikes_clean": clean[1], "spikes_adv": spikes,
        "synops_clean": clean[2], "synops_adv": synops,
        "spike_ratio": core.relative(spikes, clean[1]), "synops_ratio": core.relative(synops, clean[2]),
        "rho_eff": float(core.rt.rho_eff(first, current)[0]),
        "victim_backward": 0, "selector_forwards": a.steps, "victim_forwards_final_measurement": 1,
        "victim_forwards_total": a.steps + 1,
        "rejected_steps": len(rejected), "early_rejected_steps": sum(row["step"] < a.steps for row in rejected),
        "budget_used_ratio": spent / budget if budget else 0.0,
    }, trace



@torch.no_grad()
def nested_attack(a, victim, meter, actor, first, label, index):
    current = first.clone()
    state = heads.extract_state(victim, meter, current)
    clean = retained = measurement(state)
    total_events = max(float(first.sum()), 1.0)
    prior_cap = spent = 0
    trace, rows = [], []
    for step, (cap_rho, context_rho) in enumerate(SCHEDULE, start=1):
        cap = int(core.rt.budget(first, cap_rho)[0])
        band_limit = int(core.rt.budget(first, context_rho)[0])
        quota = cap - prior_cap
        context = (context_rho, (step - 1) / a.steps, (band_limit - prior_cap) / total_events)
        prior_cap = cap
        destination, residual = actor(
            current, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"]
        )
        plan = heads.actor_plan(current[0], destination[0], residual[0], quota, a.max_dt)
        moved = int(plan[2].sum())
        trial = core.rt.apply_plan(current[0], plan).unsqueeze(0)
        core.rt.check_retiming(first, trial)
        if step < a.steps:
            trial_state = heads.extract_state(victim, meter, trial)
        else:
            with meter.record():
                logits = victim(trial)
            trial_state = {"logits": logits, "spikes": meter.spikes, "synops": meter.synops}
        observed = measurement(trial_state)
        kept = observed[1] >= retained[1]
        trace.append({
            "idx": index, "step": step, "cumulative_rho_cap": cap_rho,
            "budget_cap": cap, "quota": quota, "proposed_moves": moved,
            "spikes_before": retained[1], "trial_spikes": observed[1], "accepted": int(kept),
        })
        if kept:
            current, state, retained = trial, trial_state, observed
            spent += moved
        if moved > quota or spent > cap:
            raise ValueError("시간 이동이 단계별 예산을 넘었어.")
        if cap_rho in RHOS:
            pred, spikes, synops = retained
            rows.append({
                "idx": index, "rho": cap_rho, "label": int(label),
                "clean_ok": int(clean[0] == int(label)), "adv_ok": int(pred == int(label)),
                "keep": int(pred == clean[0]), "spikes_clean": clean[1], "spikes_adv": spikes,
                "synops_clean": clean[2], "synops_adv": synops,
                "spike_ratio": core.relative(spikes, clean[1]), "synops_ratio": core.relative(synops, clean[2]),
                "rho_eff": float(core.rt.rho_eff(first, current)[0]),
                "victim_backward": 0, "selector_forwards": step, "victim_forwards_final_measurement": 1,
                "victim_forwards_total": step + 1, "rejected_steps": sum(1 - r["accepted"] for r in trace),
                "early_rejected_steps": sum(1 - r["accepted"] for r in trace[:-1]),
                "budget_used_ratio": spent / cap if cap else 0.0,
            })
    if any(later["spikes_adv"] < earlier["spikes_adv"] for earlier, later in zip(rows, rows[1:])):
        raise AssertionError("유지된 스파이크 수가 ρ를 높인 뒤 감소했어.")
    return rows, trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_root", type=Path, required=True)
    parser.add_argument("--training_run", type=Path, required=True)
    cli = parser.parse_args()
    root, trained = cli.experiment_root, cli.training_run
    identity = nm.read_json(trained / "identity.json")
    done = nm.read_json(trained / "done.json")
    best_path = trained / "best.pt"
    if (identity != done["identity"] or done["best_epoch"] != 0
            or core.sha(best_path) != done["best_sha256"]
            or identity["source_sha256"] != core.sha(trainer.__file__)):
        raise ValueError("저장된 epoch 0 selector를 확인해 줘.")

    args = argparse.Namespace(experiment_root=str(root), model="vgg", stage="evaluate",
                              reference_capacity=None, reference_heads=None, log_every=32)
    prepared, environment = trainer.prepare_runtime_transfer(args)
    if prepared[-1] != identity["experiment"]:
        raise ValueError("진단과 학습의 원본 실험 설정이 달라.")
    job = trainer.parent.selected_job(prepared)
    a = job["a"]
    dataset = core.make_dataset(a, train=True)
    split = nm.read_json(root / "capacity" / "vgg" / "split.json")
    ids = identity["val_ids"]
    if ids != split["val_ids"] or nm.split_for(a, dataset) != split:
        raise ValueError("저장된 검증 샘플 구성이 달라.")

    epoch0 = heads.load_actor(best_path, a.device, identity)
    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = heads.WorkloadMeter(victim)

    if a.steps != 4:
        raise ValueError("저장된 공격 단계가 4단계인지 확인해 줘.")


    if tuple(a.rho_values) != RHOS or a.steps != len(SCHEDULE):
        raise ValueError("저장된 실험의 ρ 목록과 4단계 이동 설정을 확인해 줘.")
    rows, traces = [], []
    for position, index in enumerate(ids, start=1):
        x, label = dataset[index]
        first = x.unsqueeze(0).to(a.device).float()
        nested, trace = nested_attack(a, victim, meter, epoch0, first, label, index)
        for row in nested:
            before, _ = guarded_attack(a, victim, meter, epoch0, first, label, index, row["rho"])
            if before["spikes_clean"] <= 0 or before["spikes_clean"] != row["spikes_clean"]:
                raise ValueError(f"샘플 {index}의 clean 스파이크 수를 확인해 줘.")
            rows.extend([{"variant": "separate", **before}, {"variant": "nested", **row}])
        traces.extend(trace)
        print(f"검증 {position}/{len(ids)} 완료", flush=True)

    out = trained / "nested_guarded_validation"
    out.mkdir(exist_ok=True)
    core.write_csv(out / "samples.csv", rows)
    core.write_csv(out / "steps.csv", traces)
    summary = []
    for variant in ("separate", "nested"):
        group = [row for row in rows if row["variant"] == variant]
        summary.extend({"variant": variant, **row} for row in core.summarize(group, RHOS))
    core.write_csv(out / "summary.csv", summary)
    core.atomic_json(out / "run.json", {
        "validation_ids": ids, "schedule": SCHEDULE, "rhos": RHOS,
        "evaluation_environment": environment["current"],
        "epoch0_sha256": core.sha(best_path),
        "budget_rule": "cumulative nominal increments; discarded moves do not carry over",
        "keep_rule": "keep a trial when its measured spikes do not decrease",
        "worst_case_selector_forwards": a.steps, "worst_case_victim_forwards": a.steps + 1,
        "victim_backward": 0,
    })


if __name__ == "__main__":
    main()
