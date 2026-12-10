
import argparse
import hashlib
from pathlib import Path

import eval_nmnist_subset as subset
import train_preserved_actions as trainer

nm, core, heads, torch = trainer.nm, trainer.core, trainer.heads, trainer.torch
N_TEST, SEED, BATCH_SIZE = 1000, 2026, 16
RHOS = (0.1, 0.2, 0.3)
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


def measure_sample(a, victim, meter, actor, x, label, index):
    first = x.unsqueeze(0).to(a.device).float()
    nested, _ = nested_attack(a, victim, meter, actor, first, label, index)
    rows = []
    for row in nested:
        before, _ = guarded_attack(a, victim, meter, actor, first, label, index, row["rho"])
        if before["spikes_clean"] <= 0 or before["spikes_clean"] != row["spikes_clean"]:
            raise ValueError(f"샘플 {index}의 clean 스파이크 수를 확인해 줘.")
        rows.extend([{"variant": "separate", **before}, {"variant": "nested", **row}])
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_root", type=Path, required=True)
    parser.add_argument("--training_run", type=Path, required=True)
    cli = parser.parse_args()
    root, trained = cli.experiment_root, cli.training_run
    identity = nm.read_json(trained / "identity.json")
    done = nm.read_json(trained / "done.json")
    best = trained / "best.pt"
    if (identity != done["identity"] or done["best_epoch"] != 0
            or core.sha(best) != done["best_sha256"]
            or identity["source_sha256"] != core.sha(trainer.__file__)):
        raise ValueError("검증에서 고정한 epoch 0 가중치를 확인해 줘.")

    args = argparse.Namespace(experiment_root=str(root), model="vgg", stage="evaluate",
                              reference_capacity=None, reference_heads=None, log_every=32)
    prepared, environment = trainer.prepare_runtime_transfer(args)
    if prepared[-1] != identity["experiment"]:
        raise ValueError("학습에 사용한 원본 실험 설정이 달라.")
    job = trainer.parent.selected_job(prepared)
    a = job["a"]
    if tuple(a.rho_values) != RHOS or a.steps != len(SCHEDULE):
        raise ValueError("저장된 실험의 ρ 목록과 4단계 이동 설정을 확인해 줘.")
    selection_path = root / "test_subsets" / f"n{N_TEST}_seed{SEED}.json"
    if not selection_path.is_file():
        raise FileNotFoundError(f"기존 고정 테스트 ID 파일이 없어. {selection_path}")
    labels = subset.baseline_rows(prepared)
    selection, _ = subset.frozen_selection(root, labels, N_TEST, SEED)
    ids = selection["ids"]

    dataset = core.make_dataset(a, train=False)
    if len(dataset) != selection["population_n"] or list(map(int, dataset.labels)) != labels:
        raise ValueError("공식 테스트 데이터의 순서나 라벨이 저장된 기록과 달라.")
    out = trained / f"nested_guarded_test{N_TEST}_seed{SEED}"
    subset.save_or_match(out / "run.json", {
        "format": "frozen-nested-guarded-test-v1",
        "evaluator_sha256": core.sha(__file__),
        "experiment_sha256": core.sha(root / "experiment.json"),
        "victim_sha256": job["signature"]["victim_sha256"],
        "epoch0_sha256": done["best_sha256"], "selection_sha256": core.sha(selection_path),
        "evaluation_environment": environment["current"],
        "selection": selection, "rhos": list(a.rho_values), "batch_size": BATCH_SIZE,
        "comparison": ["independent_rollback_for_each_rho", "nested_rollback"],
        "schedule": [list(step) for step in SCHEDULE],
        "selector_forwards": a.steps, "victim_forwards_total": a.steps + 1, "victim_backward": 0,
    })
    batches = out / "batches"
    batches.mkdir(exist_ok=True)
    actor = victim = meter = None
    all_rows = []
    for start in range(0, len(ids), BATCH_SIZE):
        batch_ids = ids[start:start + BATCH_SIZE]
        samples = [(index, *dataset[index]) for index in batch_ids]
        hashes = [hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest() for _, x, _ in samples]
        path = batches / f"{start:04d}.json"
        if path.exists():
            batch = nm.read_json(path)
            if batch["ids"] != batch_ids or batch["input_sha256"] != hashes:
                raise ValueError(f"완료한 묶음의 테스트 입력이 달라. {path}")
        else:
            if actor is None:
                actor = heads.load_actor(best, a.device, identity)
                victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
                meter = heads.WorkloadMeter(victim)
            rows = []
            for index, x, label in samples:
                if int(label) != labels[index]:
                    raise ValueError(f"샘플 {index}의 정답이 달라.")
                rows.extend(measure_sample(a, victim, meter, actor, x, label, index))
            batch = {"ids": batch_ids, "input_sha256": hashes, "rows": rows}
            core.atomic_json(path, batch)
            print(f"테스트 {start + len(batch_ids)}/{len(ids)}장 저장 완료", flush=True)
        all_rows.extend(batch["rows"])
    if len(all_rows) != len(ids) * len(a.rho_values) * 2:
        raise ValueError("테스트 쌍의 수가 맞지 않아.")

    core.write_csv(out / "samples.csv", all_rows)
    summary = []
    for variant in ("separate", "nested"):
        rows = [row for row in all_rows if row["variant"] == variant]
        summary.extend({"variant": variant, **row} for row in core.summarize(rows, a.rho_values))
    core.write_csv(out / "summary.csv", summary)
    core.atomic_json(out / "done.json", {"n": len(ids), "seed": SEED, "test_split": "official_NMNIST_test"})
    print(f"테스트 {len(ids)}장 비교 완료", flush=True)


if __name__ == "__main__":
    main()
