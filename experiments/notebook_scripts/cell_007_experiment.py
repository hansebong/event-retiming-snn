
import argparse
import copy
from pathlib import Path

import train_preserved_actions as trainer

nm, core, heads, torch = trainer.nm, trainer.core, trainer.heads, trainer.torch
RHO = 0.3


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_root", type=Path, required=True)
    parser.add_argument("--training_run", type=Path, required=True)
    cli = parser.parse_args()
    root, trained = cli.experiment_root, cli.training_run
    identity = nm.read_json(trained / "identity.json")
    done = nm.read_json(trained / "done.json")
    best_path, last_path = trained / "best.pt", trained / "last.pt"
    if (identity != done["identity"] or done["best_epoch"] != 0 or done["last_epoch"] != 3
            or core.sha(best_path) != done["best_sha256"]
            or identity["source_sha256"] != core.sha(trainer.__file__)):
        raise ValueError("완료된 epoch 0/3 L4 학습 파일과 일치하는지 확인해 줘.")
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    last = torch.load(last_path, map_location="cpu", weights_only=False)
    if (best["identity"] != identity or best["epoch"] != 0 or last["identity"] != identity
            or last["epoch"] != 3 or last["best_epoch"] != 0):
        raise ValueError("저장된 epoch 0/3 가중치의 설정이 서로 달라.")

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
    if RHO not in a.rho_values:
        raise ValueError("저장된 ρ 목록에 0.3이 없어.")

    epoch0 = heads.load_actor(best_path, a.device, identity)
    epoch3 = copy.deepcopy(epoch0)
    epoch3.load_state_dict(last["model"], strict=True)
    victim = heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = heads.WorkloadMeter(victim)

    if a.steps != 4:
        raise ValueError("저장된 공격 단계가 4단계인지 확인해 줘.")

    rows, traces = [], []
    for position, index in enumerate(ids, start=1):
        x, label = dataset[index]
        first = x.unsqueeze(0).to(a.device).float()
        for rho in a.rho_values:
            for name, actor in (("epoch0", epoch0), ("epoch3", epoch3)):
                baseline = heads.attack(a, victim, meter, actor, first, label, index, rho)
                guarded, trace = guarded_attack(a, victim, meter, actor, first, label, index, rho)
                if baseline["spikes_clean"] <= 0 or baseline["spikes_clean"] != guarded["spikes_clean"]:
                    raise ValueError(f"샘플 {index}의 두 clean 스파이크 수를 확인해 줘.")
                # If every move was kept, the trial followed the original path.
                if not guarded["rejected_steps"] and any(
                    baseline[key] != guarded[key] for key in ("spikes_adv", "synops_adv", "rho_eff", "keep")
                ):
                    raise ValueError(f"샘플 {index}에서 유지된 이동 경로가 원래 경로와 달라.")
                rows.extend([
                    {"variant": name, **baseline, "victim_forwards_total": a.steps + 1,
                     "rejected_steps": 0, "early_rejected_steps": 0, "budget_used_ratio": ""},
                    {"variant": name + "_guarded", **guarded},
                ])
                traces.extend({"variant": name + "_guarded", **row} for row in trace)
        print(f"검증 {position}/{len(ids)} 완료", flush=True)

    out = trained / "guarded_moves_validation"
    out.mkdir(exist_ok=True)
    core.write_csv(out / "samples.csv", rows)
    core.write_csv(out / "steps.csv", traces)
    summary, scores = [], []
    for variant in ("epoch0", "epoch3", "epoch0_guarded", "epoch3_guarded"):
        group = [row for row in rows if row["variant"] == variant]
        measured = core.summarize(group, a.rho_values)
        summary.extend({"variant": variant, **row} for row in measured)
        score, drop = core.validation_score(measured)
        scores.append({"variant": variant, "validation_score": score, "mean_drop": drop})
    core.write_csv(out / "summary.csv", summary)
    core.write_csv(out / "validation_scores.csv", scores)
    core.atomic_json(out / "run.json", {
        "validation_ids": ids,
        "training_environment": identity["execution_environment"]["current"],
        "evaluation_environment": environment["current"],
        "epoch0_sha256": core.sha(best_path), "epoch3_state_file_sha256": core.sha(last_path),
        "acceptance": "keep a trial when its measured spikes are at least the current retained count",
        "schedule": "original rho and step quotas; discarded moves are not carried to a later quota",
        "selector_forwards": a.steps, "victim_forwards_total": a.steps + 1, "victim_backward": 0,
    })


if __name__ == "__main__":
    main()
