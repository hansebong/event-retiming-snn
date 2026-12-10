
import argparse
import copy
import math
from pathlib import Path
from unittest.mock import patch

import train_preserved_actions as trainer

nm, core, heads, torch = trainer.nm, trainer.core, trainer.heads, trainer.torch
RHO = 0.3


def replay(a, victim, meter, actor, first, label, index):
    extract, plan, apply = heads.extract_state, heads.actor_plan, core.rt.apply_plan
    steps = []

    def extract_observed(victim, meter, x):
        state = extract(victim, meter, x)
        steps.append({"spikes_before": float(state["spikes"][0])})
        return state

    def plan_observed(x, destination, residual, k, max_dt):
        src, dst, counts = result = plan(x, destination, residual, k, max_dt)
        steps[-1].update(requested=int(k), moves=dict(
            zip(src.tolist(), zip(dst.tolist(), counts.tolist()))
        ))
        return result

    def apply_observed(x, moves):
        after = apply(x, moves)
        steps[-1]["rho_eff"] = float(core.rt.rho_eff(first, after.unsqueeze(0))[0])
        return after

    with (patch.object(heads, "extract_state", extract_observed),
          patch.object(heads, "actor_plan", plan_observed),
          patch.object(core.rt, "apply_plan", apply_observed)):
        row = heads.attack(a, victim, meter, actor, first, label, index, RHO)
    if len(steps) != a.steps:
        raise RuntimeError("공격 단계 수가 저장된 설정과 달라.")
    for step, spikes_after in zip(steps, [s["spikes_before"] for s in steps[1:]] + [row["spikes_adv"]]):
        step["spikes_after"] = spikes_after
    return row, steps


def compare_moves(moves0, moves3, shape, index, step):
    _, channels, height, width = shape
    plane, sites = height * width, channels * height * width
    changes = []
    matched_source = matched_move = 0
    for source in sorted(moves0.keys() | moves3.keys()):
        dst0, count0 = moves0.get(source, (-1, 0))
        dst3, count3 = moves3.get(source, (-1, 0))
        matched_source += min(count0, count3)
        if dst0 == dst3:
            matched_move += min(count0, count3)
        if (dst0, count0) != (dst3, count3):
            time, position = divmod(source, sites)
            polarity, pixel = divmod(position, plane)
            y, x = divmod(pixel, width)
            changes.append({
                "idx": index, "step": step, "source_t": time, "channel": polarity,
                "y": y, "x": x, "destination_t_epoch0": dst0 // sites if count0 else "",
                "destination_t_epoch3": dst3 // sites if count3 else "",
                "count_epoch0": count0, "count_epoch3": count3,
            })
    count0 = sum(count for _, count in moves0.values())
    count3 = sum(count for _, count in moves3.values())
    # Fraction of epoch 0 moved events also present in the epoch 3 plan.
    source_overlap = matched_source / count0 if count0 else float(count3 == 0)
    move_overlap = matched_move / count0 if count0 else float(count3 == 0)
    return count0, count3, source_overlap, move_overlap, changes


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
    samples, steps, moves = [], [], []
    for position, index in enumerate(ids, start=1):
        x, label = dataset[index]
        first = x.unsqueeze(0).to(a.device).float()
        old, old_steps = replay(a, victim, meter, epoch0, first, label, index)
        new, new_steps = replay(a, victim, meter, epoch3, first, label, index)
        clean = old["spikes_clean"]
        if clean <= 0 or clean != new["spikes_clean"]:
            raise ValueError(f"샘플 {index}의 두 clean 스파이크 수를 확인해 줘.")
        paired = []
        for number, (left, right) in enumerate(zip(old_steps, new_steps), start=1):
            if left["requested"] != right["requested"]:
                raise ValueError(f"샘플 {index}의 단계별 이동 예산이 달라.")
            count0, count3, sources, overlap, changes = compare_moves(
                left["moves"], right["moves"], x.shape, index, number
            )
            delta0 = (left["spikes_after"] - left["spikes_before"]) / clean * 100
            delta3 = (right["spikes_after"] - right["spikes_before"]) / clean * 100
            paired.append({
                "idx": index, "step": number, "requested": left["requested"],
                "moves_epoch0": count0, "moves_epoch3": count3, "source_overlap": sources,
                "move_overlap": overlap, "changed_sources": len(changes),
                "spike_change_epoch0_pct": delta0, "spike_change_epoch3_pct": delta3,
                "step_gap_pp": delta3 - delta0,
                "gap_after_step_pp": (right["spikes_after"] - left["spikes_after"]) / clean * 100,
                "rho_eff_epoch0": left["rho_eff"], "rho_eff_epoch3": right["rho_eff"],
            })
            moves.extend(changes)

        increase0 = (old["spike_ratio"] - 1) * 100
        increase3 = (new["spike_ratio"] - 1) * 100
        gap = increase3 - increase0
        if not math.isclose(sum(r["step_gap_pp"] for r in paired), gap, abs_tol=1e-9):
            raise ValueError(f"샘플 {index}의 단계별 발화 차이 합계가 최종 결과와 달라.")
        samples.append({
            "idx": index, "label": int(label), "clean_spikes": clean,
            "spikes_epoch0": old["spikes_adv"], "spikes_epoch3": new["spikes_adv"],
            "increase_epoch0_pct": increase0, "increase_epoch3_pct": increase3,
            "delta_pp": gap, "rho_eff_epoch0": old["rho_eff"], "rho_eff_epoch3": new["rho_eff"],
            "keep_epoch0": old["keep"], "keep_epoch3": new["keep"],
            "first_changed_step": next((r["step"] for r in paired if r["changed_sources"]), ""),
            "largest_drop_step": min(paired, key=lambda r: r["step_gap_pp"])["step"]
                                 if any(r["step_gap_pp"] < 0 for r in paired) else "",
        })
        steps.extend(paired)
        print(f"검증 {position}/{len(ids)} 완료", flush=True)

    out = trained / "epoch0_vs_epoch3_rho03"
    out.mkdir(exist_ok=True)
    core.write_csv(out / "samples.csv", samples)
    core.write_csv(out / "steps.csv", steps)
    core.write_csv(out / "changed_moves.csv", moves)
    saved = {r["epoch"]: 100 * (r["mean_spike_ratio"] - 1) for r in last["log"]
             if r["rho"] == RHO and r["epoch"] in (0, 3)}
    core.atomic_json(out / "replay.json", {
        "rho": RHO, "validation_ids": ids,
        "training_environment": identity["execution_environment"]["current"],
        "replay_environment": environment["current"],
        "original_spike_increase_pct": [saved[0], saved[3]],
        "replayed_spike_increase_pct": [
            core.finite_mean(r[key] for r in samples)
            for key in ("increase_epoch0_pct", "increase_epoch3_pct")
        ],
        "epoch0_sha256": core.sha(best_path), "epoch3_state_file_sha256": core.sha(last_path),
    })


if __name__ == "__main__":
    main()
