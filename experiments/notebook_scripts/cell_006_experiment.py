
import argparse
import copy
from pathlib import Path

import train_preserved_actions as trainer

nm, core, heads, torch = trainer.nm, trainer.core, trainer.heads, trainer.torch
RHO = 0.3


class LastStepSelector:
    def __init__(self, prefix, final, steps):
        self.prefix = prefix
        self.final = final
        self.steps = steps
        self.calls = 0

    def __call__(self, *inputs):
        self.calls += 1
        if self.calls > self.steps:
            raise RuntimeError("selector 호출 수가 저장된 단계 수를 넘었어.")
        selector = self.final if self.calls == self.steps else self.prefix
        return selector(*inputs)


def measure(a, victim, meter, first, label, index, rho, epoch0, epoch3):
    baseline = heads.attack(a, victim, meter, epoch0, first, label, index, rho)
    trained = heads.attack(a, victim, meter, epoch3, first, label, index, rho)
    rows = [{"variant": "epoch0", **baseline}, {"variant": "epoch3", **trained}]
    if rho != RHO:
        return [*rows, {"variant": "restore_final", **trained}]

    restore = LastStepSelector(epoch3, epoch0, a.steps)
    reverse = LastStepSelector(epoch0, epoch3, a.steps)
    for name, selector in (("restore_final", restore), ("replace_final", reverse)):
        row = heads.attack(a, victim, meter, selector, first, label, index, rho)
        if selector.calls != a.steps or row["selector_forwards"] != a.steps or row["victim_backward"] != 0:
            raise RuntimeError("교체 후 공격 실행 횟수가 달라.")
        rows.append({"variant": name, **row})
    if any(row["spikes_clean"] <= 0 or row["spikes_clean"] != baseline["spikes_clean"] for row in rows):
        raise RuntimeError(f"샘플 {index}의 clean 스파이크 수를 확인해 줘.")
    return rows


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
    rows = []
    for position, index in enumerate(ids, start=1):
        x, label = dataset[index]
        first = x.unsqueeze(0).to(a.device).float()
        for rho in a.rho_values:
            rows.extend(measure(a, victim, meter, first, label, index, rho, epoch0, epoch3))
        print(f"검증 {position}/{len(ids)} 완료", flush=True)

    out = trained / "stage4_selector_swap"
    out.mkdir(exist_ok=True)
    core.write_csv(out / "samples.csv", rows)
    summary, scores = [], []
    for variant in ("epoch0", "epoch3", "restore_final", "replace_final"):
        rhos = [RHO] if variant == "replace_final" else a.rho_values
        group = [row for row in rows if row["variant"] == variant]
        measured = core.summarize(group, rhos)
        summary.extend({"variant": variant, **row} for row in measured)
        if variant != "replace_final":
            score, drop = core.validation_score(measured)
            scores.append({"variant": variant, "validation_score": score, "mean_drop": drop})
    core.write_csv(out / "summary.csv", summary)
    core.write_csv(out / "validation_scores.csv", scores)

    baseline = {r["epoch"]: 100 * (r["mean_spike_ratio"] - 1) for r in last["log"]
                if r["rho"] == RHO and r["epoch"] in (0, 3)}
    core.atomic_json(out / "run.json", {
        "rho_for_swap": RHO, "validation_ids": ids,
        "training_environment": identity["execution_environment"]["current"],
        "evaluation_environment": environment["current"],
        "original_spike_increase_pct": [baseline[0], baseline[3]],
        "epoch0_sha256": core.sha(best_path), "epoch3_state_file_sha256": core.sha(last_path),
        "selector_forwards": a.steps, "victim_backward": 0,
        "fixed_schedule": {
            "epoch0": [0, 0, 0, 0], "epoch3": [3, 3, 3, 3],
            "restore_final_rho_0.3": [3, 3, 3, 0], "replace_final_rho_0.3": [0, 0, 0, 3],
            "restore_final_other_rhos": [3, 3, 3, 3],
        },
    })


if __name__ == "__main__":
    main()
