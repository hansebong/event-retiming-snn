
import argparse
import copy
import csv
from unittest.mock import patch
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import tonic

import check_capacity_cap as capacity
import run_aligned_dagger as core
from eval_nmnist_subset import save_or_match
from victim import WorkloadMeter, build_victim

RHOS = (0.1, 0.2, 0.3)
SEED, STEPS, MAX_DT, EPOCHS = 2026, 4, 4, 3
CAPS = (0.1, 0.2, 0.25, 0.3)


def event_frames(events, t_len, height, width):
    if len(events) == 0:
        raise ValueError("빈 이벤트 기록이 있어.")
    x, y, t, p = (np.asarray(events[k], dtype=np.int64) for k in ("x", "y", "t", "p"))
    if not np.isin(p, [0, 1]).all():
        raise ValueError("이벤트 극성에 0·1 이외의 값이 있어.")
    x, y, t = x - x.min(), y - y.min(), t - t.min()
    gx = x * width // (int(x.max()) + 1)
    gy = y * height // (int(y.max()) + 1)
    gt = t * t_len // (int(t.max()) + 1)
    bins = ((gt * 2 + p) * height + gy) * width + gx
    counts = np.bincount(bins, minlength=t_len * 2 * height * width)
    if int(counts.sum()) != len(events):
        raise ValueError("프레임으로 변환한 이벤트 수가 원본과 달라.")
    return torch.from_numpy(counts.astype(np.float32).reshape(t_len, 2, height, width))



def checkpoint_settings(path):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    p = blob["hyperparameters"]
    if (blob["dataset"] != "NCaltech101" or blob["num_classes"] != 101 or
            p["frame_normalization"] != "log1p" or p["T"] != 10 or
            "T10_time_extent" not in Path(p["cache"]).name):
        raise ValueError(f"기존 시간 기준 N-Caltech101 가중치를 확인해 줘. {path}")
    return {
        "shape": (p["T"], p["height"], p["width"]),
        "validation_n": blob["validation_metrics"]["total"],
        "recorded_validation_accuracy": blob["validation_accuracy"],
        "training_manifest_sha256": blob["data_manifest_sha256"],
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }



def measure(victim, meter, x):
    with meter.record():
        logits = victim(x)
    return int(logits.argmax(1)[0]), float(meter.spikes[0]), float(meter.synops[0])



def take_prefix(plan, quota):
    src, dst, amounts = plan
    earlier = amounts.cumsum(0) - amounts
    taken = (quota - earlier).clamp(min=0).minimum(amounts)
    keep = taken > 0
    return src[keep], dst[keep], taken[keep]


@torch.no_grad()
def rollout(victim, meter, first, label, index, clean, score_fn, *, use_selector, correction_hook=None):
    current = first.clone()
    retained = clean
    spent, prior_cap, forwards = 0, 0, 1
    rows, trace = [], []
    event_count = max(float(first.sum()), 1.0)
    for step, rho_cap in enumerate(CAPS, start=1):
        cap = int(core.rt.budget(first, rho_cap)[0])
        quota = cap - prior_cap
        target_rho = 0.3 if rho_cap > 0.2 else rho_cap
        target_cap = int(core.rt.budget(first, target_rho)[0])
        context = (target_rho, (step - 1) / STEPS, (target_cap - prior_cap) / event_count)
        prior_cap = cap
        gradient = score_fn(current, context, quota, step)
        forwards += 1
        source_cap = capacity.minimum_capacity_cap(current, quota)
        plan = core.rt.plan_greedy(current[0], gradient[0], quota, source_cap, max_dt=MAX_DT)
        if int(plan[2].sum()) != quota:
            raise ValueError("기존 계획기가 이동 예산을 채우지 못했어.")

        full = core.rt.apply_plan(current[0], plan).unsqueeze(0)
        core.rt.check_retiming(first, full)
        observed = measure(victim, meter, full)
        forwards += 1
        before = retained[1]
        full_spikes = observed[1]
        half_spikes = None
        selected, kept_moves = "rejected", 0
        if observed[1] >= before:
            current, retained, selected, kept_moves = full, observed, "full", quota
        elif quota > 1:
            initial = current
            half_quota = quota - quota // 2
            smaller = take_prefix(plan, half_quota)
            half = core.rt.apply_plan(current[0], smaller).unsqueeze(0)
            core.rt.check_retiming(first, half)
            measured_half = measure(victim, meter, half)
            forwards += 1
            half_spikes = measured_half[1]
            if half_spikes >= before:
                current, retained, selected, kept_moves = half, measured_half, "half", half_quota
            if correction_hook is not None:
                correction_hook(initial, context, quota, step, retained[1])
        spent += kept_moves
        if spent > cap:
            raise ValueError("유지한 이동량이 누적 예산을 넘었어.")
        trace.append({
            "idx": index, "step": step, "rho_cap": rho_cap, "requested": quota,
            "kept_moves": kept_moves, "selected": selected, "spikes_before": before,
            "full_spikes": full_spikes, "half_spikes": half_spikes,
            "spikes_after": retained[1],
        })
        if rho_cap in RHOS:
            pred, spikes, synops = retained
            rows.append({
                "idx": index, "rho": rho_cap, "label": label,
                "clean_ok": int(clean[0] == label), "adv_ok": int(pred == label), "keep": int(pred == clean[0]),
                "spikes_clean": clean[1], "spikes_adv": spikes,
                "synops_clean": clean[2], "synops_adv": synops,
                "spike_ratio": core.relative(spikes, clean[1]), "synops_ratio": core.relative(synops, clean[2]),
                "rho_eff": float(core.rt.rho_eff(first, current)[0]),
                "victim_backward": 0 if use_selector else step,
                "selector_forwards": step if use_selector else 0,
                "victim_forwards_total": forwards,
            })
    if any(after["spikes_adv"] < before["spikes_adv"] for before, after in zip(rows, rows[1:])):
        raise AssertionError("예산이 늘어난 뒤 유지된 스파이크 수가 줄었어.")
    return rows, trace


class FrameDataset:
    def __init__(self, raw, indices, shape, label_ids):
        self.frames = {}
        for index in indices:
            events, label = raw[index]
            self.frames[index] = event_frames(events, *shape), label_ids[str(label)]

    def __getitem__(self, index):
        return self.frames[index]


@torch.no_grad()
def evaluate_selector(a, victim, meter, student, dataset, ids):
    student.eval()
    samples = []
    for index in ids:
        x, label = dataset[index]
        first = x.unsqueeze(0).to(a.device)
        clean = measure(victim, meter, first)

        def selector_score(current, context, quota, step):
            state = core.extract_state(victim, meter, current)
            glob = core.conditioned_glob(state["glob"], context)
            return student(current, state["stem"], glob, state["deep"])

        rows, _ = rollout(victim, meter, first, label, index, clean, selector_score, use_selector=True)
        samples.extend(rows)
    summary = core.summarize(samples, RHOS)
    for row in summary:
        group = [sample for sample in samples if sample["rho"] == row["rho"]]
        for key in ("victim_backward", "selector_forwards", "victim_forwards_total"):
            row[key] = core.finite_mean(sample[key] for sample in group)
    return samples, summary



@torch.no_grad()
def corrected_record(victim, meter, current, state, context, full_quota, before, index):
    gradient = core.teacher_gradient(victim, meter, current, "spikes")
    half = full_quota - full_quota // 2
    quarter = half - half // 2
    best, chosen = before, None
    for quota in dict.fromkeys((half, quarter)):
        cap = capacity.minimum_capacity_cap(current, quota)
        plan = core.rt.plan_greedy(current[0], gradient[0], quota, cap, max_dt=MAX_DT)
        if int(plan[2].sum()) != quota:
            raise ValueError(f"교정 이동 예산이 맞지 않아. {index}")
        trial = core.rt.apply_plan(current[0], plan).unsqueeze(0)
        core.rt.check_retiming(current, trial)
        _, spikes, _ = measure(victim, meter, trial)
        if spikes > best:
            best, chosen = spikes, quota
    if chosen is None:
        return None
    target = core.normalize_target(gradient, current) * core.site_mask(current)
    record = {
        "x": current[0].to(torch.int32).cpu(),
        "stem": state["stem"][0].half().cpu(), "glob": state["glob"][0].float().cpu(),
        "deep": state["deep"][0].half().cpu(), "target": target[0].half().cpu(),
        "context": torch.tensor(context), "k": chosen,
    }
    if any(not bool(record[key].isfinite().all()) for key in ("stem", "glob", "deep", "target")):
        raise ValueError(f"교정 점수나 특징이 유한하지 않아. {index}")
    return record


@torch.no_grad()
def collect(a, victim, meter, student, dataset, ids, protocol, folder):
    folder.mkdir(parents=True, exist_ok=True)
    corrections, totals = [], []
    for position, index in enumerate(ids, start=1):
        x, label = dataset[index]
        digest = hashlib.sha256(x.numpy().tobytes()).hexdigest()
        path = folder / f"sample{position:03d}.pt"
        if path.is_file():
            result = torch.load(path, map_location="cpu", weights_only=False)
            if result["protocol"] != protocol or result["input_sha256"] != digest or result["idx"] != index:
                raise ValueError(f"저장된 TRAIN 입력이나 교정 설정이 달라. {index}")
        else:
            first = x.unsqueeze(0).to(a.device)
            clean = measure(victim, meter, first)
            current_state = None
            records = []
            attempts = 0

            def score(current, context, quota, step):
                nonlocal current_state
                current_state = core.extract_state(victim, meter, current)
                glob = core.conditioned_glob(current_state["glob"], context)
                return student(current, current_state["stem"], glob, current_state["deep"])

            def hook(current, context, quota, step, before):
                nonlocal attempts
                attempts += 1
                record = corrected_record(victim, meter, current, current_state, context, quota, before, index)
                if record is not None:
                    records.append(record)

            rollout(victim, meter, first, label, index, clean, score, use_selector=True, correction_hook=hook)
            result = {"protocol": protocol, "input_sha256": digest, "idx": index,
                      "records": records, "attempts": attempts}
            core.atomic_save(path, result)
            print(f"TRAIN 실패 상태 탐색 {position}/{len(ids)}장 · 채택 {len(records)}건", flush=True)
        corrections.extend(result["records"])
        totals.append({"idx": index, "attempts": result["attempts"], "accepted": len(result["records"])})
    return corrections, totals


def fit(a, victim, meter, baseline, dataset, val_ids, original_records, corrections, protocol, output):
    output.mkdir(parents=True, exist_ok=True)
    initial = output / "initial.pt"
    if not initial.is_file():
        core.save_student(initial, baseline, protocol, epoch=0, score=0.0)

    original_loss = core.plan_loss

    def capacity_loss(pred, target, x, quotas, args):
        adapted = copy.copy(args)
        adapted.source_cap = capacity.minimum_capacity_cap(x[0], int(quotas[0]))
        return original_loss(pred, target, x, quotas, adapted)

    if corrections:
        records = torch.utils.data.ConcatDataset([original_records, corrections])
        with (patch.object(core, "Records", return_value=records),
              patch.object(core, "evaluate", evaluate_selector),
              patch.object(core, "plan_loss", capacity_loss)):
            return core.train(a, victim, meter, dataset, val_ids, [], output, protocol, initialize=initial)

    _, summary = evaluate_selector(a, victim, meter, baseline, dataset, val_ids)
    score, drop = core.validation_score(summary)
    core.write_csv(output / "validation.csv", [
        {"epoch": 0, "selection_score": score, "monotonic_drop": drop, **row} for row in summary
    ])
    return initial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    cli = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((cli.clean / "pilot_manifest.json").read_text(encoding="utf-8"))
    prior_path = cli.selector / "run.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    done = json.loads((cli.selector / "done.json").read_text(encoding="utf-8"))
    checkpoint = cli.weights / "vgg/checkpoint_max.pth"
    best = cli.selector / "fit/best.pt"
    profile = checkpoint_settings(checkpoint)
    if (prior["format"] != "ncaltech101-vgg-tiny-selector-pilot-v1"
            or prior["checkpoint_sha256"] != profile["checkpoint_sha256"]
            or profile["checkpoint_sha256"] != manifest["models"]["vgg"]["checkpoint_sha256"]
            or prior["schedule"] != list(CAPS) or prior["max_dt"] != MAX_DT
            or done["selected_epoch"] != 4 or done["selector_sha256"] != core.sha(best)):
        raise ValueError("이전 epoch 4 또는 VGG-SNN 가중치와 이동 설정을 확인해 줘.")

    train, validation = prior["train"], prior["validation"]
    names = [*train, *validation]
    if len(set(names)) != len(names) or not set(names).issubset(manifest["recordings"]):
        raise ValueError("기존 TRAIN과 검증 목록을 확인해 줘.")
    raw = tonic.datasets.NCALTECH101(save_to=str(cli.data))
    classes = sorted(set(map(str, raw.targets)))
    if classes != manifest["classes"]:
        raise ValueError("N-Caltech101 클래스 매핑이 기존 실험과 달라.")
    label_ids = {name: i for i, name in enumerate(classes)}
    path_index = {f"{label}/{Path(path).name}": index
                  for index, (label, path) in enumerate(zip(raw.targets, raw.data))}
    train_ids = [path_index[name] for name in train]
    val_ids = [path_index[name] for name in validation]
    dataset = FrameDataset(raw, [*train_ids, *val_ids], profile["shape"], label_ids)
    a = SimpleNamespace(
        device=device, seed=SEED, steps=STEPS, max_dt=MAX_DT, hidden=prior["hidden"],
        lr=0.0002, epochs=EPOCHS, val_every=1, batch_size=1, mse_weight=prior["mse_weight"], source_cap=0,
    )
    protocol = {
        "format": "ncaltech101-vgg-correction-fit-v1", "T": profile["shape"][0],
        "evaluator_sha256": core.sha(__file__), "checkpoint_sha256": profile["checkpoint_sha256"],
        "base_protocol_sha256": core.sha(prior_path), "base_selector_sha256": done["selector_sha256"],
        "train": train, "validation": validation, "schedule": list(CAPS), "max_dt": MAX_DT,
        "seed": SEED, "epochs": a.epochs, "lr": a.lr, "hidden": a.hidden, "mse_weight": a.mse_weight,
        "teacher": "score only TRAIN states where the original full proposal reduces spikes; "
                   "keep gradient-ranked half or quarter labels only after a measured gain over the original decision",
        "mix": "original teacher states plus the retained corrections",
        "deployment": "original selector and full/half measured checks, no victim backward",
        "device": str(device), "torch_version": str(torch.__version__), "cudnn": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
    }
    save_or_match(cli.output / "run.json", protocol)
    baseline = core.load_student(best, device, prior)
    victim = build_victim(str(checkpoint), len(classes), device, alpha=1.0)
    meter = WorkloadMeter(victim)
    original = core.Records([cli.selector / "teacher_train"], prior)
    corrections, counts = collect(a, victim, meter, baseline, dataset, train_ids, protocol, cli.output / "corrections")
    core.write_csv(cli.output / "train_corrections.csv", counts)
    output = cli.output / "fit"
    selected = fit(a, victim, meter, baseline, dataset, val_ids, original, corrections, protocol, output)
    model = core.load_student(selected, device, protocol)
    with (output / "validation.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    comparison = [
        {"variant": name, **row}
        for name, epoch in (("baseline", 0), ("selected", model.meta["epoch"]))
        for row in rows if int(row["epoch"]) == epoch
    ]
    core.write_csv(cli.output / "comparison.csv", comparison)
    core.atomic_json(cli.output / "done.json", {
        "train_n": len(train_ids), "validation_n": len(val_ids), "original_records": len(original),
        "corrections": len(corrections), "attempts": sum(row["attempts"] for row in counts),
        "selected_epoch": model.meta["epoch"], "selector_sha256": core.sha(selected),
    })
    print("N-Caltech101 VGG-SNN 실패 상태 보완 학습 완료", flush=True)


if __name__ == "__main__":
    main()
