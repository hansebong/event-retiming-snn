
import argparse
from types import SimpleNamespace
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import tonic

import check_capacity_cap as capacity
import run_aligned_dagger as core
import train_fullquota_dagger as direct
import finetune_plan_heads as heads
from eval_nmnist_subset import save_or_match
from victim import WorkloadMeter, build_victim

RHOS = (0.1, 0.2, 0.3)
STEPS, MAX_DT = 4, 4
CAPS = (0.1, 0.2, 0.25, 0.3)
EPOCHS, LR, SEED = 3, 0.0003, 2026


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
def rollout(victim, meter, first, label, index, clean, score_fn, *, fallback_score=None):
    current = first.clone()
    retained = clean
    spent, prior_cap, forwards, fallback_calls = 0, 0, 1, 0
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
        half_spikes = fallback_half_spikes = fallback_quarter_spikes = None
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
            if fallback_score is not None and retained[1] <= before:
                destination, residual = fallback_score(initial)
                fallback_calls += 1
                quarter_quota = half_quota - half_quota // 2
                for size, amount in (("half", half_quota), ("quarter", quarter_quota)):
                    if size == "quarter" and amount == half_quota:
                        continue
                    candidate = heads.actor_plan(initial[0], destination[0], residual[0], amount, MAX_DT)
                    if int(candidate[2].sum()) != amount:
                        raise ValueError("보완 selector가 이동 예산을 채우지 못했어.")
                    trial = core.rt.apply_plan(initial[0], candidate).unsqueeze(0)
                    core.rt.check_retiming(first, trial)
                    measured = measure(victim, meter, trial)
                    forwards += 1
                    if size == "half":
                        fallback_half_spikes = measured[1]
                    else:
                        fallback_quarter_spikes = measured[1]
                    if measured[1] > retained[1]:
                        current, retained, selected, kept_moves = trial, measured, "fallback_" + size, amount
        spent += kept_moves
        if spent > cap:
            raise ValueError("유지한 이동량이 누적 예산을 넘었어.")
        trace.append({
            "idx": index, "step": step, "rho_cap": rho_cap, "requested": quota,
            "kept_moves": kept_moves, "selected": selected, "spikes_before": before,
            "full_spikes": full_spikes, "half_spikes": half_spikes,
            "fallback_half_spikes": fallback_half_spikes, "fallback_quarter_spikes": fallback_quarter_spikes,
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
                "victim_backward": 0,
                "selector_forwards": step + fallback_calls,
                "fallback_selector_forwards": fallback_calls,
                "victim_forwards_total": forwards,
            })
    if any(after["spikes_adv"] < before["spikes_adv"] for before, after in zip(rows, rows[1:])):
        raise AssertionError("예산이 늘어난 뒤 유지된 스파이크 수가 줄었어.")
    return rows, trace



@torch.no_grad()
def label_record(victim, meter, student, record, device):
    x = record["x"].unsqueeze(0).to(device).float()
    step = round(float(record["context"][1]) * STEPS)
    cap_rho = CAPS[step]
    previous_rho = CAPS[step - 1] if step else 0.0
    full_quota = int(core.rt.budget(x, cap_rho)[0] - core.rt.budget(x, previous_rho)[0])
    state = core.extract_state(victim, meter, x)
    glob = core.conditioned_glob(state["glob"], record["context"])
    score = student(x, state["stem"], glob, state["deep"])[0]
    before = float(state["spikes"][0])
    cap = capacity.minimum_capacity_cap(x, full_quota)
    full = core.rt.plan_greedy(x[0], score, full_quota, cap, max_dt=MAX_DT)
    _, full_spikes, _ = measure(victim, meter, core.rt.apply_plan(x[0], full).unsqueeze(0))
    if full_spikes >= before or full_quota <= 1:
        return None
    half_quota = full_quota - full_quota // 2
    half = take_prefix(full, half_quota)
    _, half_spikes, _ = measure(victim, meter, core.rt.apply_plan(x[0], half).unsqueeze(0))
    if half_spikes > before:
        return None

    quota = int(record["k"])
    label_cap = capacity.minimum_capacity_cap(x, quota)
    field = record["target"].to(device).float()
    plan = core.rt.plan_greedy(x[0], field, quota, label_cap, max_dt=MAX_DT)
    direct.validate_plan(x[0], plan, quota, MAX_DT)
    trial = core.rt.apply_plan(x[0], plan).unsqueeze(0)
    core.rt.check_retiming(x, trial)
    _, spikes, _ = measure(victim, meter, trial)
    if spikes <= before:
        return None
    return {**record, "plan": tuple(value.cpu() for value in plan), "verified_spike_gain": spikes - before}


def collect_plans(victim, meter, student, dataset, ids, correction, correction_protocol, output, protocol, device):
    output.mkdir(parents=True, exist_ok=True)
    labels, inspected = [], 0
    for position, index in enumerate(ids, start=1):
        x, _ = dataset[index]
        digest = hashlib.sha256(x.numpy().tobytes()).hexdigest()
        source = correction / "corrections" / f"sample{position:03d}.pt"
        target = output / f"sample{position:03d}.pt"
        source_sha = core.sha(source)
        if target.is_file():
            group = torch.load(target, map_location="cpu", weights_only=False)
            if group["source_sha256"] != source_sha or group["protocol"] != protocol:
                raise ValueError("저장된 직접 이동 라벨의 출처가 달라.")
        else:
            saved = torch.load(source, map_location="cpu", weights_only=False)
            if saved["protocol"] != correction_protocol or saved["input_sha256"] != digest:
                raise ValueError("저장된 TRAIN 교정 입력이 달라.")
            records = [label_record(victim, meter, student, row, device) for row in saved["records"]]
            group = {"source_sha256": source_sha, "protocol": protocol,
                     "inspected": len(records), "labels": [row for row in records if row is not None]}
            core.atomic_save(target, group)
            print(f"TRAIN 이동 확인 {position}/{len(ids)}장 · 라벨 {len(group['labels'])}건", flush=True)
        labels.extend(group["labels"])
        inspected += group["inspected"]
    return labels, inspected


@torch.no_grad()
def evaluate(victim, meter, baseline, backup, dataset, ids, device):
    samples, trace = [], []
    baseline.eval()
    if backup is not None:
        backup.eval()
    for index in ids:
        x, label = dataset[index]
        first = x.unsqueeze(0).to(device)
        clean = measure(victim, meter, first)
        features = None

        def score(current, context, quota, step):
            nonlocal features
            state = core.extract_state(victim, meter, current)
            features = (state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])
            return baseline(current, *features)

        def fallback(current):
            return backup(current, *features)

        rows, steps = rollout(victim, meter, first, label, index, clean, score,
                              fallback_score=fallback if backup is not None else None)
        samples.extend(rows)
        trace.extend(steps)
    summary = core.summarize(samples, RHOS)
    for row in summary:
        same_rho = [r for r in samples if r["rho"] == row["rho"]]
        for key in ("victim_backward", "selector_forwards", "victim_forwards_total", "fallback_selector_forwards"):
            row[key] = core.finite_mean(r[key] for r in same_rho)
    return summary, trace


def train_actions(a, victim, meter, baseline, dataset, val_ids, records, protocol, output):
    actor = heads.PlanHeads(baseline).to(a.device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=LR)
    last = output / "last.pt"
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved["protocol"] != protocol:
            raise ValueError("직접 이동 학습 재개 설정이 달라.")
        actor.load_state_dict(saved["actor"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
    else:
        summary, trace = evaluate(victim, meter, baseline, None, dataset, val_ids, a.device)
        score, _ = core.validation_score(summary)
        saved = {
            "protocol": protocol, "epoch": 0, "best_epoch": 0, "best_score": score,
            "log": [{"epoch": 0, **row} for row in summary], "training": [],
            "best_trace": trace, "actor": direct.cpu_state(actor), "optimizer": optimizer.state_dict(),
        }
        core.atomic_save(last, saved)

    if records:
        for epoch in range(saved["epoch"] + 1, EPOCHS + 1):
            actor.train()
            order = list(range(len(records)))
            random.Random(SEED + epoch).shuffle(order)
            stats = []
            for i in order:
                record = records[i]
                loss, info = direct.decision_loss(actor(*direct.inputs(record, a.device)), record, a, mse_weight=0.0)
                if not bool(loss.isfinite()):
                    raise ValueError("직접 이동 학습 손실이 유한하지 않아.")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                stats.append((float(loss.detach()), info["move_overlap"]))
            summary, trace = evaluate(victim, meter, baseline, actor, dataset, val_ids, a.device)
            score, _ = core.validation_score(summary)
            saved["log"].extend({"epoch": epoch, **row} for row in summary)
            saved["training"].append({"epoch": epoch, "loss": core.finite_mean(s[0] for s in stats),
                                      "train_move_overlap": core.finite_mean(s[1] for s in stats)})
            if score > saved["best_score"]:
                saved.update(best_epoch=epoch, best_score=score,
                             best_actor=direct.cpu_state(actor), best_trace=trace)
            saved.update(epoch=epoch, actor=direct.cpu_state(actor), optimizer=optimizer.state_dict())
            core.atomic_save(last, saved)
            print(f"직접 이동 학습 epoch {epoch}/{EPOCHS} · 선택 epoch {saved['best_epoch']}", flush=True)
    if saved["best_epoch"] > 0:
        core.atomic_save(output / "best.pt", direct.actor_blob(
            protocol, saved["best_actor"], saved["best_epoch"], saved["best_score"], actor
        ))
    return saved


class FrameDataset:
    def __init__(self, raw, indices, shape, label_ids):
        self.items = {}
        for index in indices:
            events, label = raw[index]
            self.items[index] = event_frames(events, *shape), label_ids[str(label)]

    def __getitem__(self, index):
        return self.items[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--correction", type=Path, required=True)
    cli = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = SimpleNamespace(device=device, max_dt=MAX_DT)
    manifest = json.loads((cli.clean / "pilot_manifest.json").read_text(encoding="utf-8"))
    prior_path = cli.selector / "run.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    done = json.loads((cli.selector / "done.json").read_text(encoding="utf-8"))
    correction_path = cli.correction / "run.json"
    correction = json.loads(correction_path.read_text(encoding="utf-8"))
    checkpoint = cli.weights / "vgg/checkpoint_max.pth"
    best = cli.selector / "fit/best.pt"
    profile = checkpoint_settings(checkpoint)
    if (prior["format"] != "ncaltech101-vgg-tiny-selector-pilot-v1"
            or correction["format"] != "ncaltech101-vgg-correction-fit-v1"
            or prior["checkpoint_sha256"] != profile["checkpoint_sha256"]
            or profile["checkpoint_sha256"] != manifest["models"]["vgg"]["checkpoint_sha256"]
            or prior["schedule"] != list(CAPS) or prior["max_dt"] != MAX_DT
            or done["selected_epoch"] != 4 or done["selector_sha256"] != core.sha(best)
            or correction["base_selector_sha256"] != done["selector_sha256"]
            or correction["base_protocol_sha256"] != core.sha(prior_path)):
        raise ValueError("기존 selector와 TRAIN 교정 상태의 출처를 확인해 줘.")
    train, validation = prior["train"], prior["validation"]
    if train != correction["train"] or validation != correction["validation"] or set(train) & set(validation):
        raise ValueError("기존 TRAIN과 검증 구성을 확인해 줘.")
    raw = tonic.datasets.NCALTECH101(save_to=str(cli.data))
    classes = sorted(set(map(str, raw.targets)))
    if classes != manifest["classes"]:
        raise ValueError("N-Caltech101 클래스 매핑이 달라.")
    labels = {label: index for index, label in enumerate(classes)}
    indices = {f"{label}/{Path(path).name}": index
               for index, (label, path) in enumerate(zip(raw.targets, raw.data))}
    train_ids = [indices[name] for name in train]
    val_ids = [indices[name] for name in validation]
    dataset = FrameDataset(raw, [*train_ids, *val_ids], profile["shape"], labels)
    protocol = {
        "format": "ncaltech101-vgg-direct-action-fallback-v1", "evaluator_sha256": core.sha(__file__),
        "checkpoint_sha256": profile["checkpoint_sha256"], "base_selector_sha256": done["selector_sha256"],
        "source_protocol_sha256": core.sha(correction_path), "train": train, "validation": validation,
        "schedule": list(CAPS), "max_dt": MAX_DT, "epochs": EPOCHS, "lr": LR, "seed": SEED,
        "device": str(device), "torch_version": str(torch.__version__), "cudnn": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
    }
    save_or_match(cli.output / "run.json", protocol)
    baseline = core.load_student(best, device, prior)
    victim = build_victim(str(checkpoint), len(classes), device, alpha=1.0)
    meter = WorkloadMeter(victim)
    records, inspected = collect_plans(victim, meter, baseline, dataset, train_ids, cli.correction,
                                       correction, cli.output / "train_plans", protocol, device)
    torch.manual_seed(SEED)
    result = train_actions(a, victim, meter, baseline, dataset, val_ids, records, protocol, cli.output)
    core.write_csv(cli.output / "validation.csv", result["log"])
    if result["training"]:
        core.write_csv(cli.output / "training.csv", result["training"])
    core.write_csv(cli.output / "selected_steps.csv", result["best_trace"])
    core.atomic_json(cli.output / "done.json", {
        "inspected": inspected, "verified_plans": len(records), "selected_epoch": result["best_epoch"],
        "train_n": len(train_ids), "validation_n": len(val_ids),
    })
    print("N-Caltech101 VGG-SNN 직접 이동 학습 완료", flush=True)


if __name__ == "__main__":
    main()
