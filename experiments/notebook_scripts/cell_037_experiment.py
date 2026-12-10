
import argparse
import copy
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
SEED, STEPS, MAX_DT, EPOCHS = 2026, 4, 4, 5
MODELS = {"resnet18": "ResNet-18", "simplenet": "SimpleNet"}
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
def rollout(victim, meter, first, label, index, clean, score_fn, *, use_selector):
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
            half_quota = quota - quota // 2
            smaller = take_prefix(plan, half_quota)
            half = core.rt.apply_plan(current[0], smaller).unsqueeze(0)
            core.rt.check_retiming(first, half)
            measured_half = measure(victim, meter, half)
            forwards += 1
            half_spikes = measured_half[1]
            if half_spikes >= before:
                current, retained, selected, kept_moves = half, measured_half, "half", half_quota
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
def collect_train(a, victim, meter, dataset, ids, protocol, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for position, index in enumerate(ids, start=1):
        x, label = dataset[index]
        digest = hashlib.sha256(x.numpy().tobytes()).hexdigest()
        complete = folder / f"sample{index:05d}.json"
        expected = {"input_sha256": digest, "idx": index}
        files = [folder / f"sample{index:05d}_step{s}.pt" for s in range(1, STEPS + 1)]
        if complete.is_file() and all(path.is_file() for path in files):
            if json.loads(complete.read_text(encoding="utf-8")) != expected:
                raise ValueError(f"TRAIN 입력이 달라. {index}")
            continue

        first = x.unsqueeze(0).to(a.device)
        clean = measure(victim, meter, first)

        def teacher_score(current, context, quota, step):
            state = core.extract_state(victim, meter, current)
            gradient = core.teacher_gradient(victim, meter, current, "spikes")
            target = core.normalize_target(gradient, current) * core.site_mask(current)
            record = {
                "x": current[0].to(torch.int32).cpu(),
                "stem": state["stem"][0].half().cpu(), "glob": state["glob"][0].float().cpu(),
                "deep": state["deep"][0].half().cpu(), "target": target[0].half().cpu(),
                "context": torch.tensor(context), "k": quota, "idx": index, "step": step,
                "protocol": protocol,
            }
            if any(not bool(record[key].isfinite().all()) for key in ("stem", "glob", "deep", "target")):
                raise ValueError(f"TRAIN 특징이나 teacher 점수에 비유한 값이 있어. {index}")
            core.atomic_save(files[step - 1], record)
            return gradient

        rollout(victim, meter, first, label, index, clean, teacher_score, use_selector=False)
        core.atomic_json(complete, expected)
        print(f"TRAIN teacher 상태 {position}/{len(ids)}장 저장", flush=True)
    core.atomic_json(folder / "done.json", {
        "images": len(ids), "records": len(ids) * STEPS, "protocol": protocol,
    })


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
def compare(victim, meter, student, first, label, index):
    clean = measure(victim, meter, first)
    if min(clean[1:]) <= 0:
        raise ValueError(f"샘플 {index}의 clean 발화와 SynOps가 양수인지 확인해 줘.")

    def teacher_score(current, context, quota, step):
        return core.teacher_gradient(victim, meter, current, "spikes")

    def selector_score(current, context, quota, step):
        state = core.extract_state(victim, meter, current)
        return student(current, state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])

    teacher, _ = rollout(victim, meter, first, label, index, clean, teacher_score, use_selector=False)
    selector, _ = rollout(victim, meter, first, label, index, clean, selector_score, use_selector=True)
    return [
        {"variant": variant, **row}
        for variant, group in (("teacher", teacher), ("selector", selector))
        for row in group
    ]



def fit_model(key, a, checkpoint, profile, classes, dataset, train_names, val_names,
              train_ids, val_ids, teacher_rows, teacher_meta_path, output):
    device = a.device
    protocol = {
        "format": "ncaltech101-model-tiny-selector-pilot-v1", "model": key, "T": profile["shape"][0],
        "evaluator_sha256": core.sha(__file__), "checkpoint_sha256": profile["checkpoint_sha256"],
        "teacher_manifest_sha256": core.sha(teacher_meta_path), "teacher_target": "spike surrogate gradient",
        "train": train_names, "validation": val_names, "seed": SEED, "schedule": list(CAPS),
        "epochs": a.epochs, "hidden": a.hidden, "lr": a.lr, "mse_weight": a.mse_weight,
        "max_dt": MAX_DT, "batch_size": a.batch_size, "val_every": a.val_every,
        "loss": "existing normalized SPO+ and masked MSE, with per-sample minimum feasible source cap",
        "validation_selection": "existing validation score",
        "device": str(device), "torch_version": str(torch.__version__), "cudnn": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
    }
    save_or_match(output / "run.json", protocol)
    fit = output / "fit"
    if (output / "done.json").is_file():
        done = json.loads((output / "done.json").read_text(encoding="utf-8"))
        if done["selector_sha256"] != core.sha(fit / "best.pt") or not (output / "comparison.csv").is_file():
            raise ValueError("완료한 Tiny Selector의 가중치나 검증 표를 확인해 줘.")
        return protocol, done

    victim = build_victim(str(checkpoint), len(classes), device, alpha=1.0)
    meter = WorkloadMeter(victim)
    records = output / "teacher_train"
    collect_train(a, victim, meter, dataset, train_ids, protocol, records)

    original_loss = core.plan_loss

    def capacity_loss(pred, target, x, quotas, args):
        adapted = copy.copy(args)
        adapted.source_cap = capacity.minimum_capacity_cap(x[0], int(quotas[0]))
        return original_loss(pred, target, x, quotas, adapted)

    with patch.object(core, "evaluate", evaluate_selector), patch.object(core, "plan_loss", capacity_loss):
        selected = core.train(a, victim, meter, dataset, val_ids, [records], fit, protocol)
    student = core.load_student(selected, device, protocol)
    samples, summary = evaluate_selector(a, victim, meter, student, dataset, val_ids)
    core.write_csv(output / "selector_validation_samples.csv", samples)
    core.write_csv(output / "comparison.csv", [
        *[{"variant": "teacher", **row, "victim_backward": sum(x["victim_backward"] for x in teacher_rows if x["rho"] == row["rho"]) / len(val_ids),
           "selector_forwards": 0, "victim_forwards_total": sum(x["victim_forwards_total"] for x in teacher_rows if x["rho"] == row["rho"]) / len(val_ids)}
          for row in core.summarize(teacher_rows, RHOS)],
        *[{"variant": "selector", **row} for row in summary],
    ])
    done = {
        "train_n": len(train_ids), "validation_n": len(val_ids),
        "train_records": len(train_ids) * STEPS, "selected_epoch": student.meta["epoch"],
        "selector_sha256": core.sha(selected),
    }
    core.atomic_json(output / "done.json", done)
    return protocol, done


def evaluate_holdout(a, checkpoint, classes, dataset, names, ids, protocol, done, output):
    best = output / "fit/best.pt"
    folder = output / "holdout"
    save_or_match(folder / "run.json", {
        "format": "ncaltech101-model-selector-holdout-v1",
        "recordings": names, "epoch": done["selected_epoch"], "selector_sha256": core.sha(best),
        "training_protocol_sha256": core.sha(output / "run.json"), "evaluator_sha256": core.sha(__file__),
        "schedule": list(CAPS), "max_dt": MAX_DT,
    })
    victim = meter = student = None
    rows = []
    for position, (name, index) in enumerate(zip(names, ids), start=1):
        x, label = dataset[index]
        digest = hashlib.sha256(x.numpy().tobytes()).hexdigest()
        path = folder / f"sample{position:03d}.json"
        if path.is_file():
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["recording"] != name or result["input_sha256"] != digest:
                raise ValueError(f"저장된 홀드아웃 입력이 달라. {name}")
        else:
            if victim is None:
                victim = build_victim(str(checkpoint), len(classes), a.device, alpha=1.0)
                meter = WorkloadMeter(victim)
                student = core.load_student(best, a.device, protocol)
                if student.meta["epoch"] != done["selected_epoch"]:
                    raise ValueError("검증에서 선택한 epoch가 달라.")
            result = {"recording": name, "input_sha256": digest,
                      "rows": compare(victim, meter, student, x.unsqueeze(0).to(a.device), label, position)}
            core.atomic_json(path, result)
            print(f"홀드아웃 {position}/{len(ids)}장 저장", flush=True)
        rows.extend({"recording": name, **row} for row in result["rows"])

    summary = []
    for variant in ("teacher", "selector"):
        group = [row for row in rows if row["variant"] == variant]
        for row in core.summarize(group, RHOS):
            same_rho = [sample for sample in group if sample["rho"] == row["rho"]]
            summary.append({
                "variant": variant, **row,
                **{key: core.finite_mean(sample[key] for sample in same_rho)
                   for key in ("victim_backward", "selector_forwards", "victim_forwards_total")},
            })
    core.write_csv(folder / "samples.csv", rows)
    core.write_csv(folder / "comparison.csv", summary)
    core.atomic_json(folder / "done.json", {"n": len(ids), "selector_epoch": done["selected_epoch"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--vgg-fit", type=Path, required=True)
    parser.add_argument("--vgg-holdout", type=Path, required=True)
    cli = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = SimpleNamespace(
        device=device, seed=SEED, steps=STEPS, max_dt=MAX_DT, hidden=16,
        lr=0.001, epochs=EPOCHS, val_every=2, batch_size=1, mse_weight=0.1, source_cap=0,
    )
    manifest = json.loads((cli.clean / "pilot_manifest.json").read_text(encoding="utf-8"))
    teacher_meta_path = cli.teacher / "run.json"
    teacher = json.loads(teacher_meta_path.read_text(encoding="utf-8"))
    vgg_train = json.loads((cli.vgg_fit / "run.json").read_text(encoding="utf-8"))
    vgg_eval = json.loads((cli.vgg_holdout / "run.json").read_text(encoding="utf-8"))
    train_names, val_names, hold_names = vgg_train["train"], vgg_train["validation"], vgg_eval["recordings"]
    names = [*train_names, *val_names, *hold_names]
    if len(set(names)) != len(names) or set(names) != set(manifest["recordings"]):
        raise ValueError("VGG-SNN과 공통으로 사용할 TRAIN·검증·홀드아웃 구성을 확인해 줘.")
    if (teacher["format"] != "ncaltech101-three-model-verified-spike-teacher-v1"
            or teacher["recordings"] != val_names or teacher["schedule"] != list(CAPS)
            or teacher["max_dt"] != MAX_DT or teacher["objective"] != "spikes"):
        raise ValueError("세 모델 teacher의 검증 샘플과 이동 설정을 확인해 줘.")

    raw = tonic.datasets.NCALTECH101(save_to=str(cli.data))
    classes = sorted(set(map(str, raw.targets)))
    if classes != manifest["classes"]:
        raise ValueError("N-Caltech101 클래스 매핑이 clean 파일럿과 달라.")
    labels = {name: index for index, name in enumerate(classes)}
    path_index = {f"{label}/{Path(path).name}": index
                  for index, (label, path) in enumerate(zip(raw.targets, raw.data))}
    train_ids, val_ids, hold_ids = ([path_index[name] for name in group]
                                  for group in (train_names, val_names, hold_names))
    for key, display in MODELS.items():
        print(f"{display} Tiny Selector 학습 및 홀드아웃 평가", flush=True)
        checkpoint = cli.weights / key / "checkpoint_max.pth"
        profile = checkpoint_settings(checkpoint)
        if (profile["checkpoint_sha256"] != manifest["models"][key]["checkpoint_sha256"]
                or profile["checkpoint_sha256"] != teacher["checkpoint_sha256"][key]):
            raise ValueError(f"{display} 분류기 가중치가 기존 teacher와 달라.")
        dataset = FrameDataset(raw, [*train_ids, *val_ids, *hold_ids], profile["shape"], labels)
        reference = []
        for position, (index, name) in enumerate(zip(val_ids, val_names), start=1):
            saved = json.loads((cli.teacher / key / f"sample{position:02d}.json").read_text(encoding="utf-8"))
            digest = hashlib.sha256(dataset[index][0].numpy().tobytes()).hexdigest()
            if saved["recording"] != name or saved["input_sha256"] != digest:
                raise ValueError(f"{display} teacher와 검증 입력이 달라. {name}")
            reference.extend(saved["rows"])
        output = cli.output / key
        protocol, done = fit_model(key, a, checkpoint, profile, classes, dataset, train_names, val_names,
                                   train_ids, val_ids, reference, teacher_meta_path, output)
        evaluate_holdout(a, checkpoint, classes, dataset, hold_names, hold_ids, protocol, done, output)
    print(f"세 모델의 공통 홀드아웃 {len(hold_names)}장 비교 준비 완료", flush=True)


if __name__ == "__main__":
    main()
