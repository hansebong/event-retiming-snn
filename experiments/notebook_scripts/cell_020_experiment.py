
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import tonic

import check_capacity_cap as capacity
import run_aligned_dagger as core
from eval_nmnist_subset import save_or_match
from victim import WorkloadMeter, build_victim

RHOS = (0.1, 0.2, 0.3)
STEPS, MAX_DT = 4, 4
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
    clean_path = cli.clean / "pilot_manifest.json"
    protocol_path = cli.selector / "run.json"
    manifest = json.loads(clean_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    done = json.loads((cli.selector / "done.json").read_text(encoding="utf-8"))
    best = cli.selector / "fit" / "best.pt"
    checkpoint = cli.weights / "vgg/checkpoint_max.pth"
    settings = checkpoint_settings(checkpoint)
    if (protocol["format"] != "ncaltech101-vgg-tiny-selector-pilot-v1"
            or protocol["checkpoint_sha256"] != settings["checkpoint_sha256"]
            or settings["checkpoint_sha256"] != manifest["models"]["vgg"]["checkpoint_sha256"]
            or protocol["schedule"] != list(CAPS) or protocol["max_dt"] != MAX_DT
            or done["selected_epoch"] != 4 or core.sha(best) != done["selector_sha256"]):
        raise ValueError("기존에 선택한 epoch 4와 VGG-SNN 가중치 또는 이동 설정을 확인해 줘.")

    train, validation = set(protocol["train"]), set(protocol["validation"])
    pool = manifest["recordings"]
    if len(pool) != len(set(pool)) or train & validation or not (train | validation).issubset(pool):
        raise ValueError("파일럿 기록과 Tiny Selector의 TRAIN·검증 구성을 확인해 줘.")
    names = [name for name in pool if name not in train and name not in validation]
    if len(names) != len(pool) - done["train_n"] - done["validation_n"]:
        raise ValueError("홀드아웃 샘플 수가 맞지 않아.")
    raw = tonic.datasets.NCALTECH101(save_to=str(cli.data))
    classes = sorted(set(map(str, raw.targets)))
    if classes != manifest["classes"]:
        raise ValueError("N-Caltech101 클래스 매핑이 clean 파일럿과 달라.")
    label_ids = {name: i for i, name in enumerate(classes)}
    path_index = {f"{label}/{Path(path).name}": index
                  for index, (label, path) in enumerate(zip(raw.targets, raw.data))}
    save_or_match(cli.output / "run.json", {
        "format": "ncaltech101-vgg-selector-holdout-v1",
        "evaluator_sha256": core.sha(__file__), "clean_manifest_sha256": core.sha(clean_path),
        "training_protocol_sha256": core.sha(protocol_path), "epoch": done["selected_epoch"],
        "selector_sha256": done["selector_sha256"], "checkpoint_sha256": settings["checkpoint_sha256"],
        "recordings": names, "rhos": list(RHOS), "schedule": list(CAPS), "max_dt": MAX_DT,
        "scope": "clean pilot recordings unused in Tiny Selector fitting and checkpoint selection",
        "device": str(device), "torch_version": str(torch.__version__), "cudnn": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
    })

    victim = meter = student = None
    results = []
    for position, name in enumerate(names, start=1):
        events, label = raw[path_index[name]]
        frames = event_frames(events, *settings["shape"])
        digest = hashlib.sha256(frames.numpy().tobytes()).hexdigest()
        path = cli.output / f"sample{position:03d}.json"
        if path.is_file():
            result = json.loads(path.read_text(encoding="utf-8"))
            if result["recording"] != name or result["input_sha256"] != digest:
                raise ValueError(f"저장된 홀드아웃 입력이 달라. {name}")
        else:
            if victim is None:
                victim = build_victim(str(checkpoint), len(classes), device, alpha=1.0)
                meter = WorkloadMeter(victim)
                student = core.load_student(best, device, protocol)
                if student.meta["epoch"] != done["selected_epoch"]:
                    raise ValueError("선택 epoch가 완료 기록과 달라.")
            first = frames.unsqueeze(0).to(device)
            rows = compare(victim, meter, student, first, label_ids[str(label)], position)
            result = {"recording": name, "input_sha256": digest, "rows": rows}
            core.atomic_json(path, result)
            print(f"홀드아웃 {position}/{len(names)}장 저장 완료", flush=True)
        results.extend({"recording": name, **row} for row in result["rows"])

    summary = []
    for variant in ("teacher", "selector"):
        group = [row for row in results if row["variant"] == variant]
        for row in core.summarize(group, RHOS):
            same_rho = [sample for sample in group if sample["rho"] == row["rho"]]
            summary.append({
                "variant": variant, **row,
                **{key: core.finite_mean(sample[key] for sample in same_rho)
                   for key in ("victim_backward", "selector_forwards", "victim_forwards_total")},
            })
    core.write_csv(cli.output / "samples.csv", results)
    core.write_csv(cli.output / "comparison.csv", summary)
    core.atomic_json(cli.output / "done.json", {"n": len(names), "selector_epoch": done["selected_epoch"]})
    print(f"N-Caltech101 Tiny Selector 홀드아웃 {len(names)}장 완료", flush=True)


if __name__ == "__main__":
    main()
