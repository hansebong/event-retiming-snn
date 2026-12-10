
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
import tonic

import check_capacity_cap as capacity
import run_aligned_dagger as core
from eval_nmnist_subset import save_or_match
from victim import WorkloadMeter, build_victim

MODELS = {"resnet18": "ResNet-18", "vgg": "VGG-SNN", "simplenet": "SimpleNet"}
RHOS = (0.1, 0.2, 0.3)
SEED, N_SAMPLES, STEPS, MAX_DT = 2026, 16, 4, 4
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
def verified_teacher(victim, meter, first, label, index, clean):
    current = first.clone()
    retained = clean
    spent, prior_cap, forwards = 0, 0, 1
    rows, trace = [], []
    for step, rho_cap in enumerate(CAPS, start=1):
        cap = int(core.rt.budget(first, rho_cap)[0])
        quota = cap - prior_cap
        prior_cap = cap
        gradient = core.teacher_gradient(victim, meter, current, "spikes")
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
                "victim_backward": step, "victim_forwards_total": forwards,
            })
    if any(after["spikes_adv"] < before["spikes_adv"] for before, after in zip(rows, rows[1:])):
        raise AssertionError("예산이 늘어난 뒤 유지된 스파이크 수가 줄었어.")
    return rows, trace


def pilot_records(raw, manifest):
    classes = sorted(set(map(str, raw.targets)))
    if classes != manifest["classes"]:
        raise ValueError("clean 파일럿과 N-Caltech101 클래스 순서가 달라.")
    paths = {
        f"{label}/{Path(path).name}": index
        for index, (label, path) in enumerate(zip(raw.targets, raw.data))
    }
    chosen = random.Random(SEED).sample(manifest["recordings"], N_SAMPLES)
    return classes, [(paths[name], name) for name in chosen]


def read_result(path, recording, digest):
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["recording"] != recording or result["input_sha256"] != digest:
        raise ValueError(f"저장된 입력이 달라. {recording}")
    if tuple(row["rho"] for row in result["rows"]) != RHOS:
        raise ValueError(f"저장된 ρ 결과가 빠졌어. {recording}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--vgg", type=Path, required=True)
    cli = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runtime = {
        "device": str(device), "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "torch_version": str(torch.__version__), "cudnn": torch.backends.cudnn.version(),
    }
    manifest = json.loads((cli.clean / "pilot_manifest.json").read_text(encoding="utf-8"))
    prior_file = cli.teacher / "run.json"
    prior = json.loads(prior_file.read_text(encoding="utf-8"))
    raw = tonic.datasets.NCALTECH101(save_to=str(cli.data))
    classes, picked = pilot_records(raw, manifest)
    label_ids = {label: index for index, label in enumerate(classes)}
    recordings = [name for _, name in picked]
    if (prior["format"] != "ncaltech101-spike-teacher-pilot-v1" or prior["recordings"] != recordings
            or prior["steps"] != STEPS or prior["max_dt"] != MAX_DT or prior["rhos"] != list(RHOS)):
        raise ValueError("기존 파일럿의 샘플과 teacher 설정을 확인해 줘.")

    checkpoints = {key: cli.weights / key / "checkpoint_max.pth" for key in MODELS}
    settings = {key: checkpoint_settings(path) for key, path in checkpoints.items()}
    for key, profile in settings.items():
        if profile["checkpoint_sha256"] != manifest["models"][key]["checkpoint_sha256"]:
            raise ValueError(f"{MODELS[key]} 가중치가 기존 파일럿과 달라.")
    policy = "measure the full plan; if spikes fall, measure its highest-ranked half using the same gradient"
    common = {
        "teacher_manifest_sha256": core.sha(prior_file), "recordings": recordings,
        "objective": "spikes", "schedule": list(CAPS), "max_dt": MAX_DT, "policy": policy, **runtime,
    }
    vgg_manifest_path = cli.vgg / "run.json"
    reuse_vgg = False
    if vgg_manifest_path.is_file():
        previous = json.loads(vgg_manifest_path.read_text(encoding="utf-8"))
        expected = {**common, "checkpoint_sha256": settings["vgg"]["checkpoint_sha256"],
                    "format": "ncaltech101-vgg-verified-spike-teacher-v1"}
        reuse_vgg = all(previous.get(key) == value for key, value in expected.items())
    save_or_match(cli.output / "run.json", {
        "format": "ncaltech101-three-model-verified-spike-teacher-v1",
        "evaluator_sha256": core.sha(__file__), **common,
        "checkpoint_sha256": {key: profile["checkpoint_sha256"] for key, profile in settings.items()},
        "vgg_source_sha256": core.sha(vgg_manifest_path) if reuse_vgg else None,
    })

    summary, cost, all_steps = [], [], []
    for key, name in MODELS.items():
        folder = cli.output / key
        folder.mkdir(exist_ok=True)
        victim = meter = None
        original, checked = [], []
        vgg_cached = 0
        for position, (index, recording) in enumerate(picked, start=1):
            events, label = raw[index]
            label = label_ids[str(label)]
            frames = event_frames(events, *settings[key]["shape"])
            digest = hashlib.sha256(frames.numpy().tobytes()).hexdigest()
            filename = f"sample{position:02d}.json"
            reference = read_result(cli.teacher / key / filename, recording, digest)
            path = folder / filename
            prior_vgg = cli.vgg / filename
            if path.is_file():
                result = read_result(path, recording, digest)
            elif key == "vgg" and reuse_vgg and prior_vgg.is_file():
                result = read_result(prior_vgg, recording, digest)
                result["source"] = "prior_vgg"
                core.atomic_json(path, result)
            else:
                if victim is None:
                    victim = build_victim(str(checkpoints[key]), len(classes), device, alpha=1.0)
                    meter = WorkloadMeter(victim)
                first = frames.unsqueeze(0).to(device)
                with torch.no_grad():
                    clean = measure(victim, meter, first)
                if min(clean[1:]) <= 0:
                    raise ValueError(f"clean 스파이크와 SynOps 수를 확인해 줘. {recording}")
                rows, steps = verified_teacher(victim, meter, first, label, position, clean)
                result = {"recording": recording, "input_sha256": digest,
                          "rows": rows, "steps": steps, "source": "measured"}
                core.atomic_json(path, result)
                print(f"{name} {position}/{len(picked)} 저장 완료", flush=True)

            vgg_cached += int(result.get("source") == "prior_vgg")
            original.extend(reference["rows"])
            checked.extend(result["rows"])
            all_steps.extend({"model": name, **step} for step in result["steps"])
        for variant, group in (("original", original), ("verified", checked)):
            summary.extend({"model": name, "variant": variant, **row}
                           for row in core.summarize(group, RHOS))
        for rho in RHOS:
            group = [r for r in checked if r["rho"] == rho]
            cost.append({"model": name, "rho": rho,
                         "mean_victim_backward": core.finite_mean(r["victim_backward"] for r in group),
                         "mean_victim_forwards": core.finite_mean(r["victim_forwards_total"] for r in group)})
        matches = sum(a["spikes_clean"] == b["spikes_clean"] for a, b in zip(original, checked))
        print(f"{name} clean 발화 일치 {matches}/{len(checked)} · 기존 확인 결과 재사용 {vgg_cached}장", flush=True)
        del victim, meter

    core.write_csv(cli.output / "summary.csv", summary)
    core.write_csv(cli.output / "cost.csv", cost)
    core.write_csv(cli.output / "steps.csv", all_steps)


if __name__ == "__main__":
    main()
