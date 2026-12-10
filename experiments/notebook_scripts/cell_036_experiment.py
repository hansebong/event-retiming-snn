
import argparse
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import torch
import tonic

import check_capacity_cap as capacity
import run_aligned_dagger as core
from eval_nmnist_subset import save_or_match
from victim import WorkloadMeter, build_victim

MODELS = {"vgg": "VGG-SNN"}
RHOS = (0.2, 0.3)
SEED, N_SAMPLES, STEPS, MAX_DT = 2026, 16, 4, 4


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


@torch.no_grad()
def teacher_attack(a, victim, meter, first, label, index, rho, clean):
    current, steps = first.clone(), []
    prediction = clean[0]

    def remember_prediction(_module, _inputs, logits):
        nonlocal prediction
        prediction = int(logits.detach().argmax(1)[0])

    with victim.register_forward_hook(remember_prediction):
        for step in range(a.steps):
            gradient = core.teacher_gradient(victim, meter, current, "spikes")
            spikes_before = float(meter.spikes[0])
            quota, _ = core.schedule(first, rho, step, a.steps)
            cap = capacity.minimum_capacity_cap(current, quota)
            plan = core.rt.plan_greedy(current[0], gradient[0], quota, cap, max_dt=a.max_dt)
            src, dst, amount = plan
            moved = int(amount.sum())
            if moved != quota:
                raise ValueError("단계별 이동 예산이 이전 teacher와 달라.")
            field = gradient[0].flatten()
            linear = float(((field[dst] - field[src]) * amount).sum())
            steps.append({
                "idx": index, "rho": rho, "step": step + 1,
                "planned": quota, "moved": moved, "source_cap": cap,
                "spikes_before": spikes_before, "pred_before": prediction,
                "gradient_estimated_delta": linear,
            })
            current = core.rt.apply_plan(current[0], plan).unsqueeze(0)
            core.rt.check_retiming(first, current)
        pred, spikes, synops = measure(victim, meter, current)

    for step, following in zip(steps, steps[1:] + [{"spikes_before": spikes, "pred_before": pred}]):
        step["spikes_after"] = following["spikes_before"]
        step["spike_delta_pp"] = 100 * (step["spikes_after"] - step["spikes_before"]) / clean[1]
        step["spike_increase_after_pct"] = 100 * (step["spikes_after"] / clean[1] - 1)
        step["clean_prediction_kept"] = int(following["pred_before"] == clean[0])
    row = {
        "idx": index, "rho": rho, "label": label,
        "clean_ok": int(clean[0] == label), "adv_ok": int(pred == label), "keep": int(pred == clean[0]),
        "spikes_clean": clean[1], "spikes_adv": spikes, "synops_clean": clean[2], "synops_adv": synops,
        "spike_ratio": core.relative(spikes, clean[1]), "synops_ratio": core.relative(synops, clean[2]),
        "rho_eff": float(core.rt.rho_eff(first, current)[0]),
        "victim_backward": a.steps, "selector_forwards": 0, "teacher_forward": a.steps + 1,
    }
    return row, steps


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    cli = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = SimpleNamespace(steps=STEPS, max_dt=MAX_DT)
    manifest = json.loads((cli.clean / "pilot_manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != "ncaltech101-clean-compatibility-pilot-v1":
        raise ValueError("실행했던 N-Caltech101 clean 파일럿을 확인해 줘.")
    raw = tonic.datasets.NCALTECH101(save_to=str(cli.data))
    classes, picked = pilot_records(raw, manifest)
    original_run = json.loads((cli.teacher / "run.json").read_text(encoding="utf-8"))
    if (original_run["recordings"] != [name for _, name in picked] or original_run["steps"] != STEPS
            or original_run["max_dt"] != MAX_DT or original_run["objective"] != "spikes"):
        raise ValueError("기존 teacher의 샘플과 이동 설정이 달라.")
    label_ids = {label: index for index, label in enumerate(classes)}
    checkpoints = {key: cli.weights / key / "checkpoint_max.pth" for key in MODELS}
    settings = {key: checkpoint_settings(path) for key, path in checkpoints.items()}
    for key, profile in settings.items():
        if profile["checkpoint_sha256"] != manifest["models"][key]["checkpoint_sha256"]:
            raise ValueError(f"{MODELS[key]} 가중치가 clean 파일럿과 달라.")
    save_or_match(cli.output / "run.json", {
        "format": "ncaltech101-vgg-spike-step-audit-v1",
        "teacher_manifest_sha256": core.sha(cli.teacher / "run.json"),
        "evaluator_sha256": core.sha(__file__),
        "clean_manifest_sha256": core.sha(cli.clean / "pilot_manifest.json"),
        "recordings": [name for _, name in picked],
        "sampling": "fixed exploratory subset of clean pilot; unknown victim training overlap",
        "objective": "spikes", "steps": STEPS, "max_dt": MAX_DT, "rhos": list(RHOS),
        "teacher": "spike surrogate gradient, full quota, minimum feasible source cap",
        "device": str(device), "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "torch_version": str(torch.__version__), "cudnn": torch.backends.cudnn.version(),
    })

    summary = []
    for key, name in MODELS.items():
        model_out = cli.output / key
        model_out.mkdir(exist_ok=True)
        victim = meter = None
        samples, traces = [], []
        for position, (index, recording) in enumerate(picked, start=1):
            events, label = raw[index]
            label = label_ids[str(label)]
            frames = event_frames(events, *settings[key]["shape"])
            digest = hashlib.sha256(frames.numpy().tobytes()).hexdigest()
            reference_path = cli.teacher / key / f"sample{position:02d}.json"
            reference = json.loads(reference_path.read_text(encoding="utf-8"))
            if reference["recording"] != recording or reference["input_sha256"] != digest:
                raise ValueError(f"이전 teacher의 입력이 달라. {recording}")
            previous = {row["rho"]: row for row in reference["rows"]}
            result_path = model_out / f"sample{position:02d}.json"
            if result_path.is_file():
                result = json.loads(result_path.read_text(encoding="utf-8"))
                if result["recording"] != recording or result["input_sha256"] != digest:
                    raise ValueError(f"저장된 {name} 입력이 달라. {recording}")
            else:
                if victim is None:
                    victim = build_victim(str(checkpoints[key]), len(classes), device, alpha=1.0)
                    meter = WorkloadMeter(victim)
                first = frames.unsqueeze(0).to(device)
                with torch.no_grad():
                    clean = measure(victim, meter, first)
                if min(clean[1:]) <= 0:
                    raise ValueError(f"{recording} clean 스파이크와 SynOps 수를 확인해 줘.")
                rows, steps = [], []
                for rho in RHOS:
                    row, trace = teacher_attack(a, victim, meter, first, label, position, rho, clean)
                    old = previous[rho]
                    rows.append({"recording": recording, **row, "pilot_spike_ratio": old["spike_ratio"],
                                 "pilot_clean_spikes": old["spikes_clean"], "pilot_adv_spikes": old["spikes_adv"]})
                    steps.extend(trace)
                result = {"recording": recording, "input_sha256": digest, "rows": rows, "steps": steps}
                core.atomic_json(result_path, result)
                print(f"{name} {position}/{len(picked)} 저장 완료", flush=True)
            samples.extend(result["rows"])
            traces.extend(result["steps"])
        core.write_csv(model_out / "samples.csv", samples)
        core.write_csv(model_out / "steps.csv", traces)
        summary.extend({"model": name, **row} for row in core.summarize(samples, RHOS))
        del victim, meter
    core.write_csv(cli.output / "summary.csv", summary)
    print("N-Caltech101 VGG-SNN 단계별 진단 완료", flush=True)


if __name__ == "__main__":
    main()
