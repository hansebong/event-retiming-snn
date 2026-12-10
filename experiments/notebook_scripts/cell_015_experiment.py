
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
import tonic

from victim import WorkloadMeter, build_victim

MODELS = {"resnet18": "ResNet-18", "vgg": "VGG-SNN", "simplenet": "SimpleNet"}
SEED, BATCH_SIZE = 2026, 4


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


def balanced_sample(raw):
    by_class = defaultdict(list)
    for index, label in enumerate(raw.targets):
        by_class[str(label)].append(index)
    classes = sorted(by_class)
    if len(classes) != 101:
        raise ValueError(f"N-Caltech101 클래스가 101개여야 해. 읽은 클래스 수 {len(classes)}")
    rng = random.Random(SEED)
    picked = []
    for label_id, name in enumerate(classes):
        ordered = sorted(by_class[name], key=lambda index: Path(raw.data[index]).name)
        index = rng.choice(ordered)
        picked.append((index, label_id, name, Path(raw.data[index]).name))
    return classes, picked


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


@torch.no_grad()
def clean_inference(victim, images, device):
    meter = WorkloadMeter(victim)
    predictions, spikes = [], []
    for start in range(0, len(images), BATCH_SIZE):
        x = torch.stack(images[start:start + BATCH_SIZE]).to(device)
        with meter.record():
            logits = victim(x)
        if logits.shape != (len(x), 101) or not bool(torch.isfinite(logits).all()):
            raise ValueError("101개 클래스의 유한한 clean logits를 확인해 줘.")
        values = meter.spikes
        if not bool(torch.isfinite(values).all()):
            raise ValueError("유한한 스파이크 수를 확인해 줘.")
        predictions.extend(logits.argmax(1).tolist())
        spikes.extend(values.tolist())
    return predictions, spikes


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    cli = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    checkpoints = {key: cli.weights / key / "checkpoint_max.pth" for key in MODELS}
    settings = {key: checkpoint_settings(path) for key, path in checkpoints.items()}
    if len({item["training_manifest_sha256"] for item in settings.values()}) != 1:
        raise ValueError("세 가중치의 원래 데이터 매니페스트 해시가 서로 달라.")

    print("N-Caltech101 원본 이벤트 확인 중. 처음이면 Tonic이 내려받아.", flush=True)
    raw = tonic.datasets.NCALTECH101(save_to=str(cli.data))
    classes, picked = balanced_sample(raw)
    frames = {item["shape"]: [] for item in settings.values()}
    event_counts = []
    for index, _, label, _ in picked:
        events, raw_label = raw[index]
        if str(raw_label) != label:
            raise ValueError("파일과 클래스 이름이 달라.")
        for shape, items in frames.items():
            items.append(event_frames(events, *shape))
        event_counts.append(len(events))

    summary, samples = [], []
    for key, name in MODELS.items():
        profile = settings[key]
        t_len, height, width = profile["shape"]
        print(f"{name} clean 추론 · {t_len}프레임 · {height}×{width}", flush=True)
        victim = build_victim(str(checkpoints[key]), len(classes), device, alpha=1.0)
        if victim.net.input_norm != "log1p":
            raise ValueError("가중치의 log1p 전처리가 적용되는지 확인해 줘.")
        predictions, spikes = clean_inference(victim, frames[profile["shape"]], device)
        correct = sum(pred == label for (_, label, _, _), pred in zip(picked, predictions))
        summary.append({
            "model": name, "frames": t_len, "input": f"{height}×{width}", "n": len(picked),
            "pilot_accuracy_pct": 100 * correct / len(picked),
            "mean_clean_spikes": float(np.mean(spikes)),
            "recorded_validation_accuracy_pct": 100 * profile["recorded_validation_accuracy"],
            "recorded_validation_n": profile["validation_n"],
        })
        for (_, label_id, label, basename), event_count, pred, count in zip(picked, event_counts, predictions, spikes):
            samples.append({
                "model": name, "recording": f"{label}/{basename}", "label": label, "label_id": label_id,
                "prediction": classes[pred], "prediction_id": pred, "correct": int(pred == label_id),
                "events": event_count, "clean_spikes": count,
            })
        del victim

    cli.output.mkdir(parents=True, exist_ok=True)
    write_csv(cli.output / "summary.csv", summary)
    write_csv(cli.output / "samples.csv", samples)
    manifest = {
        "format": "ncaltech101-clean-compatibility-pilot-v1",
        "scope": "exploratory clean inference; original training/validation membership unavailable",
        "sampling": "one recording per sorted class; seeded choice from sorted filenames",
        "seed": SEED, "classes": classes, "recordings": [f"{r[2]}/{r[3]}" for r in picked],
        "time": "ten equal-duration bins over each recording",
        "spatial": "map each recording's observed extent directly into the checkpoint input grid",
        "normalization": "log1p inside the victim after integer event counting",
        "models": settings, "device": str(device),
        "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "torch_version": str(torch.__version__),
    }
    (cli.output / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("N-Caltech101 clean 파일럿 완료", flush=True)


if __name__ == "__main__":
    main()
