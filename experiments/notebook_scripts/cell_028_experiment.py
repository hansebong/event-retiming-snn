
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import tonic

import check_capacity_cap as capacity
import run_aligned_dagger as core
import finetune_plan_heads as heads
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
def rollout(victim, meter, first, label, index, clean, score_fn, *, fallback_score=None, snapshots=None):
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
        if snapshots is not None:
            snapshots.append({"x": current, "measured": retained, "spent": spent, "origin": "direct"})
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
def anchor_path(victim, meter, student, backup, first, label, index, clean):
    features = None

    def score_fn(current, context, quota, step):
        nonlocal features
        state = core.extract_state(victim, meter, current)
        features = (state["stem"], core.conditioned_glob(state["glob"], context), state["deep"])
        return student(current, *features)

    def backup_score(current):
        return backup(current, *features)

    snapshots = []
    rows, _ = rollout(victim, meter, first, label, index, clean, score_fn,
                      fallback_score=backup_score, snapshots=snapshots)
    return rows, snapshots


def outcome(first, node, label, index, rho, clean, forwards, backwards, selector_calls):
    pred, spikes, synops = node["measured"]
    return {
        "idx": index, "rho": rho, "label": label, "clean_ok": int(clean[0] == label),
        "adv_ok": int(pred == label), "keep": int(pred == clean[0]),
        "spikes_clean": clean[1], "spikes_adv": spikes,
        "synops_clean": clean[2], "synops_adv": synops,
        "spike_ratio": core.relative(spikes, clean[1]), "synops_ratio": core.relative(synops, clean[2]),
        "rho_eff": float(core.rt.rho_eff(first, node["x"])[0]),
        "victim_backward": backwards, "victim_forwards_total": forwards,
        "selector_forwards": selector_calls, "origin": node["origin"], "spent": node["spent"],
    }


@torch.no_grad()
def search(victim, meter, student, backup, first, label, index):
    clean = measure(victim, meter, first)
    if min(clean[1:]) <= 0:
        raise ValueError("clean 발화와 SynOps가 양수인지 확인해 줘.")
    reference, anchors = anchor_path(victim, meter, student, backup, first, label, index, clean)
    references = {row["rho"]: row for row in reference}
    start = {"x": first, "measured": clean, "spent": 0, "origin": "clean"}
    beam, preserving = [start], start
    results, trace = [], []
    forwards = backwards = selector_calls = prior_cap = 0
    events = max(float(first.sum()), 1.0)

    for step, (rho_cap, anchor) in enumerate(zip(CAPS, anchors), start=1):
        cap = int(core.rt.budget(first, rho_cap)[0])
        quota = cap - prior_cap
        target_rho = 0.3 if rho_cap > 0.2 else rho_cap
        target_cap = int(core.rt.budget(first, target_rho)[0])
        context = (target_rho, (step - 1) / STEPS, (target_cap - prior_cap) / events)
        prior_cap = cap
        candidates = [anchor, preserving, *beam]
        tested = 0
        if quota > 0:
            half = quota - quota // 2
            sizes = tuple(dict.fromkeys((quota, half, half - half // 2)))
            for parent in beam:
                x = parent["x"]
                state = core.extract_state(victim, meter, x)
                glob = core.conditioned_glob(state["glob"], context)
                scalar = student(x, state["stem"], glob, state["deep"])
                destination, residual = backup(x, state["stem"], glob, state["deep"])
                gradient = core.teacher_gradient(victim, meter, x, "spikes")
                forwards += 2
                backwards += 1
                selector_calls += 2
                for size in sizes:
                    source_cap = capacity.minimum_capacity_cap(x, size)
                    plans = (
                        ("tiny_selector", core.rt.plan_greedy(x[0], scalar[0], size, source_cap, max_dt=MAX_DT)),
                        ("direct_planheads", heads.actor_plan(x[0], destination[0], residual[0], size, MAX_DT)),
                        ("spike_gradient", core.rt.plan_greedy(x[0], gradient[0], size, source_cap, max_dt=MAX_DT)),
                    )
                    for origin, plan in plans:
                        if int(plan[2].sum()) != size or parent["spent"] + size > cap:
                            raise ValueError("탐색 후보가 이동 예산을 넘거나 채우지 못했어.")
                        trial = core.rt.apply_plan(x[0], plan).unsqueeze(0)
                        core.rt.check_retiming(first, trial)
                        measured = measure(victim, meter, trial)
                        forwards += 1
                        tested += 1
                        candidates.append({"x": trial, "measured": measured,
                                           "spent": parent["spent"] + size, "origin": origin})

        def rank(node):
            pred, spikes, _ = node["measured"]
            return spikes, pred == clean[0], -node["spent"]

        best = max(candidates, key=rank)
        preserving = max((node for node in candidates if node["measured"][0] == clean[0]), key=rank)
        if (best["spent"] > cap or preserving["spent"] > cap or
                best["measured"][1] < anchor["measured"][1]):
            raise ValueError("탐색에서 원래 경로의 발화 또는 예산을 확인해 줘.")
        # Retain the original branch and the highest-spike branch for the next step.
        if torch.equal(anchor["x"], best["x"]):
            beam = [min((anchor, best), key=lambda node: node["spent"])]
        else:
            beam = [anchor, best]
        trace.append({"idx": index, "step": step, "rho_cap": rho_cap, "tested": tested,
                      "best_origin": best["origin"], "preserving_origin": preserving["origin"]})
        if rho_cap in RHOS:
            baseline = references[rho_cap]
            results.append({
                "variant": "direct", **{k: v for k, v in baseline.items() if k != "fallback_selector_forwards"},
                "origin": "direct", "spent": anchor["spent"],
            })
            for variant, node in (("search", best), ("search_keep", preserving)):
                row = outcome(first, node, label, index, rho_cap, clean,
                              baseline["victim_forwards_total"] + forwards, backwards,
                              baseline["selector_forwards"] + selector_calls)
                results.append({"variant": variant, **row})
    return results, trace



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--selector", type=Path, required=True)
    parser.add_argument("--action", type=Path, required=True)
    cli = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = json.loads((cli.clean / "pilot_manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((cli.selector / "run.json").read_text(encoding="utf-8"))
    done = json.loads((cli.selector / "done.json").read_text(encoding="utf-8"))
    action_protocol = json.loads((cli.action / "run.json").read_text(encoding="utf-8"))
    action_done = json.loads((cli.action / "done.json").read_text(encoding="utf-8"))
    baseline_path, backup_path = cli.selector / "fit/best.pt", cli.action / "best.pt"
    checkpoint = cli.weights / "vgg/checkpoint_max.pth"
    profile = checkpoint_settings(checkpoint)
    if (profile["checkpoint_sha256"] != manifest["models"]["vgg"]["checkpoint_sha256"]
            or protocol["checkpoint_sha256"] != profile["checkpoint_sha256"]
            or action_protocol["checkpoint_sha256"] != profile["checkpoint_sha256"]
            or action_protocol["base_selector_sha256"] != done["selector_sha256"]
            or done["selector_sha256"] != core.sha(baseline_path)
            or action_protocol["schedule"] != list(CAPS) or action_protocol["max_dt"] != MAX_DT
            or done["selected_epoch"] != 4 or action_done["selected_epoch"] != 2):
        raise ValueError("기존 epoch 4와 직접 이동 epoch 2의 출처 또는 이동 설정을 확인해 줘.")
    names = protocol["validation"]
    if (names != action_protocol["validation"] or len(names) != done["validation_n"]
            or len(set(names)) != len(names) or set(names) & set(protocol["train"])
            or not set(names).issubset(manifest["recordings"])):
        raise ValueError("기존 검증 구성을 확인해 줘.")
    raw = tonic.datasets.NCALTECH101(save_to=str(cli.data))
    classes = sorted(set(map(str, raw.targets)))
    if classes != manifest["classes"]:
        raise ValueError("N-Caltech101 클래스 매핑이 달라.")
    label_ids = {name: i for i, name in enumerate(classes)}
    path_index = {f"{label}/{Path(path).name}": index
                  for index, (label, path) in enumerate(zip(raw.targets, raw.data))}
    save_or_match(cli.output / "run.json", {
        "format": "ncaltech101-vgg-spike-headroom-validation-v1", "evaluator_sha256": core.sha(__file__),
        "checkpoint_sha256": profile["checkpoint_sha256"], "baseline_sha256": core.sha(baseline_path),
        "backup_sha256": core.sha(backup_path), "validation": names, "schedule": list(CAPS),
        "max_dt": MAX_DT, "beam_width": 2, "fields": ["tiny_selector", "direct_planheads", "spike_gradient"],
        "sizes": ["full", "half", "quarter"],
        "device": str(device), "torch_version": str(torch.__version__), "cudnn": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name() if device.type == "cuda" else None,
    })

    victim = meter = student = backup = None
    rows, traces = [], []
    for position, name in enumerate(names, start=1):
        events, label = raw[path_index[name]]
        frames = event_frames(events, *profile["shape"])
        digest = hashlib.sha256(frames.numpy().tobytes()).hexdigest()
        path = cli.output / f"sample{position:02d}.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved["recording"] != name or saved["input_sha256"] != digest:
                raise ValueError(f"저장된 검증 입력이 달라. {name}")
        else:
            if victim is None:
                victim = build_victim(str(checkpoint), len(classes), device, alpha=1.0)
                meter = WorkloadMeter(victim)
                student = core.load_student(baseline_path, device, protocol)
                backup = heads.load_actor(backup_path, device, action_protocol)
                if student.meta["epoch"] != 4 or torch.load(backup_path, map_location="cpu", weights_only=False)["epoch"] != 2:
                    raise ValueError("저장된 가중치의 epoch가 달라.")
            samples, steps = search(victim, meter, student, backup, frames.unsqueeze(0).to(device),
                                    label_ids[str(label)], position)
            saved = {"recording": name, "input_sha256": digest, "rows": samples, "steps": steps}
            core.atomic_json(path, saved)
            print(f"검증 {position}/{len(names)}장 저장 완료", flush=True)
        rows.extend(saved["rows"])
        traces.extend(saved["steps"])

    summary = []
    for variant in ("direct", "search", "search_keep"):
        group = [row for row in rows if row["variant"] == variant]
        for row in core.summarize(group, RHOS):
            by_rho = [sample for sample in group if sample["rho"] == row["rho"]]
            summary.append({"variant": variant, **row,
                            **{key: core.finite_mean(sample[key] for sample in by_rho)
                               for key in ("victim_backward", "victim_forwards_total", "selector_forwards")}})
    core.write_csv(cli.output / "samples.csv", rows)
    core.write_csv(cli.output / "steps.csv", traces)
    core.write_csv(cli.output / "summary.csv", summary)
    print("VGG-SNN 발화 개선 여지 탐색 완료", flush=True)


if __name__ == "__main__":
    main()
