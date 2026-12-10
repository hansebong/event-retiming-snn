"""Continue N-MNIST using a frozen measured baseline, not exact reproduction.

Keep the original clean results (including reproduced=False) immutable. Audit a
fixed class-stratified subset under the same inference protocol, then copy the
unchanged baseline into a separate experiment. No tolerance is fitted to the
accuracy discrepancy; this policy explicitly does NOT certify the old protocol.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    print("[measured baseline] Loading audit/continuation libraries.", flush=True)

import run_nmnist_plan_heads as original
from data import per_class_indices

torch, core, heads = original.torch, original.core, original.heads
VERSION = "nmnist-frozen-measured-baseline-v1"


def configure_numeric():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def clean_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if not rows or any(row["idx"] != i for i, row in enumerate(rows)):
        raise ValueError("clean samples are not a complete ordered prefix")
    return rows


def baseline_inputs(args):
    wp, cp, hp, profiles, signature = original.prepare(args)
    source = Path(args.baseline_root)
    if source.resolve() == Path(args.out_root).resolve():
        raise ValueError("use a separate out_root; original results must remain unchanged")
    if original.read_json(source / "experiment.json") != signature:
        raise ValueError("current protocol differs from the saved clean run")
    entries = []
    for profile in profiles:
        folder = source / "clean" / profile["model"]
        result = original.read_json(folder / "result.json")
        rows = clean_rows(folder / "samples.csv")
        correct = sum(r["label"] == r["pred"] for r in rows)
        if (len(rows) != result["n"] or correct != result["correct"] or
                correct / len(rows) != result["measured_clean_accuracy"] or
                result["checkpoint_sha256"] != profile["checkpoint_sha256"] or
                result["T"] != profile["T"] or result["height"] != profile["height"] or result["width"] != profile["width"] or
                result["recorded_accuracy"] != profile["recorded_accuracy"]):
            raise ValueError("saved clean counts/identity are inconsistent: " + profile["model"])
        entries.append({"model": profile["model"], "result": result,
                        "result_sha256": core.sha(folder / "result.json"),
                        "samples_sha256": core.sha(folder / "samples.csv")})
    policy = {"format": VERSION, "continuation_sha256": core.sha(__file__),
              "original_runner_sha256": core.sha(original.__file__),
              "baseline_root": str(source.absolute()), "source_experiment_sha256": core.sha(source / "experiment.json"),
              "policy": "use measured clean baseline under this frozen inference protocol; old accuracy not exactly reproduced",
              "cause_of_discrepancy": "not established", "audit_per_class": args.audit_per_class,
              "audit_seed": cp["seed"], "baselines": entries,
              "runtime": {"cuda_version": str(torch.version.cuda), "cudnn_version": torch.backends.cudnn.version(),
                          "gpu_name": torch.cuda.get_device_name(args.device) if str(args.device).startswith("cuda") and torch.cuda.is_available() else "cpu",
                          "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                          "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                          "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}}
    return wp, cp, hp, profiles, signature, policy


@torch.no_grad()
def audit(args, prepared):
    wp, cp, hp, profiles, signature, policy = prepared
    out, source = Path(args.out_root), Path(args.baseline_root)
    marker = out / "baseline_adoption.json"
    if marker.exists():
        if original.read_json(marker)["policy"] != policy:
            raise ValueError("measured baseline adoption changed")
        print("[measured baseline] Audit already complete.", flush=True)
        return
    pending = out / "audit_pending.json"
    if out.exists() and any(out.iterdir()):
        if not pending.exists() or original.read_json(pending) != policy:
            raise ValueError("audit output belongs to a different adoption")
    out.mkdir(parents=True, exist_ok=True)
    core.atomic_json(pending, policy)
    audits = []
    for profile in profiles:
        model = profile["model"]
        a = original.config(args, cp, profile)
        dataset = core.make_dataset(a, train=False)
        rows = clean_rows(source / "clean" / model / "samples.csv")
        if len(dataset) != len(rows):
            raise ValueError("official test split length changed")
        if not hasattr(dataset, "labels"):
            raise ValueError("expected the fixed-label FrameCache dataset")
        ids = per_class_indices(dataset.labels, args.audit_per_class, cp["seed"])
        report = out / (model + "_audit.json")
        cached = original.read_json(report) if report.exists() else None
        if cached and (not cached["predictions_stable_and_match_saved"] or [r["idx"] for r in cached["details"]] != ids):
            raise ValueError("existing audit failed or its sample IDs changed")
        victim = None if cached else heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
        details = []
        for position, index in enumerate(ids, 1):
            x, label = dataset[index]
            if int(label) != rows[index]["label"] or (x.shape[0], *x.shape[-2:]) != (profile["T"], profile["height"], profile["width"]):
                raise ValueError("saved clean label/input shape changed")
            core.rt.check_retiming(x.unsqueeze(0), x.unsqueeze(0))
            digest = hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
            if cached:
                row = cached["details"][position - 1]
                if row["input_sha256"] != digest or row["saved_pred"] != rows[index]["pred"]:
                    raise ValueError("cached audit input changed")
                details.append(row)
                continue
            xv = x.unsqueeze(0).to(a.device).float()
            first, second = victim(xv), victim(xv)
            p1, p2 = int(first.argmax(1)[0]), int(second.argmax(1)[0])
            details.append({"idx": index, "label": int(label), "input_sha256": digest,
                            "saved_pred": rows[index]["pred"], "first_pred": p1, "repeat_pred": p2,
                            "max_abs_repeat_logit_delta": float((first - second).abs().max())})
            if not bool(torch.isfinite(first).all() & torch.isfinite(second).all()):
                raise ValueError("nonfinite inference during baseline audit")
            if position % 16 == 0 or position == len(ids):
                print(f"[measured baseline] {model}: {position}/{len(ids)} audited", flush=True)
        stable = all(row["first_pred"] == row["repeat_pred"] == row["saved_pred"] for row in details)
        entry = {"model": model, "n_audited": len(details), "predictions_stable_and_match_saved": stable, "details": details}
        audits.append(entry)
        core.atomic_json(out / (model + "_audit.json"), entry)
        original.check_victim(profile)
        if not stable:
            raise ValueError("baseline audit disagrees with saved/repeated predictions: " + model)
    # Copy, never rewrite the raw clean results or their reproduction status.
    for entry in policy["baselines"]:
        model = entry["model"]
        target = out / "clean" / model
        target.mkdir(parents=True, exist_ok=True)
        for name in ("result.json", "samples.csv"):
            temporary = target / (name + ".tmp")
            shutil.copy2(source / "clean" / model / name, temporary)
            temporary.replace(target / name)
    core.write_csv(out / "clean_summary.csv", [entry["result"] for entry in policy["baselines"]])
    extended = {**signature, "measured_baseline_continuation": policy}
    core.atomic_json(out / "experiment.json", extended)
    core.atomic_json(marker, {"policy": policy, "audit": audits,
                              "exact_reproduction_certified": False,
                              "audit_scope": "fixed stratified subset; not a second full clean evaluation or proof of the original preprocessing"})
    print("[measured baseline] Adopted the unchanged measured baseline: " + str(marker), flush=True)


def validate_adoption(args, policy):
    out = Path(args.out_root)
    adoption = original.read_json(out / "baseline_adoption.json")
    if adoption["policy"] != policy or any(not r["predictions_stable_and_match_saved"] for r in adoption["audit"]):
        raise ValueError("baseline adoption/audit differs")
    for entry in policy["baselines"]:
        folder = out / "clean" / entry["model"]
        if (core.sha(folder / "result.json") != entry["result_sha256"] or
                core.sha(folder / "samples.csv") != entry["samples_sha256"]):
            raise ValueError("adopted clean result changed")


def continue_stage(args, prepared):
    *_, policy = prepared
    validate_adoption(args, policy)
    original_prepare, original_protocol = original.prepare, core.protocol_for

    def prepare(a):
        wp, cp, hp, profiles, signature = original_prepare(a)
        return wp, cp, hp, profiles, {**signature, "measured_baseline_continuation": policy}

    def require_clean(a, profile):
        validate_adoption(args, policy)
        result = original.read_json(Path(a.out_root) / "clean" / profile["model"] / "result.json")
        if result["checkpoint_sha256"] != profile["checkpoint_sha256"]:
            raise ValueError("adopted baseline belongs to another victim")
        return result  # reproduced may remain False, intentionally and transparently.

    def protocol_for(a, checkpoint):
        p = original_protocol(a, checkpoint)
        p["measured_baseline_continuation"] = policy
        return p

    argv = []
    for key in ("checkpoint_root", "reference_capacity", "reference_heads", "out_root", "data_root",
                "models", "stage", "device", "clean_batch_size", "log_every"):
        argv.extend(("--" + key, str(getattr(args, key))))
    with patch.object(original, "prepare", prepare), patch.object(original, "require_clean", require_clean), \
            patch.object(core, "protocol_for", protocol_for):
        original.shared.invoke(original.main, argv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint_root", "reference_capacity", "reference_heads", "out_root", "baseline_root", "data_root"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--models", default="resnet,vgg,simple")
    parser.add_argument("--stage", choices=("audit", "probe", "fit", "evaluate"), default="audit")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--clean_batch_size", type=int, default=1)
    parser.add_argument("--log_every", type=int, default=128)
    parser.add_argument("--audit_per_class", type=int, default=8)
    args = parser.parse_args()
    args.model_names = args.models.split(",")
    if (len(set(args.model_names)) != len(args.model_names) or
            any(model not in original.FOLDERS for model in args.model_names) or
            min(args.clean_batch_size, args.log_every, args.audit_per_class) < 1):
        parser.error("invalid models, batch size or audit size")
    if args.clean_batch_size != 1:
        parser.error("this audit uses the saved batch-1 inference protocol")
    configure_numeric()
    prepared = baseline_inputs(args)
    if args.stage == "audit":
        audit(args, prepared)
    else:
        continue_stage(args, prepared)


if __name__ == "__main__":
    main()
