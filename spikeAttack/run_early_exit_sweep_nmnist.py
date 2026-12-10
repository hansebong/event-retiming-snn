import argparse
import csv
import os

import torch
from torch.utils.data import DataLoader

import model_loader
from early_exit_evaluation import EarlyExitAccumulator, evaluate_virtual_early_exit
from nmnist_dataset import NMNISTDataset
from timestep_logit_tracker import TimestepLogitTracker


DEFAULT_THRESHOLDS = [0.70, 0.80, 0.85, 0.90, 0.95, 0.99]
DEFAULT_CONSECUTIVE_STEPS = [1, 3, 5]
CONFIDENCE_TIMESTEPS = [1, 5, 10, 20, 50, 100]


def _default_paths():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, "..", ".."))
    ckpt = os.path.normpath(
        os.path.join(
            root,
            "hybrid-snn-conversion_NEUROMORPHIC",
            "trained_models",
            "snn_neuromorphic",
            "snn_vgg5_nmnist_100.pth",
        )
    )
    data_root = os.path.normpath(os.path.join(root, "data", "N-MNIST"))
    return ckpt, data_root


def _parse_float_list(value, default):
    if value is None or not str(value).strip():
        return list(default)
    return [float(x.strip()) for x in str(value).split(",") if x.strip()]


def _parse_int_list(value, default):
    if value is None or not str(value).strip():
        return list(default)
    return [int(x.strip()) for x in str(value).split(",") if x.strip()]


def _format_float(value):
    return "{:.6f}".format(float(value))


def _print_table(title, rows, columns):
    print("==============================================================")
    print(title)
    print(" | ".join(columns))
    print("-" * 80)
    for row in rows:
        print(" | ".join(str(row.get(col, "")) for col in columns))


def _write_csv(path, rows, columns):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


class ConfidenceStatsAccumulator:
    def __init__(self, timesteps):
        self.timesteps = list(timesteps)
        self.confidences = {t: [] for t in self.timesteps}
        self.correct = {t: [] for t in self.timesteps}

    def update(self, cumulative_logits, labels):
        T = cumulative_logits.shape[0]
        labels = labels.to(cumulative_logits.device)
        probs = torch.softmax(cumulative_logits, dim=-1)
        confidence, prediction = probs.max(dim=-1)
        for t in self.timesteps:
            idx = min(max(int(t), 1), T) - 1
            self.confidences[t].append(confidence[idx].detach().cpu())
            self.correct[t].append((prediction[idx] == labels).float().detach().cpu())

    def rows(self):
        out = []
        for t in self.timesteps:
            conf = torch.cat(self.confidences[t]) if self.confidences[t] else torch.empty(0)
            correct = torch.cat(self.correct[t]) if self.correct[t] else torch.empty(0)
            if conf.numel() == 0:
                row = {
                    "timestep": t,
                    "mean_confidence": 0.0,
                    "median_confidence": 0.0,
                    "min_confidence": 0.0,
                    "max_confidence": 0.0,
                    "prediction_accuracy": 0.0,
                }
            else:
                row = {
                    "timestep": t,
                    "mean_confidence": float(conf.mean().item()),
                    "median_confidence": float(conf.median().item()),
                    "min_confidence": float(conf.min().item()),
                    "max_confidence": float(conf.max().item()),
                    "prediction_accuracy": float(correct.mean().item()),
                }
            out.append(row)
        return out


def main():
    default_ckpt, default_data_root = _default_paths()
    parser = argparse.ArgumentParser(description="Clean N-MNIST virtual early-exit threshold sweep")
    parser.add_argument("--ckpt", default=default_ckpt, type=str)
    parser.add_argument("--data_root", default=default_data_root, type=str)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--num_batches", default=0, type=int)
    parser.add_argument("--thresholds", default=",".join(str(x) for x in DEFAULT_THRESHOLDS), type=str)
    parser.add_argument(
        "--consecutive_steps",
        default=",".join(str(x) for x in DEFAULT_CONSECUTIVE_STEPS),
        type=str,
    )
    parser.add_argument("--min_timestep", default=1, type=int)
    parser.add_argument("--output_csv", default="early_exit_sweep_nmnist.csv", type=str)
    parser.add_argument("--confidence_csv", default="early_exit_confidence_nmnist.csv", type=str)
    args = parser.parse_args()

    thresholds = _parse_float_list(args.thresholds, DEFAULT_THRESHOLDS)
    consecutive_steps_list = _parse_int_list(args.consecutive_steps, DEFAULT_CONSECUTIVE_STEPS)

    dataset = NMNISTDataset(args.data_root, train=False, model_dataset="MNIST")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = model_loader.load(
        "snnbp",
        args.batch_size,
        args.ckpt,
        architecture="VGG5",
        dataset="NMNIST",
    )
    model.eval()
    device = next(model.parameters()).device

    accumulators = {}
    for threshold in thresholds:
        for consecutive_steps in consecutive_steps_list:
            key = (float(threshold), int(consecutive_steps))
            accumulators[key] = EarlyExitAccumulator(total_timesteps=getattr(model.module, "timesteps", 100))
    confidence_acc = ConfidenceStatsAccumulator(CONFIDENCE_TIMESTEPS)

    tracker = TimestepLogitTracker(model, detach=True)
    tracker.start()
    processed_batches = 0
    try:
        with torch.no_grad():
            for batch_id, (images, labels) in enumerate(loader):
                if args.num_batches > 0 and batch_id >= args.num_batches:
                    break
                images = images.to(device)
                labels = labels.to(device)

                tracker.clear()
                _ = model(images)
                cumulative_logits = tracker.get_cumulative_logits()

                confidence_acc.update(cumulative_logits, labels)
                for (threshold, consecutive_steps), acc in accumulators.items():
                    result = evaluate_virtual_early_exit(
                        cumulative_logits,
                        labels=labels,
                        threshold=threshold,
                        consecutive_steps=consecutive_steps,
                        min_timestep=args.min_timestep,
                    )
                    acc.update(result, labels)
                processed_batches += 1
                print("Processed batch {}".format(batch_id))
    finally:
        tracker.stop()

    sweep_rows = []
    for threshold in thresholds:
        for consecutive_steps in consecutive_steps_list:
            key = (float(threshold), int(consecutive_steps))
            summary = accumulators[key].summary()
            row = {
                "threshold": threshold,
                "consecutive_steps": consecutive_steps,
                "sample_count": summary.get("sample_count", 0),
                "final_accuracy": summary.get("final_accuracy", 0.0),
                "early_exit_accuracy": summary.get("early_exit_accuracy", 0.0),
                "accuracy_drop": summary.get("accuracy_drop", 0.0),
                "mean_exit_timestep": summary.get("mean_exit_timestep", 0.0),
                "median_exit_timestep": summary.get("median_exit_timestep", 0.0),
                "std_exit_timestep": summary.get("std_exit_timestep", 0.0),
                "min_exit_timestep": summary.get("min_exit_timestep", 0),
                "max_exit_timestep": summary.get("max_exit_timestep", 0),
                "never_exit_count": summary.get("never_exit_count", 0),
                "never_exit_ratio": summary.get("never_exit_ratio", 0.0),
                "saved_timestep_ratio": summary.get("saved_timestep_ratio", 0.0),
            }
            sweep_rows.append(row)

    confidence_rows = confidence_acc.rows()
    sweep_columns = [
        "threshold",
        "consecutive_steps",
        "sample_count",
        "final_accuracy",
        "early_exit_accuracy",
        "accuracy_drop",
        "mean_exit_timestep",
        "median_exit_timestep",
        "std_exit_timestep",
        "min_exit_timestep",
        "max_exit_timestep",
        "never_exit_count",
        "never_exit_ratio",
        "saved_timestep_ratio",
    ]
    confidence_columns = [
        "timestep",
        "mean_confidence",
        "median_confidence",
        "min_confidence",
        "max_confidence",
        "prediction_accuracy",
    ]

    printable_sweep = []
    for row in sweep_rows:
        printable = row.copy()
        for key in (
            "final_accuracy",
            "early_exit_accuracy",
            "accuracy_drop",
            "mean_exit_timestep",
            "median_exit_timestep",
            "std_exit_timestep",
            "never_exit_ratio",
            "saved_timestep_ratio",
        ):
            printable[key] = _format_float(printable[key])
        printable_sweep.append(printable)

    printable_conf = []
    for row in confidence_rows:
        printable = row.copy()
        for key in (
            "mean_confidence",
            "median_confidence",
            "min_confidence",
            "max_confidence",
            "prediction_accuracy",
        ):
            printable[key] = _format_float(printable[key])
        printable_conf.append(printable)

    _print_table("Virtual Early Exit Sweep", printable_sweep, sweep_columns)
    _print_table("Clean Confidence Statistics", printable_conf, confidence_columns)
    _write_csv(args.output_csv, sweep_rows, sweep_columns)
    _write_csv(args.confidence_csv, confidence_rows, confidence_columns)
    print("Processed batches: {}".format(processed_batches))
    print("Saved sweep CSV: {}".format(args.output_csv))
    print("Saved confidence CSV: {}".format(args.confidence_csv))


if __name__ == "__main__":
    main()
