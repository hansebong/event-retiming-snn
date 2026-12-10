import argparse
import os

import torch
from torch.utils.data import DataLoader

import model_loader
from early_exit_evaluation import evaluate_virtual_early_exit, summarize_early_exit
from nmnist_dataset import NMNISTDataset
from timestep_logit_tracker import TimestepLogitTracker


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


def _verify_result(result, cumulative_logits, threshold=0.9, consecutive_steps=3):
    T = cumulative_logits.shape[0]
    idx = result.exit_timesteps.long() - 1
    gathered_predictions = result.prediction[idx, torch.arange(idx.numel(), device=idx.device)]
    exit_prediction_match = bool((gathered_predictions == result.exit_predictions).all().item())
    never_exit_t_is_T = bool(
        (result.exit_timesteps[result.never_exit_mask] == T).all().item()
        if result.never_exit_mask.any()
        else True
    )

    consecutive_ok = True
    for b in range(result.exit_timesteps.numel()):
        t = int(result.exit_timesteps[b].item()) - 1
        if result.never_exit_mask[b]:
            continue
        win_start = t - int(consecutive_steps) + 1
        if win_start < 0:
            consecutive_ok = False
            break
        pred_window = result.prediction[win_start : t + 1, b]
        conf_window = result.confidence[win_start : t + 1, b]
        if not bool((pred_window == pred_window[-1]).all().item()):
            consecutive_ok = False
            break
        if not bool((conf_window >= float(threshold)).all().item()):
            consecutive_ok = False
            break

    return {
        "exit_timesteps_in_range": bool(
            ((result.exit_timesteps >= 1) & (result.exit_timesteps <= T)).all().item()
        ),
        "exit_prediction_match": exit_prediction_match,
        "never_exit_t_is_T": never_exit_t_is_T,
        "consecutive_condition_ok": consecutive_ok,
    }


def main():
    default_ckpt, default_data_root = _default_paths()
    parser = argparse.ArgumentParser(description="Standalone N-MNIST VGG5 virtual early-exit check")
    parser.add_argument("--ckpt", default=default_ckpt, type=str)
    parser.add_argument("--data_root", default=default_data_root, type=str)
    parser.add_argument("--batch_size", default=2, type=int)
    parser.add_argument("--threshold", default=0.9, type=float)
    parser.add_argument("--consecutive_steps", default=3, type=int)
    parser.add_argument("--min_timestep", default=1, type=int)
    args = parser.parse_args()

    dataset = NMNISTDataset(args.data_root, train=False, model_dataset="MNIST")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=True)
    images, labels = next(iter(loader))

    model = model_loader.load(
        "snnbp",
        args.batch_size,
        args.ckpt,
        architecture="VGG5",
        dataset="NMNIST",
    )
    model.eval()
    device = next(model.parameters()).device
    images = images.to(device)
    labels = labels.to(device)

    tracker = TimestepLogitTracker(model, detach=True)
    with torch.no_grad():
        tracker.clear()
        tracker.start()
        final_output = model(images)
        per_timestep_logits = tracker.get_per_timestep_logits()
        cumulative_logits = tracker.get_cumulative_logits()
        tracker.stop()

    result = evaluate_virtual_early_exit(
        cumulative_logits,
        labels=labels,
        threshold=args.threshold,
        consecutive_steps=args.consecutive_steps,
        min_timestep=args.min_timestep,
    )
    summary = summarize_early_exit(result, labels=labels, total_timesteps=cumulative_logits.shape[0])
    verification = _verify_result(
        result,
        cumulative_logits,
        threshold=args.threshold,
        consecutive_steps=args.consecutive_steps,
    )

    print("cumulative_logits_shape", tuple(cumulative_logits.shape))
    print("confidence_shape", tuple(result.confidence.shape))
    print("prediction_shape", tuple(result.prediction.shape))
    print("exit_timesteps", result.exit_timesteps.detach().cpu().tolist())
    print("exit_predictions", result.exit_predictions.detach().cpu().tolist())
    print("exit_confidences", [float(x) for x in result.exit_confidences.detach().cpu().tolist()])
    print("never_exit_mask", result.never_exit_mask.detach().cpu().tolist())
    print("final_predictions", result.final_predictions.detach().cpu().tolist())
    print("final_accuracy", summary.get("final_accuracy"))
    print("early_exit_accuracy", summary.get("early_exit_accuracy"))
    print("mean_exit_timestep", summary.get("mean_exit_timestep"))
    print("saved_timestep_ratio", summary.get("saved_timestep_ratio"))
    print("exit_histogram", summary.get("exit_histogram"))
    print("exit_timesteps_in_range", verification["exit_timesteps_in_range"])
    print("has_nan", bool(torch.isnan(cumulative_logits).any().item()))
    print("has_inf", bool(torch.isinf(cumulative_logits).any().item()))
    print("exit_prediction_match", verification["exit_prediction_match"])
    print("never_exit_t_is_T", verification["never_exit_t_is_T"])
    print("consecutive_condition_ok", verification["consecutive_condition_ok"])


if __name__ == "__main__":
    main()
