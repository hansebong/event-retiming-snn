from dataclasses import dataclass

import torch


@dataclass
class EarlyExitResult:
    exit_timesteps: torch.Tensor
    exit_predictions: torch.Tensor
    exit_confidences: torch.Tensor
    never_exit_mask: torch.Tensor
    final_predictions: torch.Tensor
    final_confidences: torch.Tensor
    confidence: torch.Tensor
    prediction: torch.Tensor


def _validate_inputs(cumulative_logits, threshold, consecutive_steps, min_timestep):
    if cumulative_logits.dim() != 3:
        raise ValueError(
            "cumulative_logits must have shape [T, B, C], got {}".format(
                tuple(cumulative_logits.shape)
            )
        )
    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError("threshold must be in [0, 1], got {}".format(threshold))
    if int(consecutive_steps) < 1:
        raise ValueError("consecutive_steps must be >= 1")
    if int(min_timestep) < 1:
        raise ValueError("min_timestep is 1-indexed and must be >= 1")


def evaluate_virtual_early_exit(
    cumulative_logits,
    labels=None,
    threshold=0.9,
    consecutive_steps=3,
    min_timestep=1,
):
    """
    Evaluate virtual early exit from already cumulative timestep logits.

    cumulative_logits: [T, B, C], where timestep dimension is already cumulative.
    Returned exit timesteps are 1-indexed for reporting.
    """
    _validate_inputs(cumulative_logits, threshold, consecutive_steps, min_timestep)
    T, B, _ = cumulative_logits.shape
    device = cumulative_logits.device
    consecutive_steps = int(consecutive_steps)
    min_timestep = int(min_timestep)

    probs = torch.softmax(cumulative_logits, dim=-1)
    confidence, prediction = probs.max(dim=-1)

    exit_timesteps = torch.full((B,), T, dtype=torch.long, device=device)
    exit_predictions = prediction[-1].clone()
    exit_confidences = confidence[-1].clone()
    never_exit_mask = torch.ones((B,), dtype=torch.bool, device=device)

    start_idx = max(0, min_timestep - 1)
    for t in range(start_idx, T):
        if t + 1 < consecutive_steps:
            continue
        win_start = t - consecutive_steps + 1
        if win_start < start_idx:
            continue

        pred_window = prediction[win_start : t + 1]
        conf_window = confidence[win_start : t + 1]
        stable_pred = (pred_window == pred_window[-1:].expand_as(pred_window)).all(dim=0)
        stable_conf = (conf_window >= float(threshold)).all(dim=0)
        candidates = never_exit_mask & stable_pred & stable_conf

        if candidates.any():
            exit_timesteps[candidates] = t + 1
            exit_predictions[candidates] = prediction[t, candidates]
            exit_confidences[candidates] = confidence[t, candidates]
            never_exit_mask[candidates] = False

    result = EarlyExitResult(
        exit_timesteps=exit_timesteps,
        exit_predictions=exit_predictions,
        exit_confidences=exit_confidences,
        never_exit_mask=never_exit_mask,
        final_predictions=prediction[-1].clone(),
        final_confidences=confidence[-1].clone(),
        confidence=confidence,
        prediction=prediction,
    )
    return result


def summarize_early_exit(result, labels=None, total_timesteps=None):
    exit_ts = result.exit_timesteps.float()
    T = int(total_timesteps) if total_timesteps is not None else int(result.confidence.shape[0])
    sample_count = int(exit_ts.numel())
    summary = {
        "sample_count": sample_count,
        "mean_exit_timestep": float(exit_ts.mean().item()) if sample_count else 0.0,
        "median_exit_timestep": float(exit_ts.median().item()) if sample_count else 0.0,
        "std_exit_timestep": float(exit_ts.std(unbiased=False).item()) if sample_count else 0.0,
        "min_exit_timestep": int(result.exit_timesteps.min().item()) if sample_count else 0,
        "max_exit_timestep": int(result.exit_timesteps.max().item()) if sample_count else 0,
        "never_exit_count": int(result.never_exit_mask.sum().item()),
        "never_exit_ratio": (
            float(result.never_exit_mask.float().mean().item()) if sample_count else 0.0
        ),
        "saved_timestep_ratio": (
            float((float(T) - exit_ts.mean()).item() / float(T)) if sample_count and T else 0.0
        ),
        "exit_histogram": exit_histogram(result.exit_timesteps, T),
    }
    if labels is not None:
        labels = labels.to(result.exit_predictions.device)
        final_acc = (result.final_predictions == labels).float().mean()
        early_acc = (result.exit_predictions == labels).float().mean()
        summary.update(
            {
                "final_accuracy": float(final_acc.item()),
                "early_exit_accuracy": float(early_acc.item()),
                "accuracy_drop": float((final_acc - early_acc).item()),
            }
        )
    return summary


def exit_histogram(exit_timesteps, total_timesteps):
    hist = torch.bincount(
        exit_timesteps.detach().cpu().long().clamp(min=1, max=int(total_timesteps)),
        minlength=int(total_timesteps) + 1,
    )
    return {t: int(hist[t].item()) for t in range(1, int(total_timesteps) + 1)}


class EarlyExitAccumulator:
    def __init__(self, total_timesteps=None):
        self.total_timesteps = total_timesteps
        self.reset()

    def reset(self):
        self.exit_timesteps = []
        self.exit_predictions = []
        self.exit_confidences = []
        self.never_exit_mask = []
        self.final_predictions = []
        self.final_confidences = []
        self.labels = []

    def update(self, result, labels=None):
        self.exit_timesteps.append(result.exit_timesteps.detach().cpu())
        self.exit_predictions.append(result.exit_predictions.detach().cpu())
        self.exit_confidences.append(result.exit_confidences.detach().cpu())
        self.never_exit_mask.append(result.never_exit_mask.detach().cpu())
        self.final_predictions.append(result.final_predictions.detach().cpu())
        self.final_confidences.append(result.final_confidences.detach().cpu())
        if labels is not None:
            self.labels.append(labels.detach().cpu())

    def summary(self):
        if not self.exit_timesteps:
            return {}
        result = EarlyExitResult(
            exit_timesteps=torch.cat(self.exit_timesteps),
            exit_predictions=torch.cat(self.exit_predictions),
            exit_confidences=torch.cat(self.exit_confidences),
            never_exit_mask=torch.cat(self.never_exit_mask),
            final_predictions=torch.cat(self.final_predictions),
            final_confidences=torch.cat(self.final_confidences),
            confidence=torch.empty(0),
            prediction=torch.empty(0, dtype=torch.long),
        )
        labels = torch.cat(self.labels) if self.labels else None
        total_timesteps = self.total_timesteps
        if total_timesteps is None:
            total_timesteps = int(result.exit_timesteps.max().item())
        return summarize_early_exit(result, labels=labels, total_timesteps=total_timesteps)
