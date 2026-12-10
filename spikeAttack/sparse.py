"""
Sparse Gradient-Based Attack for SpikeAttack.

Uses the same SpikeAttack objectives as FGSM/PGD via inp_grad_calc.
Perturbation generation follows a DVS-Attacks-inspired pattern:
  x_adv = clip(x_clean + sparse_masked_delta)
with iterative gradient ascent on the SpikeAttack objective, plus an
explicit L0 / top-k sparsity constraint on modified input elements.

Does not import or use DVS-Attacks misclassification losses.
"""

from __future__ import annotations

import math

import torch

from utils import normalization_function
from input_gradient_calculation import inp_grad_calc


class SparseGradientAttack:
    """
    Sparse iterative attack compatible with FastGradientSign / PGD generate().

    Parameters
    ----------
    num_iter : int
        Optimization steps (like PGD steps).
    epsilon : float
        L_inf budget on [0,1]-scaled images.
    eps_iter : float
        Per-step step size.
    sparsity_ratio : float or None
        Fraction of elements per sample that may be nonzero in delta.
        Ignored if top_k is set.
    top_k : int or None
        Absolute number of editable elements per sample.
    """

    def __init__(
        self,
        num_iter,
        epsilon,
        eps_iter,
        clip_min,
        clip_max,
        targeted,
        sparsity_ratio=0.01,
        top_k=None,
        objective="spike_max",
        spike_form="eq7",
        cost_lambda=1.0,
        cost_type="dense",
        seed=0,
        tw_gamma=1.0,
    ):
        self.num_iter = int(num_iter)
        self.epsilon = float(epsilon)
        self.eps_iter = float(eps_iter)
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.targeted = targeted
        self.sparsity_ratio = None if sparsity_ratio is None else float(sparsity_ratio)
        self.top_k = None if top_k is None else int(top_k)
        self.objective = objective
        self.spike_form = spike_form
        self.cost_lambda = cost_lambda
        self.cost_type = cost_type
        self.seed = seed
        self.tw_gamma = tw_gamma
        self.last_stats = {}

    def _resolve_k(self, numel_per_sample):
        if self.top_k is not None and self.top_k > 0:
            return max(1, min(int(self.top_k), numel_per_sample))
        ratio = 0.01 if self.sparsity_ratio is None else self.sparsity_ratio
        ratio = max(0.0, min(1.0, float(ratio)))
        k = int(math.ceil(ratio * numel_per_sample))
        return max(1, min(k, numel_per_sample))

    @staticmethod
    def _topk_mask_from_scores(scores_flat, k):
        """
        scores_flat: [B, N]
        returns boolean mask [B, N] with exactly k True entries per row
        (or all if k >= N).
        """
        bsz, n = scores_flat.shape
        if k >= n:
            return torch.ones_like(scores_flat, dtype=torch.bool)
        # topk on magnitude
        _, idx = torch.topk(scores_flat, k=k, dim=1, largest=True, sorted=False)
        mask = torch.zeros_like(scores_flat, dtype=torch.bool)
        mask.scatter_(1, idx, True)
        return mask

    def generate(self, x, labels, model, loss_func, mean, std):
        """
        Returns adversarial images in [clip_min, clip_max].

        Optimization (per batch):
          1) compute SpikeAttack input gradient via inp_grad_calc
          2) select top-k coordinates by |grad|
          3) ascend only on those coordinates (signed step)
          4) project to L_inf ball and box constraints
          5) hard-project delta onto top-k by |delta| for final sparsity
        """
        x_orig = x.detach().clone()
        torch.manual_seed(self.seed)

        bsz = x_orig.size(0)
        shape = x_orig.shape
        n = int(x_orig[0].numel())
        k = self._resolve_k(n)

        delta = torch.zeros_like(x_orig)

        for _ in range(self.num_iter):
            x_cur = torch.clamp(x_orig + delta, self.clip_min, self.clip_max)
            x_norm = normalization_function(x_cur, mean, std)
            inp_grad = inp_grad_calc(
                x_norm,
                labels,
                model,
                loss_func,
                self.objective,
                self.spike_form,
                self.cost_lambda,
                self.cost_type,
                self.tw_gamma,
            )
            if self.targeted == "True":
                inp_grad = -1 * inp_grad

            grad_flat = inp_grad.detach().reshape(bsz, -1).abs()
            step_mask = self._topk_mask_from_scores(grad_flat, k).reshape(shape).float()

            # Ascend SpikeAttack objective on sparse support (same sign step as FGSM/PGD).
            delta = delta + self.eps_iter * torch.sign(inp_grad) * step_mask
            delta = torch.clamp(delta, min=-self.epsilon, max=self.epsilon)

            # Keep at most k nonzero entries per sample (L0-style projection).
            delta_flat = delta.reshape(bsz, -1)
            keep = self._topk_mask_from_scores(delta_flat.abs(), k)
            delta = (delta_flat * keep.float()).reshape(shape)

            x_adv = torch.clamp(x_orig + delta, self.clip_min, self.clip_max)
            delta = x_adv - x_orig

        x_adv = torch.clamp(x_orig + delta, self.clip_min, self.clip_max)
        modified = (x_adv - x_orig).abs() > 1e-8
        modified_count = int(modified.reshape(bsz, -1).sum(dim=1).float().mean().item())
        total_elems = n
        self.last_stats = {
            "modified_elements_mean": modified_count,
            "elements_per_sample": total_elems,
            "perturbation_ratio_pct": 100.0 * float(modified_count) / float(max(total_elems, 1)),
            "top_k": k,
            "sparsity_ratio": float(k) / float(max(total_elems, 1)),
        }
        return x_adv
