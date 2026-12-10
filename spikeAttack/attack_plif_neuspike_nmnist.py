"""
PLIF N-MNIST: SpikeMax vs NeuSpike FGSM/PGD smoke comparison (draft).

Keep this file with the rest of SpikeAttack:

  spikeattack/.../spikeAttack/spikeAttack/
    attack_plif_neuspike_nmnist.py
    neuspike_objective.py
    layerwise_spikeattack_analysis.py
    ...

plif-snn is only needed for models.py + checkpoint (via --plif_root / --ckpt).

Colab:

  %cd /content/drive/.../spikeAttack/spikeAttack

  !python attack_plif_neuspike_nmnist.py \
    --plif_root /content/drive/.../plif-snn \
    --ckpt /content/drive/.../plif-snn/log/.../check_point_max.pt \
    --data_dir /content/drive/.../N-MNIST \
    --objective neuspike \
    --event_preserve \
    --epsilon 0.062745 \
    --batches 2
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from neuspike_objective import (  # noqa: E402
    SpikeHookTracker,
    aggregate_neuspike_loss,
    event_density_per_timestep,
    find_spiking_modules,
    project_event_preserve,
    project_linf_box,
    project_support_only,
)

# Set in main() after plif-snn / spikingjelly import.
functional = None


def _resolve_plif_root(plif_root: str) -> str:
    if plif_root:
        root = os.path.abspath(plif_root)
    else:
        # local layout: spikeattack/plif-snn next to spikeAttack/
        root = os.path.abspath(os.path.join(_HERE, "..", "..", "plif-snn"))
    if not os.path.isdir(root):
        raise SystemExit(
            "plif-snn not found at {}. Pass --plif_root /path/to/plif-snn".format(root)
        )
    if not os.path.isfile(os.path.join(root, "models.py")):
        raise SystemExit("models.py missing under {}".format(root))
    return root


def _setup_plif_imports(plif_root: str):
    """Checkpoint unpickle needs `models` on sys.path; SpikingJelly provides neurons."""
    if plif_root not in sys.path:
        sys.path.insert(0, plif_root)
    try:
        from spikingjelly.clock_driven import functional  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "spikingjelly with clock_driven API required (e.g. 0.0.0.0.12). {}".format(e)
        )
    try:
        import models  # noqa: F401
    except ImportError as e:
        raise SystemExit(
            "Cannot import plif-snn models from {}. {}".format(plif_root, e)
        )
    from spikingjelly.clock_driven import functional as _functional

    return _functional


def parse_args():
    p = argparse.ArgumentParser(description="PLIF SpikeMax vs NeuSpike draft attack")
    p.add_argument(
        "--plif_root",
        default="",
        help="Path to plif-snn (contains models.py). Default: ../../plif-snn from this file.",
    )
    p.add_argument("--ckpt", required=True, help="PLIF check_point_max.pt path")
    p.add_argument("--data_dir", default="", help="SpikingJelly NMNIST root (frames)")
    p.add_argument("--objective", choices=["spike_max", "neuspike"], default="neuspike")
    p.add_argument(
        "--neuspike_mode",
        choices=["density_layer", "density_total", "layer_only"],
        default="density_layer",
    )
    p.add_argument("--attack", choices=["fgsm", "pgd"], default="fgsm")
    p.add_argument("--epsilon", type=float, default=8.0 / 255.0)
    p.add_argument("--alpha", type=float, default=2.0 / 255.0, help="PGD step size")
    p.add_argument("--steps", type=int, default=10, help="PGD steps")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--batches", type=int, default=1)
    p.add_argument("--event_preserve", action="store_true",
                   help="Deprecated alias for --perturb_mode event_preserve")
    p.add_argument(
        "--perturb_mode",
        choices=["free", "event_preserve", "support_only"],
        default="support_only",
        help="free: Linf only; event_preserve: never erase; "
             "support_only: only strengthen existing nonzero events (default).",
    )
    p.add_argument("--clip_min", type=float, default=0.0)
    p.add_argument(
        "--clip_max",
        default="data",
        help="Absolute upper clip. 'data' = max(1, batch max); 'none' = Linf only; "
             "or a float (e.g. 1.0). Default 'data' because SpikingJelly frames are often >1.",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def resolve_clip_max(clip_max_arg, x):
    if clip_max_arg is None or str(clip_max_arg).lower() == "none":
        return None
    if str(clip_max_arg).lower() == "data":
        return float(max(1.0, x.detach().max().item()))
    return float(clip_max_arg)


def resolve_perturb_mode(args):
    if args.event_preserve and args.perturb_mode == "support_only":
        # explicit legacy flag wins if user still passes --event_preserve
        return "event_preserve"
    if args.event_preserve:
        return "event_preserve"
    return args.perturb_mode


def apply_perturb_projection(x_adv, x0, mode, clip_min, clip_max):
    if mode == "event_preserve":
        return project_event_preserve(x_adv, x0, clip_min, clip_max)
    if mode == "support_only":
        return project_support_only(x_adv, x0, clip_min, clip_max)
    return x_adv



def load_plif_ckpt(path, device, plif_root):
    # Unpickle looks up `models`; keep plif-snn on path and cwd during load.
    prev = os.getcwd()
    os.chdir(plif_root)
    try:
        # PLIF checkpoints pickle the full NMNISTNet; PyTorch>=2.6 defaults
        # weights_only=True and rejects that unless explicitly disabled.
        try:
            ckpt = torch.load(path, map_location=device, weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location=device)
    finally:
        os.chdir(prev)
    if isinstance(ckpt, nn.Module):
        net = ckpt
    elif isinstance(ckpt, dict) and "net" in ckpt:
        net = ckpt["net"]
    else:
        raise ValueError("Unrecognized checkpoint format: {}".format(type(ckpt)))
    net.to(device)
    net.eval()
    return net


class _FrameNpzDataset(torch.utils.data.Dataset):
    """Load SpikingJelly-style frame .npz files without triggering download."""

    def __init__(self, root_split_dir):
        self.samples = []
        if not os.path.isdir(root_split_dir):
            raise FileNotFoundError(root_split_dir)
        for label_name in sorted(os.listdir(root_split_dir)):
            label_dir = os.path.join(root_split_dir, label_name)
            if not os.path.isdir(label_dir):
                continue
            try:
                label = int(label_name)
            except ValueError:
                continue
            for fn in os.listdir(label_dir):
                if fn.endswith(".npz"):
                    self.samples.append((os.path.join(label_dir, fn), label))
        if not self.samples:
            raise FileNotFoundError("no .npz frames under {}".format(root_split_dir))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        import numpy as np

        path, label = self.samples[idx]
        with np.load(path) as f:
            frames = f["frames"] if "frames" in f else f[list(f.keys())[0]]
        return torch.from_numpy(frames).float(), label


def _find_frame_split_dir(data_dir, T, split_by="number", train=False):
    split_name = "train" if train else "test"
    frame_dirname = "frames_number_{}_split_by_{}".format(T, split_by)
    search_roots = [data_dir, os.path.join(data_dir, "NMNIST"), os.path.join(data_dir, "N-MNIST")]
    candidates = []
    for root in search_roots:
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            continue
        candidates.append(os.path.join(root, frame_dirname, split_name))
        if os.path.basename(root).startswith("frames_number_"):
            candidates.append(os.path.join(root, split_name))
        for name in os.listdir(root):
            if name.startswith("frames_number_"):
                candidates.append(os.path.join(root, name, split_name))

    for cand in candidates:
        if not os.path.isdir(cand):
            continue
        try:
            for sub in os.listdir(cand):
                subdir = os.path.join(cand, sub)
                if not os.path.isdir(subdir):
                    continue
                files = os.listdir(subdir)
                if any(fn.endswith(".npz") for fn in files[:8]):
                    return cand
        except OSError:
            continue
    return None


def make_loader(data_dir, batch_size, T, split_by="number"):
    if not data_dir:
        raise ValueError("--data_dir is required for a real run")
    root = os.path.abspath(data_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError("--data_dir does not exist: {}".format(root))

    # Prefer already-integrated frames (avoids Train.zip download requirement).
    frame_dir = _find_frame_split_dir(root, T=T, split_by=split_by, train=False)
    if frame_dir is None:
        frame_dir = _find_frame_split_dir(root, T=T, split_by=split_by, train=True)
    if frame_dir is not None:
        print("Using existing frame folder:", frame_dir)
        ds = _FrameNpzDataset(frame_dir)
        print("NMNIST frames:", len(ds))
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    zip_train = os.path.join(root, "download", "Train.zip")
    raise FileNotFoundError(
        "No frames_number_{}_split_by_{}/[test|train] under {}, and missing {}. "
        "Point --data_dir to the SpikingJelly NMNIST root used for PLIF training "
        "(the folder that already contains frames_number_10_...), or put "
        "Train.zip/Test.zip under N-MNIST/download/.".format(
            T, split_by, root, zip_train
        )
    )


def _ensure_btnchw(x, T_model):
    """
    Accept [B,T,2,H,W] or [T,B,2,H,W]. Return [B,T,2,H,W].
    """
    if x.dim() != 5:
        raise ValueError("expected 5D neuromorphic tensor, got {}".format(tuple(x.shape)))
    # Heuristic: channel dim size 2
    if x.shape[2] == 2:
        return x
    if x.shape[3] == 2:
        # [B,T,H,2,W]? unlikely
        pass
    if x.shape[1] == 2 and x.shape[0] != T_model:
        # [T,B,2,H,W]
        return x.permute(1, 0, 2, 3, 4).contiguous()
    if x.shape[0] == 2:
        return x.permute(1, 0, 2, 3, 4).contiguous()
    return x


def forward_with_objective(net, x_btnchw, objective, neuspike_mode, tracker):
    """
    x: [B,T,2,H,W]. Returns logits [B,10], scalar objective to *maximize*.
    """
    functional.reset_net(net)
    tracker.start()
    try:
        logits = net(x_btnchw)
        if objective == "spike_max":
            score = tracker.total_spike_sum()
        else:
            alpha = event_density_per_timestep(x_btnchw.detach())
            score = aggregate_neuspike_loss(
                tracker.layer_timestep_spikes, alpha, mode=neuspike_mode
            )
    finally:
        tracker.stop()
    return logits, score


@torch.no_grad()
def eval_batch(net, x, y, tracker):
    functional.reset_net(net)
    tracker.start()
    try:
        logits = net(x)
        spikes = float(tracker.total_spike_sum().item())
    finally:
        tracker.stop()
    pred = logits.argmax(1)
    correct = int((pred == y).sum().item())
    return correct, spikes, int(y.numel())


def fgsm_step(net, x, objective, neuspike_mode, tracker, eps, perturb_mode, clip_min, clip_max):
    x0 = x.detach()
    x_adv = x0.clone().requires_grad_(True)
    _logits, score = forward_with_objective(net, x_adv, objective, neuspike_mode, tracker)
    score.backward()
    grad = x_adv.grad.detach()
    x_new = x0 + eps * grad.sign()
    x_new = project_linf_box(x_new, x0, eps, clip_min, clip_max)
    x_new = apply_perturb_projection(x_new, x0, perturb_mode, clip_min, clip_max)
    return x_new.detach(), float(score.detach().item())


def pgd_attack(net, x, objective, neuspike_mode, tracker, eps, alpha, steps, perturb_mode, clip_min, clip_max):
    x0 = x.detach()
    x_adv = x0.clone()
    last_score = 0.0
    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        _logits, score = forward_with_objective(net, x_adv, objective, neuspike_mode, tracker)
        last_score = float(score.detach().item())
        score.backward()
        grad = x_adv.grad.detach()
        x_adv = x_adv.detach() + alpha * grad.sign()
        x_adv = project_linf_box(x_adv, x0, eps, clip_min, clip_max)
        x_adv = apply_perturb_projection(x_adv, x0, perturb_mode, clip_min, clip_max)
    return x_adv.detach(), last_score


def main():
    global functional
    args = parse_args()
    plif_root = _resolve_plif_root(args.plif_root)
    functional = _setup_plif_imports(plif_root)
    print("plif_root:", plif_root)
    print("spikeAttack cwd target:", _HERE)

    device = torch.device(args.device)
    net = load_plif_ckpt(args.ckpt, device, plif_root)
    modules = find_spiking_modules(net)
    if not modules:
        raise RuntimeError("No PLIF/LIF modules found on net")
    print("spiking modules: {}".format([n for n, _ in modules]))
    perturb_mode = resolve_perturb_mode(args)
    print("perturb_mode:", perturb_mode)

    tracker_atk = SpikeHookTracker(modules, detach=False)
    tracker_eval = SpikeHookTracker(modules, detach=True)

    # Optional synthetic smoke if no data_dir: skip loader
    if not args.data_dir:
        print("No --data_dir: running synthetic [B,T,2,34,34] smoke only")
        T = getattr(net, "T", 10)
        x = (torch.rand(args.batch_size, T, 2, 34, 34, device=device) > 0.95).float()
        y = torch.randint(0, 10, (args.batch_size,), device=device)
        batches = [(x, y)]
    else:
        T = int(getattr(net, "T", 10))
        loader = make_loader(args.data_dir, args.batch_size, T=T)
        batches = []
        for i, batch in enumerate(loader):
            if i >= args.batches:
                break
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                x, y = batch[0], batch[1]
            else:
                raise ValueError("unexpected batch format")
            x = _ensure_btnchw(x.to(device).float(), getattr(net, "T", x.shape[1]))
            y = y.to(device)
            batches.append((x, y))

    tot_c = tot_a = 0
    sp_c = sp_a = 0.0
    n = 0
    for x, y in batches:
        clip_max = resolve_clip_max(args.clip_max, x)
        print(
            "input range: min={:.4f} max={:.4f} clip_max={}".format(
                float(x.min()), float(x.max()), clip_max
            )
        )
        clean_ok, clean_sp, bs = eval_batch(net, x, y, tracker_eval)
        with torch.enable_grad():
            _lc, clean_score = forward_with_objective(
                net, x.detach().requires_grad_(False), args.objective, args.neuspike_mode, tracker_eval
            )
        # tracker_eval uses detach=True; score may be detached ? fine for logging
        clean_score_v = float(clean_score.detach().item()) if torch.is_tensor(clean_score) else float(clean_score)

        if args.attack == "fgsm":
            x_adv, atk_score = fgsm_step(
                net, x, args.objective, args.neuspike_mode, tracker_atk,
                args.epsilon, perturb_mode, args.clip_min, clip_max,
            )
        else:
            x_adv, atk_score = pgd_attack(
                net, x, args.objective, args.neuspike_mode, tracker_atk,
                args.epsilon, args.alpha, args.steps, perturb_mode,
                args.clip_min, clip_max,
            )
        adv_ok, adv_sp, _ = eval_batch(net, x_adv, y, tracker_eval)
        _la, adv_obj = forward_with_objective(
            net, x_adv, args.objective, args.neuspike_mode, tracker_eval
        )
        adv_score_v = float(adv_obj.detach().item())
        del _lc, _la
        tot_c += clean_ok
        tot_a += adv_ok
        sp_c += clean_sp
        sp_a += adv_sp
        n += bs
        linf = float((x_adv - x).abs().max().item())
        input_delta = float((x_adv - x).sum().item())
        print(
            "batch: clean_acc={:.4f} adv_acc={:.4f} clean_spikes={:.1f} adv_spikes={:.1f} "
            "delta%={:.4f} Linf={:.6f} obj_clean={:.6f} obj_adv={:.6f} input_sum_delta={:.4f}".format(
                clean_ok / bs,
                adv_ok / bs,
                clean_sp,
                adv_sp,
                100.0 * (adv_sp - clean_sp) / max(clean_sp, 1e-8),
                linf,
                clean_score_v,
                adv_score_v,
                input_delta,
            )
        )

    if n == 0:
        raise SystemExit("no batches")
    print("--- summary ---")
    print("objective:{} attack:{} eps:{} perturb_mode:{} neuspike_mode:{}".format(
        args.objective, args.attack, args.epsilon, perturb_mode, args.neuspike_mode
    ))
    print("clean_acc: {}".format(tot_c / n))
    print("adv_acc: {}".format(tot_a / n))
    print("clean_spikes: {}".format(sp_c))
    print("adv_spikes: {}".format(sp_a))
    print("delta%: {}".format(100.0 * (sp_a - sp_c) / max(sp_c, 1e-8)))


if __name__ == "__main__":
    main()
