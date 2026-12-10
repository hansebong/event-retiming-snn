"""
Collect oracle Adaptive dest labels + state features for the tiny selector.

Uses Gesture/CIFAR train split by default (do not collect on the test set
you will attack).

  python collect_oracle_dest.py \\
    --dataset DVS128Gesture --number_layer 5 \\
    --plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT \\
    --eval_split train --smoke \\
    --out_dir oracle_dest_gesture_train_smoke
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from dest_selector import extract_selector_features, oracle_dest_from_grad  # noqa: E402
from neuspike_objective import SpikeHookTracker, find_spiking_modules  # noqa: E402
import attack_plif_temporal_sparse_cifar10dvs as attack  # noqa: E402
from attack_plif_temporal_sparse_cifar10dvs import (  # noqa: E402
    _count_npz_under,
    _ensure_btnchw,
    _find_cifar10dvs_frames_dir,
    _resolve_cifar10dvs_dir,
    _resolve_dvs128gesture_dir,
    _resolve_plif_root,
    _setup_plif_imports,
    forward_attack_objective,
    load_plif_ckpt,
    make_dataset_loader,
)


def parse_args():
    p = argparse.ArgumentParser(description="Collect oracle dest labels for tiny selector")
    p.add_argument("--plif_root", required=True)
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", choices=["CIFAR10DVS", "DVS128Gesture"], default="DVS128Gesture")
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--number_layer", type=int, default=5)
    p.add_argument("--init_tau", type=float, default=2.0)
    p.add_argument("--split_by", default="number")
    p.add_argument("--normalization", default="None")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_batches", type=int, default=5)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--n100", action="store_true")
    p.add_argument("--balanced_per_class", type=int, default=0)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--eval_split", choices=["train", "test"], default="train")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_dir", default="oracle_dest_train")
    p.add_argument(
        "--allow_mismatch_frames",
        action="store_true",
        help="Allow modern SJ Gesture frames (wrong ckpt mapping). Debug only.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    if args.smoke:
        args.num_batches = 5
    if args.n100:
        args.num_batches = 25

    plif_root = _resolve_plif_root(args.plif_root)
    functional = _setup_plif_imports(plif_root)
    # forward_attack_objective reads the attack module global, not this local.
    attack.functional = functional
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    if args.dataset == "DVS128Gesture" and not args.allow_mismatch_frames:
        gdir = _resolve_dvs128gesture_dir(args.data_root)
        split = "train" if args.eval_split == "train" else "test"
        plif_frames = os.path.join(
            gdir, "frames_plif_oldsplit_swapp_{}".format(args.T), split
        )
        n_plif = _count_npz_under(plif_frames)
        if n_plif <= 0:
            raise SystemExit(
                "PLIF-matched Gesture {} frames missing:\n  {}\n"
                "Modern SJ frames will produce wrong oracle dest "
                "(same issue as the old 20-50% clean acc).\n"
                "Build train frames (needs extracted aedat + trials_to_train.txt):\n"
                "  python validate_gesture_frame_sources.py "
                "--plif_root $PLIF_ROOT --data_root $DATA_ROOT --checkpoint $CKPT "
                "--write_splits train --skip_eval --skip_existing_write\n"
                "Pipeline smoke only: --eval_split test"
                .format(split, plif_frames)
            )

    if args.dataset == "CIFAR10DVS" and not args.allow_mismatch_frames:
        cdir = _resolve_cifar10dvs_dir(args.data_root)
        try:
            _frames_dir, frames_tag = _find_cifar10dvs_frames_dir(
                cdir, int(args.T), args.split_by, args.normalization
            )
        except FileNotFoundError as e:
            raise SystemExit(str(e))
        if frames_tag != "plif_legacy":
            raise SystemExit(
                "CIFAR PLIF legacy frames missing (got {}). "
                "Modern SJ frames will not match clean_PLIF_CIFAR10DVS.pth.".format(
                    frames_tag
                )
            )

    net, _meta = load_plif_ckpt(
        args.checkpoint,
        device,
        plif_root,
        T=int(args.T),
        channels=int(args.channels),
        number_layer=int(args.number_layer),
        init_tau=float(args.init_tau),
        dataset=args.dataset,
    )
    net.eval()
    T = int(getattr(net, "T", args.T))
    modules = find_spiking_modules(net)
    tracker = SpikeHookTracker(modules, detach=False)

    loader = make_dataset_loader(
        args.dataset,
        args.data_root,
        args.batch_size,
        T=T,
        split_by=args.split_by,
        normalization=args.normalization,
        train=(args.eval_split == "train"),
        balanced_per_class=int(args.balanced_per_class),
        balanced_seed=int(args.seed),
    )

    n_saved = 0
    n_loc = 0
    print(
        "collect oracle dest: split={} batches={} -> {}".format(
            args.eval_split, args.num_batches, args.out_dir
        ),
        flush=True,
    )
    for bi, batch in enumerate(loader):
        if bi >= int(args.num_batches):
            break
        x, y = batch[0], batch[1]
        x = _ensure_btnchw(x.to(device).float(), T)
        y = y.to(device)

        with torch.no_grad():
            feat = extract_selector_features(net, x, functional)

        x_var = x.detach().requires_grad_(True)
        _logits, score, _per = forward_attack_objective(
            net, x_var, tracker, objective="spike_max"
        )
        grad = torch.autograd.grad(score, x_var, retain_graph=False, create_graph=False)[0]
        if grad is None or float(grad.abs().max().item()) <= 1e-12:
            print("batch{} skip: weak oracle grad".format(bi), flush=True)
            continue
        dest, mask, dest_score = oracle_dest_from_grad(x.detach(), grad.detach())
        n_ok = int(mask.sum().item())
        n_loc += n_ok
        out_path = os.path.join(args.out_dir, "batch{:04d}.pt".format(bi))
        torch.save(
            {
                "feat": feat.detach().cpu().half(),
                "dest": dest.detach().cpu().short(),
                "dest_score": dest_score.detach().cpu().half(),
                "mask": mask.detach().cpu(),
                "y": y.detach().cpu(),
            },
            out_path,
        )
        n_saved += int(x.shape[0])
        print(
            "batch{} n={} labeled_loc={} dest_mode_t={}".format(
                bi,
                int(x.shape[0]),
                n_ok,
                int(torch.bincount(dest[mask].reshape(-1).cpu()).argmax().item())
                if n_ok
                else -1,
            ),
            flush=True,
        )

    meta_path = os.path.join(args.out_dir, "meta.pt")
    torch.save(
        {
            "dataset": args.dataset,
            "eval_split": args.eval_split,
            "T": T,
            "n_samples": n_saved,
            "n_labeled_loc": n_loc,
        },
        meta_path,
    )
    print("saved {} samples, {} labeled locations -> {}".format(n_saved, n_loc, args.out_dir))


if __name__ == "__main__":
    main()
