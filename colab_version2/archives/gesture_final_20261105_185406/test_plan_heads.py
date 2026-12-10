"""Direct-decision head tests using logic fixtures, not experiment results."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import finetune_plan_heads as head
import run_capacity_dagger as capacity_driver
from selector import TinySelector, normalize_target
from test_aligned_dagger import fixture_victim, FixtureDataset
from victim import WorkloadMeter, extract_state


class PlanHeadTests(unittest.TestCase):
    def setup_models(self):
        victim = fixture_victim()
        meter = WorkloadMeter(victim)
        x = torch.ones(1, 4, 2, 4, 4)
        state = extract_state(victim, meter, x)
        base = TinySelector(state["glob"].shape[1] + 3, hidden=2,
                            n_deep=state["deep"].shape[1], wide_time=True).eval()
        return victim, meter, x, state, base

    def test_zero_head_preserves_scores_plans_and_attack(self):
        victim, meter, x, state, base = self.setup_models()
        actor = head.PlanHeads(base).eval()
        self.assertEqual(sum(p.numel() for p in actor.parameters()) - sum(p.numel() for p in base.parameters()), base.hidden + 1)
        a = argparse.Namespace(steps=2, max_dt=1, source_cap=0)
        k, context = head.core.schedule(x, .2, 0, 2)
        glob = head.core.conditioned_glob(state["glob"], context)
        destination, residual = actor(x, state["stem"], glob, state["deep"])
        expected = base(x, state["stem"], glob, state["deep"])
        self.assertTrue(torch.equal(destination, expected))
        self.assertTrue(torch.equal(residual, torch.zeros_like(residual)))
        cap = head.capacity.minimum_capacity_cap(x[0], k)
        reference = head.core.rt.plan_greedy(x[0], expected[0], k, cap, max_dt=1)
        actual = head.actor_plan(x[0], destination[0], residual[0], k, 1)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(reference, actual)))
        self.assertEqual(head.move_overlap(reference, actual, x[0]), 1.)
        with capacity_driver.capacity_planning():
            old_row = head.core.attack_sample(a, victim, meter, base, x, 0, 0, .2)
        new_row = head.attack(a, victim, meter, actor, x, 0, 0, .2)
        for key in ("spikes_adv", "synops_adv", "adv_ok", "rho_eff"):
            self.assertEqual(old_row[key], new_row[key])

    def test_decision_loss_is_finite_and_trains_both_fields(self):
        _, _, x, _, _ = self.setup_models()
        target = normalize_target(torch.randn_like(x), x)
        destination = torch.randn_like(x, requires_grad=True)
        residual = torch.zeros_like(x, requires_grad=True)
        loss, stats = head.decision_loss(destination, residual, target, x, torch.tensor([10]), 1, .1)
        self.assertTrue(bool(torch.isfinite(loss)))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(destination.grad).all()))
        self.assertTrue(bool(torch.isfinite(residual.grad).all()))
        self.assertGreater(float(residual.grad.abs().sum()), 0)
        self.assertGreaterEqual(stats["move_overlap"], 0)
        self.assertLessEqual(stats["move_overlap"], 1)

    def test_cached_fit_resume_and_evaluation_do_not_query_teacher(self):
        victim, meter, _, _, base = self.setup_models()
        dataset = FixtureDataset()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "victims" / "spiking_vggsnn" / "checkpoint_max.pth"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"fixture")
            a = argparse.Namespace(dataset="DVS128Gesture", T=4, seed=2026, rho_values=[.1, .2],
                                   steps=2, max_dt=1, source_cap=0, objective="synops", n_collect=2,
                                   n_dagger=1, n_val=1, epochs=1, val_every=1, batch_size=1,
                                   hidden=2, lr=.002, mse_weight=.1, device="cpu")
            protocol = head.core.protocol_for(a, checkpoint)
            protocol.update({"version": capacity_driver.VERSION, "planner_policy": "minimum_feasible_source_cap",
                             "planner_sha256": head.core.sha(head.capacity.__file__),
                             "driver_sha256": head.core.sha(capacity_driver.__file__)})
            parent_root, output_root = root / "parent", root / "heads"
            parent = parent_root / "vgg"
            (parent / "dagger").mkdir(parents=True)
            head.core.atomic_json(parent / "protocol.json", protocol)
            order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(a.seed)).tolist()
            ids, val = order[1:3], order[:1]
            head.core.atomic_json(parent / "split.json", {"dataset_length": len(dataset), "train_ids": ids,
                                                          "val_ids": val, "dagger_ids": ids[:1]})
            head.core.save_student(parent / "dagger" / "best.pt", base, protocol, 1, 1.)
            with capacity_driver.capacity_planning():
                head.core.collect(a, victim, meter, dataset, ids, parent / "oracle", protocol)
                head.core.collect(a, victim, meter, dataset, ids[:1], parent / "visited", protocol, base)
            immutable = [parent / "dagger" / "best.pt", *parent.glob("oracle/*.pt"), *parent.glob("visited/*.pt")]
            fingerprints = {p: head.core.sha(p) for p in immutable}
            argv = ["finetune_plan_heads.py", "--parent_root", str(parent_root), "--out_root", str(output_root),
                    "--checkpoint_root", str(root / "victims"), "--data_root", "fixture",
                    "--device", "cpu", "--epochs", "1", "--n_test", "2"]
            with patch.object(head.core, "check_common_args"), patch.object(head, "build_victim", return_value=victim), \
                    patch.object(head.core, "make_dataset", return_value=dataset), \
                    patch.object(head.core, "teacher_gradient", side_effect=AssertionError("teacher queries forbidden")):
                with patch("sys.argv", argv):
                    head.main()
                with patch("sys.argv", argv):
                    head.main()
                with patch("sys.argv", argv + ["--stage", "evaluate"]):
                    head.main()
            for path, fingerprint in fingerprints.items():
                self.assertEqual(head.core.sha(path), fingerprint)
            best = torch.load(output_root / "vgg" / "best.pt", weights_only=False)
            self.assertEqual(best["format"], head.VERSION)
            self.assertEqual(best["identity"]["teacher_queries"], 0)
            self.assertTrue((output_root / "vgg" / "test" / "summary.csv").exists())


if __name__ == "__main__":
    unittest.main()
