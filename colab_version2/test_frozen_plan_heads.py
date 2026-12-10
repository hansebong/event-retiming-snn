"""Evaluation/resume/cost integrity fixtures; no experimental measurements."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import eval_frozen_plan_heads as run
from selector import TinySelector
from test_aligned_dagger import FixtureDataset, fixture_victim
from victim import WorkloadMeter, extract_state


class FrozenTests(unittest.TestCase):
    def setup_files(self, root):
        core = run.core
        victim = fixture_victim()
        state = extract_state(victim, WorkloadMeter(victim), FixtureDataset()[0][0].unsqueeze(0))
        for model, epoch in (("vgg", 4), ("simple", 2)):
            checkpoint = root / "victims" / core.MODEL_DIRS[model] / "checkpoint_max.pth"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"fixture " + model.encode())
            config = argparse.Namespace(dataset="DVS128Gesture", T=4, seed=2026, rho_values=[.1, .2, .3],
                                        steps=4, max_dt=1, source_cap=0, objective="synops", n_collect=2,
                                        n_dagger=1, n_val=1, epochs=1, val_every=1, batch_size=1,
                                        hidden=2, lr=.002, mse_weight=.1)
            protocol = core.protocol_for(config, checkpoint)
            protocol.update(planner_policy="minimum_feasible_source_cap",
                            planner_sha256=core.sha(run.heads.capacity.__file__))
            parent = root / "capacity" / model
            (parent / "dagger").mkdir(parents=True)
            core.atomic_json(parent / "protocol.json", protocol)
            core.atomic_json(parent / "split.json", {"train_ids": [1, 2], "val_ids": [0]})
            base = TinySelector(state["glob"].shape[1] + 3, hidden=2,
                                n_deep=state["deep"].shape[1], wide_time=True).eval()
            core.save_student(parent / "dagger" / "best.pt", base, protocol, 1, 1.)
            identity = {"format": run.heads.VERSION, "input_protocol": protocol,
                        "parent_sha256": core.sha(parent / "dagger" / "best.pt"),
                        "split_sha256": core.sha(parent / "split.json"),
                        "source_sha256": core.sha(run.heads.__file__),
                        "epochs": 5, "lr": .0005, "mse_weight": .1, "teacher_queries": 0}
            folder = root / "heads" / model
            folder.mkdir(parents=True)
            core.atomic_json(folder / "identity.json", identity)
            run.heads.save_actor(folder / "best.pt", run.heads.PlanHeads(base), identity, epoch, 1.)
        return ["eval_frozen_plan_heads.py", "--parent_root", str(root / "capacity"),
                "--heads_root", str(root / "heads"), "--checkpoint_root", str(root / "victims"),
                "--out_root", str(root / "test"), "--data_root", "fixture", "--device", "cpu",
                "--n_test", "6", "--log_every", "2"]

    def test_partial_resume_no_teacher_full_split_and_immutable_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self.setup_files(root)
            files = [*root.glob("heads/*/best.pt"), *root.glob("capacity/*/dagger/best.pt")]
            hashes = {p: run.core.sha(p) for p in files}
            attack = run.heads.attack
            calls = 0

            def interrupted(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 28:
                    raise RuntimeError("simulated interruption")
                return attack(*args, **kwargs)

            dataset_requests = []

            def dataset(_args, train):
                dataset_requests.append(train)
                self.assertFalse(train)
                return FixtureDataset()

            with patch.object(run.core, "check_common_args"), \
                    patch.object(run.heads, "build_victim", side_effect=lambda *a, **kw: fixture_victim()), \
                    patch.object(run.core, "make_dataset", side_effect=dataset), \
                    patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no teacher")), \
                    patch("torch.autograd.grad", side_effect=AssertionError("no victim backward")):
                with patch("sys.argv", argv), patch.object(run.heads, "attack", side_effect=interrupted):
                    with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                        run.main()
                path = root / "test" / "simple" / "samples.csv"
                rows, start = run.load_prefix(path, [.1, .2, .3], 4, 6)
                self.assertEqual(start, 2)
                with patch("sys.argv", argv), patch.object(run.heads, "attack", wraps=attack) as observed:
                    run.main()
                    self.assertEqual(observed.call_count, 12)
                with patch("sys.argv", argv), \
                        patch.object(run.heads, "attack", side_effect=AssertionError("already complete")), \
                        patch.object(run.core, "make_dataset", side_effect=AssertionError("already complete")):
                    run.main()
            self.assertEqual(dataset_requests, [False, False, False])
            for path, digest in hashes.items():
                self.assertEqual(run.core.sha(path), digest)
            self.assertTrue((root / "test" / "done.json").exists())
            for model in ("vgg", "simple"):
                rows, start = run.load_prefix(root / "test" / model / "samples.csv", [.1, .2, .3], 4, 6)
                self.assertEqual(start, 6)
                self.assertTrue(all(r["victim_backward"] == 0 and r["selector_forwards"] == 4 for r in rows))
            # Same epoch with changed bytes must still fail before inference.
            path = root / "heads" / "vgg" / "best.pt"
            path.write_bytes(path.read_bytes() + b"tampered")
            with patch("sys.argv", argv), patch.object(run.heads, "attack", side_effect=AssertionError("no inference")):
                with self.assertRaisesRegex(ValueError, "frozen inputs/settings changed"):
                    run.main()

    def test_corrupt_partial_rows_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            run.core.write_csv(path, [{"idx": 0, "rho": .1, "victim_backward": 0, "selector_forwards": 4}])
            with self.assertRaisesRegex(ValueError, "complete image prefix"):
                run.load_prefix(path, [.1, .2, .3], 4, 6)


if __name__ == "__main__":
    unittest.main()
