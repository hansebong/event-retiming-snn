"""Capacity-aligned fit/warm-start/resume/evaluation on logic fixtures only."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import run_capacity_dagger as driver
import run_aligned_dagger as core
from selector import TinySelector
from test_aligned_dagger import fixture_victim, FixtureDataset
from victim import WorkloadMeter, extract_state


class CapacityDaggerTests(unittest.TestCase):
    def test_warm_fit_separate_protocol_resume_and_no_bptt_evaluation(self):
        victim = fixture_victim()
        dataset = FixtureDataset()
        meter = WorkloadMeter(victim)
        state = extract_state(victim, meter, dataset[0][0].unsqueeze(0))
        warm_model = TinySelector(state["glob"].shape[1] + 3, hidden=2,
                                  n_deep=state["deep"].shape[1], wide_time=True).eval()
        with tempfile.TemporaryDirectory() as tmp:
            root, warm, output = Path(tmp) / "victims", Path(tmp) / "warm", Path(tmp) / "capacity"
            checkpoint = root / "spiking_vggsnn" / "checkpoint_max.pth"
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"fixture")
            args = argparse.Namespace(dataset="DVS128Gesture", T=4, seed=2026, rho_values=[.1, .2],
                                      steps=2, max_dt=1, source_cap=0, objective="synops", n_collect=2,
                                      n_dagger=1, n_val=1, epochs=1, val_every=1, batch_size=1,
                                      hidden=2, lr=.002, mse_weight=.1)
            old_protocol = core.protocol_for(args, checkpoint)
            (warm / "vgg" / "dagger").mkdir(parents=True)
            old_path = warm / "vgg" / "dagger" / "best.pt"
            core.save_student(old_path, warm_model, old_protocol, 1, 1.)
            order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed)).tolist()
            core.atomic_json(warm / "vgg" / "split.json", {
                "dataset_length": len(dataset), "val_ids": order[:1], "train_ids": order[1:3], "dagger_ids": order[1:2]})
            old_hash = core.sha(old_path)
            argv = ["run_capacity_dagger.py", "--checkpoint_root", str(root), "--out_root", str(output),
                    "--warm_start_root", str(warm), "--models", "vgg", "--source_cap", "0",
                    "--device", "cpu", "--T", "4", "--steps", "2", "--max_dt", "1", "--rhos", "0.1,0.2",
                    "--n_collect", "2", "--n_dagger", "1", "--n_val", "1", "--n_test", "2",
                    "--epochs", "1", "--hidden", "2", "--val_every", "1"]
            with patch.object(core, "check_common_args"), patch.object(core, "build_victim", return_value=victim), \
                    patch.object(core, "make_dataset", return_value=dataset), \
                    patch.object(driver.capacity, "minimum_capacity_cap", wraps=driver.capacity.minimum_capacity_cap) as caps:
                with patch("sys.argv", argv):
                    driver.main()
                self.assertGreater(caps.call_count, 0)
                with patch.object(core, "teacher_gradient", side_effect=AssertionError("unexpected BPTT")):
                    with patch("sys.argv", argv):
                        driver.main()
                    with patch("sys.argv", argv + ["--stage", "evaluate"]):
                        driver.main()
            self.assertEqual(core.sha(old_path), old_hash)
            new_protocol = json.loads((output / "vgg" / "protocol.json").read_text())
            self.assertEqual(new_protocol["version"], driver.VERSION)
            self.assertEqual(new_protocol["planner_policy"], "minimum_feasible_source_cap")
            self.assertEqual(new_protocol["warm_start"]["sha256"], old_hash)
            self.assertNotEqual(new_protocol, old_protocol)
            best = torch.load(output / "vgg" / "dagger" / "best.pt", weights_only=False)
            self.assertEqual(best["protocol"], new_protocol)
            test_meta = json.loads((output / "vgg" / "test" / "run.json").read_text())
            self.assertEqual(test_meta["victim_backward"], 0)


if __name__ == "__main__":
    unittest.main()
