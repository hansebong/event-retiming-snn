"""Frozen-selector planner checks with deterministic logic fixtures only."""

import argparse
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import eval_capacity_selector as check
from selector import TinySelector
from test_aligned_dagger import fixture_victim, FixtureDataset
from victim import WorkloadMeter, extract_state


class CapacitySelectorTests(unittest.TestCase):
    def test_validation_and_frozen_test_cli_without_bptt(self):
        victim = fixture_victim()
        meter = WorkloadMeter(victim)
        dataset = FixtureDataset()
        state = extract_state(victim, meter, dataset[0][0].unsqueeze(0))
        student = TinySelector(state["glob"].shape[1] + 3, hidden=2,
                               n_deep=state["deep"].shape[1], wide_time=True).eval()
        with tempfile.TemporaryDirectory() as tmp:
            root, checkpoints = Path(tmp) / "outputs", Path(tmp) / "checkpoints"
            teacher_dir = root / "capacity_cap_v1"
            teacher_dir.mkdir(parents=True)
            teacher_meta = {"models": {}, "source_sha256": check.core.sha(check.capacity.__file__)}
            teacher_rows = []
            for name, folder in check.core.MODEL_DIRS.items():
                checkpoint = checkpoints / folder / "checkpoint_max.pth"
                checkpoint.parent.mkdir(parents=True)
                checkpoint.write_bytes(name.encode())
                args = argparse.Namespace(dataset="DVS128Gesture", T=4, seed=2026, rho_values=[.1, .2],
                                          steps=2, max_dt=1, source_cap=0, objective="synops", n_collect=2,
                                          n_dagger=1, n_val=1, epochs=1, val_every=1, batch_size=1,
                                          hidden=2, lr=.002, mse_weight=.1)
                protocol = check.core.protocol_for(args, checkpoint)
                directory = root / name
                (directory / "dagger").mkdir(parents=True)
                check.core.atomic_json(directory / "protocol.json", protocol)
                check.core.atomic_json(directory / "split.json", {
                    "dataset_length": len(dataset), "val_ids": [1], "train_ids": [0, 2], "dagger_ids": [0]})
                check.core.save_student(directory / "dagger" / "best.pt", student, protocol, 1, 1.)
                teacher_meta["models"][name] = {"original_protocol": protocol, "val_ids": [1]}
                x, label = dataset[1]
                for rho in args.rho_values:
                    _, row, _ = check.capacity.trajectory(
                        args, victim, meter, x.unsqueeze(0), 1, label, rho, "capacity")
                    teacher_rows.append({"model": name, "policy": "capacity", **row})
            check.core.atomic_json(teacher_dir / "run.json", teacher_meta)
            check.core.write_csv(teacher_dir / "samples.csv", teacher_rows)
            command = ["eval_capacity_selector.py", "--out_root", str(root),
                       "--checkpoint_root", str(checkpoints), "--data_root", "fixture", "--device", "cpu"]
            with patch.object(check.core, "check_common_args"), \
                    patch.object(check, "build_victim", return_value=victim), \
                    patch.object(check.core, "make_dataset", return_value=dataset), \
                    patch.object(check.core, "teacher_gradient", side_effect=AssertionError("BPTT forbidden")):
                with patch("sys.argv", command):
                    check.main()
                with patch("sys.argv", command + ["--split", "test", "--policies", "capacity", "--n_test", "2"]):
                    check.main()
            for split in ("val", "test"):
                output = root / ("capacity_selector_" + split + "_v1")
                meta = json.loads((output / "run.json").read_text())
                self.assertEqual(meta["victim_backward"], 0)
                self.assertFalse(meta["parameter_training"])
                self.assertTrue((output / "summary.csv").exists())

    def test_original_matches_old_execution_and_capacity_has_no_teacher_calls(self):
        victim = fixture_victim()
        meter = WorkloadMeter(victim)
        x = torch.zeros(1, 4, 2, 4, 4)
        x[:, 0] = 8
        state = extract_state(victim, meter, x)
        student = TinySelector(state["glob"].shape[1] + 3, hidden=2,
                               n_deep=state["deep"].shape[1], wide_time=True).eval()
        args = argparse.Namespace(steps=2, max_dt=1, source_cap=0)
        weights = [p.detach().clone() for p in student.parameters()]
        reference = check.core.attack_sample(args, victim, meter, student, x, 0, 0, .7)
        with patch.object(check.core, "teacher_gradient", side_effect=AssertionError("teacher BPTT forbidden")):
            original, _ = check.selector_sample(args, victim, meter, student, x, 0, 0, .7, "original")
            capacity, trace = check.selector_sample(args, victim, meter, student, x, 0, 0, .7, "capacity")
        self.assertEqual(original, reference)
        self.assertEqual(capacity["victim_backward"], 0)
        self.assertEqual(capacity["selector_forwards"], 2)
        self.assertTrue(all(r["unspent"] == 0 for r in trace))
        self.assertGreater(trace[0]["source_cap"], 1)
        self.assertEqual(args.source_cap, 0)
        for parameter, before in zip(student.parameters(), weights):
            self.assertTrue(torch.equal(parameter, before))
            self.assertIsNone(parameter.grad)

    def test_capacity_equals_cap_one_when_sufficient(self):
        victim = fixture_victim()
        meter = WorkloadMeter(victim)
        x = torch.ones(1, 4, 2, 4, 4)
        state = extract_state(victim, meter, x)
        student = TinySelector(state["glob"].shape[1] + 3, hidden=2,
                               n_deep=state["deep"].shape[1], wide_time=True).eval()
        args = argparse.Namespace(steps=2, max_dt=1, source_cap=0)
        expected_args = copy.copy(args)
        expected_args.source_cap = 1
        expected = check.core.attack_sample(expected_args, victim, meter, student, x, 0, 0, .2)
        actual, trace = check.selector_sample(args, victim, meter, student, x, 0, 0, .2, "capacity")
        self.assertTrue(all(r["source_cap"] == 1 for r in trace))
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
