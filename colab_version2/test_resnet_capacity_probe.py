"""Probe logic fixtures only; these are not measured attack results."""
import argparse
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import probe_resnet_capacity as probe
from test_aligned_dagger import FixtureDataset, fixture_victim


class ResnetProbeTests(unittest.TestCase):
    def files(self, root):
        checkpoint = root / "checkpoint_max.pth"
        checkpoint.write_bytes(b"fixture checkpoint")
        a = argparse.Namespace(dataset="DVS128Gesture", T=4, seed=2026,
                               rho_values=[.1, .2, .3], steps=2, max_dt=1,
                               source_cap=0, objective="synops", n_collect=2,
                               n_dagger=1, n_val=2, epochs=1, val_every=1,
                               batch_size=1, hidden=2, lr=.002, mse_weight=.1)
        reference = root / "reference"
        reference.mkdir()
        protocol = probe.core.protocol_for(a, checkpoint)
        protocol.update(planner_policy="minimum_feasible_source_cap",
                        planner_sha256=probe.core.sha(probe.capacity.__file__))
        probe.core.atomic_json(reference / "protocol.json", protocol)
        probe.core.atomic_json(reference / "split.json", {
            "dataset_length": 6, "train_ids": [1, 2], "val_ids": [0, 3]})
        clean = root / "clean.json"
        probe.core.atomic_json(clean, {"checkpoint": str(checkpoint), "T": 4,
                                      "height": 4, "width": 4,
                                      "measured_clean_accuracy": 1., "checkpoint_recorded_accuracy": 1.})
        return ["probe_resnet_capacity.py", "--reference_root", str(reference),
                "--checkpoint", str(checkpoint), "--clean_check", str(clean),
                "--out_dir", str(root / "probe"), "--data_root", "fixture", "--device", "cpu"]

    def test_same_validation_ids_teacher_cost_cache_and_no_parameter_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self.files(root)
            victim = fixture_victim()
            victim.net.arch_name = "resnet"
            before = [p.detach().clone() for p in victim.parameters()]
            immutable = {p: probe.core.sha(p) for p in (root / "reference").glob("*.json")}
            gradient = probe.core.teacher_gradient
            with patch.object(probe.core, "check_common_args"), \
                    patch.object(probe, "make_train_dataset", return_value=FixtureDataset()), \
                    patch.object(probe.capacity, "build_victim", return_value=victim), \
                    patch.object(probe.core, "teacher_gradient", wraps=gradient) as observed:
                with patch("sys.argv", argv):
                    probe.main()
                self.assertEqual(observed.call_count, 2 * 3 * 2)
            for p, old in zip(victim.parameters(), before):
                self.assertTrue(torch.equal(p, old))
                self.assertIsNone(p.grad)
            for path, digest in immutable.items():
                self.assertEqual(probe.core.sha(path), digest)
            records = [probe.load_record(root / "probe" / f"sample{idx:05d}.json", idx, [.1, .2, .3], 2)
                       for idx in (0, 3)]
            self.assertEqual([record["idx"] for record in records], [0, 3])
            with (root / "probe" / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                summary = list(csv.DictReader(stream))
            self.assertTrue(all(int(row["n"]) == 2 and int(row["victim_backward"]) == 2
                                and int(row["selector_forwards"]) == 0 for row in summary))
            with patch("sys.argv", argv), patch.object(probe.core, "check_common_args"), \
                    patch.object(probe, "make_train_dataset", side_effect=AssertionError("cached")), \
                    patch.object(probe.core, "teacher_gradient", side_effect=AssertionError("cached")):
                probe.main()
            self.assertTrue((root / "probe" / "done.json").exists())
            # A changed checkpoint cannot be mixed into the previous probe.
            (root / "checkpoint_max.pth").write_bytes(b"changed")
            with patch("sys.argv", argv), patch.object(probe.core, "check_common_args"):
                with self.assertRaisesRegex(ValueError, "probe settings changed"):
                    probe.main()

    def test_reference_validation_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self.files(root)
            path = root / "reference" / "split.json"
            split = probe.read_json(path)
            split["val_ids"] = [1]
            probe.core.atomic_json(path, split)
            with patch("sys.argv", argv):
                with self.assertRaisesRegex(ValueError, "held-out validation split"):
                    probe.main()


if __name__ == "__main__":
    unittest.main()
