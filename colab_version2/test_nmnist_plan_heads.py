"""N-MNIST lifecycle fixtures, not measured dataset performance."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

import run_nmnist_plan_heads as run
from test_resnet_plan_heads import ResnetPlanHeadTests
from test_aligned_dagger import FixtureDataset, fixture_victim


class Dataset(FixtureDataset):
    def __getitem__(self, index):
        x, _ = super().__getitem__(index)
        return x, 0


class NmnistTests(unittest.TestCase):
    def inputs(self, root):
        ResnetPlanHeadTests().create_reference(root)
        return ["run_nmnist_plan_heads.py", "--checkpoint_root", str(root / "victims"),
                "--reference_capacity", str(root / "reference_capacity/vgg"),
                "--reference_heads", str(root / "reference_heads/vgg"),
                "--out_root", str(root / "nm"), "--data_root", "fixture", "--device", "cpu",
                "--models", "resnet", "--log_every", "2", "--clean_batch_size", "1"]

    def profile(self, checkpoint, model):
        return {"model": model, "checkpoint": str(checkpoint.absolute()),
                "checkpoint_sha256": run.core.sha(checkpoint), "T": 4, "height": 4,
                "width": 4, "split": "number", "recorded_accuracy": 1.}

    def victim(self, *args, **kwargs):
        v = fixture_victim()
        v.net.arch_name = "resnet"
        nn.init.constant_(v.net.net[-1].weight[0], 1.)
        nn.init.constant_(v.net.net[-1].weight[1], -1.)
        nn.init.zeros_(v.net.net[-1].bias)
        return v

    def test_clean_probe_fit_and_frozen_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self.inputs(root)
            source_files = [Path(run.core.__file__), Path(run.heads.__file__), Path(run.capacity.__file__)]
            before = {p: run.core.sha(p) for p in source_files}
            dataset_calls, built = [], []

            def data(a, train):
                self.assertEqual(a.dataset, "NMNIST")
                dataset_calls.append(train)
                return Dataset()

            def build(*a, **kw):
                v = self.victim()
                built.append((v, [p.detach().clone() for p in v.parameters()]))
                return v

            with patch.object(run, "read_profile", side_effect=self.profile), \
                    patch.object(run.core, "check_common_args", side_effect=ResnetPlanHeadTests.common_args), \
                    patch.object(run.core, "make_dataset", side_effect=data), \
                    patch.object(run.heads, "build_victim", side_effect=build), \
                    patch.object(run.core, "build_victim", side_effect=build):
                with patch("sys.argv", argv + ["--stage", "fit"]):
                    with self.assertRaises(FileNotFoundError):
                        run.main()
                with patch("sys.argv", argv + ["--stage", "clean"]), \
                        patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no teacher at clean")):
                    run.main()
                clean = run.read_json(root / "nm/clean/resnet/result.json")
                self.assertTrue(clean["reproduced"])
                self.assertEqual(clean["n"], 6)
                self.assertTrue(dataset_calls and not any(dataset_calls))
                dataset_calls.clear()
                with patch("sys.argv", argv + ["--stage", "probe"]):
                    run.main()
                self.assertTrue(dataset_calls and all(dataset_calls))
                dataset_calls.clear()
                with patch("sys.argv", argv + ["--stage", "fit"]):
                    run.main()
                self.assertTrue(dataset_calls and all(dataset_calls))
                for phase in ("warm", "capacity"):
                    p = run.read_json(root / "nm" / phase / "resnet/protocol.json")
                    self.assertEqual(p["dataset"], "NMNIST")
                    self.assertEqual(p["T"], 4)
                    self.assertEqual(p["nmnist_adapter_sha256"], run.core.sha(run.__file__))
                with patch("sys.argv", argv + ["--stage", "fit"]), \
                        patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no recollection")):
                    run.main()
                dataset_calls.clear()
                with patch("sys.argv", argv + ["--stage", "evaluate"]), \
                        patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no teacher at test")), \
                        patch("torch.autograd.grad", side_effect=AssertionError("no backward at test")):
                    run.main()
                self.assertTrue(dataset_calls and not any(dataset_calls))
                with (root / "nm/test/summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertTrue(all(int(row["n"]) == 6 and int(row["victim_backward"]) == 0 for row in rows))
            for path, digest in before.items():
                self.assertEqual(run.core.sha(path), digest)
            for victim, parameters in built:
                for p, old in zip(victim.parameters(), parameters):
                    self.assertTrue(torch.equal(p, old))
                    self.assertIsNone(p.grad)

    def test_failed_clean_blocks_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self.inputs(root)
            with patch.object(run, "read_profile", side_effect=self.profile), \
                    patch.object(run.core, "check_common_args", side_effect=ResnetPlanHeadTests.common_args):
                # Set up a valid experiment identity before providing a failed baseline.
                with patch("sys.argv", argv + ["--stage", "probe"]):
                    with self.assertRaises(FileNotFoundError):
                        run.main()
                folder = root / "nm/clean/resnet"
                folder.mkdir(parents=True)
                run.core.atomic_json(folder / "result.json", {"reproduced": False})
                with patch("sys.argv", argv + ["--stage", "probe"]), \
                        patch.object(run.core, "check_common_args", side_effect=ResnetPlanHeadTests.common_args), \
                        patch.object(run.core, "teacher_gradient", side_effect=AssertionError("must stop")):
                    with self.assertRaisesRegex(ValueError, "clean reproduction must pass"):
                        run.main()


if __name__ == "__main__":
    unittest.main()
