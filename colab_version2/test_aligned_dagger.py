"""Logic fixtures only: no experimental datasets or performance claims."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
from spikingjelly.activation_based import functional, layer, neuron, surrogate

import run_aligned_dagger as run
from victim import Victim


def fixture_victim():
    class Net(nn.Module):
        stage_lif_indices = (2,)
        input_norm = None

        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                layer.Conv2d(2, 2, 3, padding=1, bias=False),
                layer.BatchNorm2d(2), neuron.LIFNode(tau=2., decay_input=False),
                layer.AvgPool2d(2), layer.Flatten(), layer.Linear(8, 2),
                neuron.LIFNode(tau=2., decay_input=False), layer.Linear(2, 2),
            )
            functional.set_step_mode(self, "m")
            nn.init.constant_(self.net[0].weight, 0.5)
            nn.init.constant_(self.net[5].weight, 0.2)
            nn.init.zeros_(self.net[5].bias)

        def forward(self, x):
            functional.reset_net(self)
            return self.net(x)

    victim = Victim(Net()).eval()
    for parameter in victim.parameters():
        parameter.requires_grad_(False)
    for module in victim.modules():
        if isinstance(module, neuron.LIFNode):
            module.surrogate_function = surrogate.ATan(alpha=1.)
            module.train()
    return victim


class FixtureDataset:
    def __len__(self):
        return 6

    def __getitem__(self, index):
        x = torch.ones(4, 2, 4, 4)
        x[index % 4, :, 0, 0] += 1
        return x, index % 2


class AlignedTests(unittest.TestCase):
    def test_chunk_schedule_and_context(self):
        x = torch.ones(1, 4, 2, 4, 4)
        chunks = [run.schedule(x, 0.3, step, 4) for step in range(4)]
        self.assertEqual(sum(k for k, _ in chunks), int(run.rt.budget(x, 0.3)[0]))
        self.assertEqual(chunks[0][1][1], 0)
        self.assertGreater(chunks[0][1][2], chunks[-1][1][2])
        glob = torch.zeros(1, 4, 4)
        augmented = run.conditioned_glob(glob, chunks[1][1])
        self.assertEqual(augmented.shape, (1, 7, 4))
        self.assertTrue(torch.equal(glob, augmented[:, :4]))

    def test_fit_resume_and_frozen_evaluation(self):
        victim = fixture_victim()
        original_parameters = [p.detach().clone() for p in victim.parameters()]
        dataset_calls = []

        def dataset(_args, train):
            dataset_calls.append(train)
            return FixtureDataset()

        with tempfile.TemporaryDirectory() as tmp:
            root, output = Path(tmp) / "checkpoints", Path(tmp) / "experiment"
            for name in run.MODEL_DIRS.values():
                directory = root / name
                directory.mkdir(parents=True)
                (directory / "checkpoint_max.pth").write_bytes(name.encode())
            args = ["run_aligned_dagger.py", "--checkpoint_root", str(root), "--out_root", str(output),
                    "--source_cap", "0", "--device", "cpu", "--T", "4", "--steps", "2",
                    "--n_collect", "2", "--n_dagger", "1", "--n_val", "1", "--n_test", "2",
                    "--epochs", "1", "--hidden", "2", "--val_every", "1"]
            with patch.object(run, "check_common_args"), patch.object(run, "build_victim", return_value=victim), \
                    patch.object(run, "make_dataset", side_effect=dataset):
                with patch("sys.argv", args):
                    run.main()
                self.assertTrue(all(dataset_calls), "fit must not access the test split")
                for name in run.MODEL_DIRS:
                    directory = output / name
                    split = json.loads((directory / "split.json").read_text())
                    self.assertTrue(set(split["val_ids"]).isdisjoint(split["train_ids"]))
                    self.assertTrue(set(split["dagger_ids"]).issubset(split["train_ids"]))
                    self.assertEqual(len(list((directory / "oracle").glob("sample*_step*.pt"))), 4)
                    self.assertEqual(len(list((directory / "visited").glob("sample*_step*.pt"))), 2)
                    self.assertTrue((directory / "dagger" / "best.pt").exists())
                    base = torch.load(directory / "base" / "best.pt", weights_only=False)
                    dagger = torch.load(directory / "dagger" / "best.pt", weights_only=False)
                    self.assertGreaterEqual(dagger["val_score"], base["val_score"])
                # Fully completed fit resumes without recomputing teacher labels.
                with patch.object(run, "teacher_gradient", side_effect=AssertionError("unexpected BPTT")):
                    with patch("sys.argv", args):
                        run.main()
                    # Evaluating the frozen selector must never call teacher BPTT.
                    with patch("sys.argv", args + ["--stage", "evaluate"]):
                        run.main()
                self.assertIn(False, dataset_calls)
                for name in run.MODEL_DIRS:
                    directory = output / name
                    meta = json.loads((directory / "test" / "run.json").read_text())
                    self.assertEqual(meta["victim_backward"], 0)
                    self.assertTrue((directory / "test" / "summary.csv").exists())
                # Different attack constraints cannot silently reuse old labels.
                changed = list(args)
                changed[changed.index("--source_cap") + 1] = "1"
                with patch("sys.argv", changed):
                    with self.assertRaisesRegex(ValueError, "different protocol"):
                        run.main()
        for parameter, before in zip(victim.parameters(), original_parameters):
            self.assertTrue(torch.equal(parameter, before))
            self.assertIsNone(parameter.grad)


if __name__ == "__main__":
    unittest.main()
