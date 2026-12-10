"""Checks audit consistency using deterministic logic fixtures, not experiment data."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import audit_aligned_imitation as audit
import run_aligned_dagger as core
from selector import TinySelector, normalize_target


class AuditTests(unittest.TestCase):
    def test_reads_frozen_targets_without_changing_training_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = {"T": 4, "seed": 2026, "source_cap": 0, "max_dt": 1}
            model = TinySelector(5, hidden=2, n_deep=2, wide_time=False)
            for parameter in model.parameters():
                parameter.data.zero_()
            x = torch.ones(1, 4, 2, 2, 2)
            target = normalize_target(torch.arange(4.).reshape(1, 4, 1, 1, 1).expand_as(x), x)
            k, context = core.schedule(x, 0.2, 0, 2)
            record = {
                "x": x[0].int(), "stem": torch.zeros(3, 4, 2, 2),
                "glob": torch.zeros(2, 4), "deep": torch.zeros(2, 4, 2, 2),
                "target": target[0], "context": torch.tensor(context),
                "k": k, "idx": 0, "rho": 0.2, "step": 0, "protocol": protocol,
            }
            immutable = []
            for name in ("vgg", "simple"):
                directory = root / name
                directory.mkdir()
                core.atomic_json(directory / "protocol.json", protocol)
                for policy in ("base", "dagger"):
                    folder = directory / policy
                    folder.mkdir()
                    core.save_student(folder / "best.pt", model, protocol, 1, 1.)
                    immutable.append(folder / "best.pt")
                for phase in ("oracle", "visited"):
                    folder = directory / phase
                    folder.mkdir()
                    core.atomic_save(folder / "sample00000_step0.pt", record)
                    core.atomic_json(folder / "done.json", {"records": 1, "protocol": protocol})
                    immutable.append(folder / "sample00000_step0.pt")
            hashes = {path: core.sha(path) for path in immutable}
            args = ["audit_aligned_imitation.py", "--out_root", str(root), "--device", "cpu"]
            with patch("sys.argv", args):
                audit.main()
            for path, expected in hashes.items():
                self.assertEqual(core.sha(path), expected)
            output = root / "imitation_audit_v1"
            meta = json.loads((output / "run.json").read_text())
            self.assertEqual(meta["victim_backward"], 0)
            self.assertFalse(meta["parameter_training"])
            rows = audit.audit_model(root, "vgg", "cpu", 1)
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertGreater(row["teacher_utility"], 0)
                self.assertLessEqual(row["linear_utility_ratio"], 1.00001)


if __name__ == "__main__":
    unittest.main()
