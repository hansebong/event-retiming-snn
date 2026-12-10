"""Synthetic logic fixtures only; these are not measured attack results."""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import probe_fullquota_teacher as run
from test_aligned_dagger import fixture_victim
from test_nmnist_selected_model import SelectedModelTests
from test_nmnist_measured import LabeledDataset


class FullQuotaTests(unittest.TestCase):
    def test_original_anchor_full_quotas_locality_costs_and_frozen_victim(self):
        victim = fixture_victim()
        meter = run.heads.WorkloadMeter(victim)
        a = argparse.Namespace(steps=4, max_dt=1)
        first = run.torch.randint(1, 4, (1, 4, 2, 4, 4),
                                 generator=run.torch.Generator().manual_seed(7)).float()
        old_parameters = [p.detach().clone() for p in victim.parameters()]
        counts = {"forward": 0, "backward": 0}
        original_grad = run.torch.autograd.grad

        def backward(*args, **kwargs):
            counts["backward"] += 1
            return original_grad(*args, **kwargs)

        def hook(*_):
            counts["forward"] += 1

        for rho in (.1, .2, .3):
            counts.update(forward=0, backward=0)
            handle = victim.register_forward_hook(hook)
            try:
                with patch("torch.autograd.grad", side_effect=backward):
                    rows, trace = run.search(a, victim, meter, first, 9, 0, rho)
            finally:
                handle.remove()
            self.assertEqual(counts["forward"], rows[0]["offline_search_forwards"])
            self.assertEqual(counts["backward"], rows[0]["offline_search_backward"])
            self.assertGreater(counts["backward"], 0)
            _, original, _ = run.capacity.trajectory(a, victim, meter, first, 9, 0, rho, "capacity")
            for key in run.capacity.FIELDS:
                self.assertAlmostEqual(rows[0][key], original[key], places=6)
            for policy, row in zip(("teacher_synops", "fullquota_teacher"), rows):
                self.assertEqual(row["policy"], policy)
                steps = [t for t in trace if t["policy"] == policy]
                self.assertEqual(len(steps), a.steps)
                self.assertEqual(row["selected_moves"], int(run.core.rt.budget(first, rho)[0]))
                for step, item in enumerate(steps):
                    k, _ = run.core.schedule(first, rho, step, a.steps)
                    self.assertEqual(item["selected"], k)
                    self.assertEqual(item["requested"], k)
            for metric in ("spikes_adv", "synops_adv"):
                self.assertGreaterEqual(rows[1][metric], rows[0][metric])
        for parameter, old in zip(victim.parameters(), old_parameters):
            self.assertTrue(run.torch.equal(parameter, old))
            self.assertIsNone(parameter.grad)

    def test_train_validation_only_preserve_originals_and_resume_without_queries(self):
        helper = SelectedModelTests()
        with tempfile.TemporaryDirectory() as tmp, helper.mocked():
            root = Path(tmp)
            cli = helper.establish(root)
            run.parent.fit(run.parent.prepare(cli))
            source = root / "measured"
            hashes = {p: run.core.sha(p) for p in source.rglob("*") if p.is_file()}
            argv = ["probe_fullquota_teacher.py", "--experiment_root", str(source), "--model", "resnet",
                    "--reference_capacity", cli.reference_capacity, "--reference_heads", cli.reference_heads]

            def train_only(a, train):
                self.assertTrue(train)
                return LabeledDataset()

            with patch("sys.argv", argv), patch.object(run.core, "make_dataset", side_effect=train_only):
                run.main()
                with patch.object(run.heads, "build_victim", side_effect=AssertionError("cached run must not query")):
                    run.main()
            self.assertTrue((source / "fullquota_teacher_val_v1/resnet/done.json").is_file())
            for path, checksum in hashes.items():
                self.assertEqual(run.core.sha(path), checksum)
            self.assertFalse((source / "test_subset1000_seed2026").exists())


if __name__ == "__main__":
    unittest.main()
