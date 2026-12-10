"""Nested-prefix logic/cost tests; these fixtures are not attack results."""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import probe_nested_prefix as run
from selector import TinySelector
from test_aligned_dagger import fixture_victim
from test_nmnist_selected_model import SelectedModelTests
from test_nmnist_measured import LabeledDataset


class NestedPrefixTests(unittest.TestCase):
    def test_nested_outputs_feasible_queries_exact_forward_cost_and_remeasurement(self):
        victim = fixture_victim()
        meter = run.heads.WorkloadMeter(victim)
        first = run.torch.ones(1, 4, 2, 4, 4)
        state = run.heads.extract_state(victim, meter, first)
        actor = run.heads.PlanHeads(TinySelector(state["glob"].shape[1]+3, hidden=2,
                                               n_deep=state["deep"].shape[1], wide_time=True)).eval()
        a = argparse.Namespace(steps=4, max_dt=1)
        params = [p.detach().clone() for p in victim.parameters()]
        for seed in range(3):
            generator = run.torch.Generator().manual_seed(seed)
            x = run.torch.randint(1, 4, first.shape, generator=generator).float()
            rows, traces = [], []
            for rho in (0., .1, .2, .3):
                counts = {"victim": 0, "actor": 0}

                def victim_hook(*_):
                    counts["victim"] += 1

                def actor_hook(*_):
                    counts["actor"] += 1

                vh, ah = victim.register_forward_hook(victim_hook), actor.register_forward_hook(actor_hook)
                try:
                    with patch("torch.autograd.grad", side_effect=AssertionError("no backward allowed")):
                        output, row, trace = run.attack(a, victim, meter, actor, x, 0, 0, rho, .3)
                finally:
                    vh.remove()
                    ah.remove()
                self.assertEqual(counts, {"victim": 5, "actor": 4})
                self.assertEqual(row["victim_backward"], 0)
                self.assertEqual(row["selector_forwards"], 4)
                budget = int(run.core.rt.budget(x, rho)[0])
                self.assertLessEqual(row["returned_gross_moves"], budget)
                self.assertTrue(all(t["spent_after"] <= budget for t in trace))
                run.core.rt.check_retiming(x, output)
                with meter.record():
                    logits = victim(output)
                self.assertEqual(float(meter.spikes[0]), row["spikes_adv"])
                self.assertEqual(float(meter.synops[0]), row["synops_adv"])
                self.assertEqual(int(logits.argmax(1)[0]) == 0, bool(row["adv_ok"]))
                rows.append(row)
                traces.append(trace)
            run.assert_nested(rows)
            # Active lower-budget prefixes must match the reference trajectory.
            for small in traces[:-1]:
                for step, trace in enumerate(small):
                    if trace["blocked"]:
                        break
                    self.assertEqual(trace["input_after_sha256"], traces[-1][step]["input_after_sha256"])
        for parameter, old in zip(victim.parameters(), params):
            self.assertTrue(run.torch.equal(parameter, old))
            self.assertIsNone(parameter.grad)

    def test_validation_only_original_files_preserved_and_cached_run_needs_no_queries(self):
        helper = SelectedModelTests()
        with tempfile.TemporaryDirectory() as tmp, helper.mocked():
            root = Path(tmp)
            cli = helper.establish(root)
            run.parent.fit(run.parent.prepare(cli))
            source = root / "measured"
            hashes = {p: run.core.sha(p) for p in source.rglob("*") if p.is_file()}
            argv = ["probe_nested_prefix.py", "--experiment_root", str(source), "--model", "resnet",
                    "--reference_capacity", cli.reference_capacity, "--reference_heads", cli.reference_heads]

            def train_only(a, train):
                self.assertTrue(train)
                return LabeledDataset()

            with patch("sys.argv", argv), patch.object(run.core, "make_dataset", side_effect=train_only), \
                    patch("torch.autograd.grad", side_effect=AssertionError("no input backward")):
                run.main()
                with patch.object(run.heads, "build_victim", side_effect=AssertionError("cached validation")):
                    run.main()
            out = source / "nested_prefix_val_v1/resnet"
            self.assertTrue((out / "done.json").is_file())
            for path, fingerprint in hashes.items():
                self.assertEqual(run.core.sha(path), fingerprint)
            self.assertFalse((source / "test_subset1000_seed2026").exists())
            with self.assertRaises(AssertionError):
                run.assert_nested([{"rho": .1, "spikes_adv": 5, "synops_adv": 5},
                                   {"rho": .2, "spikes_adv": 4, "synops_adv": 6}])


if __name__ == "__main__":
    unittest.main()
