"""Synthetic intervention/identity tests; not experimental performance data."""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import probe_vgg_destinations as run
from selector import TinySelector
from test_aligned_dagger import fixture_victim
from test_nmnist_measured import LabeledDataset
from test_nmnist_selected_model import SelectedModelTests


class DestinationTests(unittest.TestCase):
    def test_fixed_sources_amounts_second_choice_and_spread_tie_rules(self):
        x = run.torch.ones(4, 2, 2, 2)
        q = run.torch.randn(x.shape, generator=run.torch.Generator().manual_seed(3))
        src = run.torch.tensor([1, 9, 2, 17, 10, 18])
        td, _ = run.heads.destination_and_priority(q, run.torch.zeros_like(q), 1)
        sites = x[0].numel()
        original = src, td.flatten()[src]*sites+src%sites, run.torch.ones_like(src)
        for condition in run.CONDITIONS:
            plan = run.destination_plan(x, q, original, 1, condition)
            self.assertTrue(run.torch.equal(plan[0], original[0]))
            self.assertTrue(run.torch.equal(plan[2], original[2]))
            run.fit.validate_plan(x, plan, len(src), 1)
        second = run.destination_plan(x, q, original, 1, "second_choice")
        for i, source in enumerate(src.tolist()):
            allowed = [t for t in range(4) if 0 < abs(t-source//sites) <= 1 and t != int(original[1][i])//sites]
            if allowed:
                best = max(allowed, key=lambda t: (float(q.reshape(4, sites)[t, source%sites]), -t))
                self.assertEqual(int(second[1][i]), best*sites+source%sites)
            else:
                self.assertEqual(int(second[1][i]), int(original[1][i]))
        spread = run.destination_plan(x, q, original, 1, "spread")
        load = x.flatten().clone()
        load.index_add_(0, original[0], -original[2].float())
        for i, source in enumerate(src.tolist()):
            allowed = [t*sites+source%sites for t in range(4) if 0 < abs(t-source//sites) <= 1]
            best = min(allowed, key=lambda d: (float(load[d]), -float(q.flatten()[d]), d))
            self.assertEqual(int(spread[1][i]), best)
            load[best] += original[2][i]

    def test_original_rollout_unchanged_all_branches_remeasure_and_calls_exact(self):
        victim = fixture_victim()
        meter = run.heads.WorkloadMeter(victim)
        first = run.torch.randint(1, 4, (1, 4, 2, 4, 4), generator=run.torch.Generator().manual_seed(9)).float()
        state = run.heads.extract_state(victim, meter, first)
        actor = run.heads.PlanHeads(TinySelector(state["glob"].shape[1]+3, hidden=2,
                                               n_deep=state["deep"].shape[1], wide_time=True)).eval()
        a = argparse.Namespace(steps=4, max_dt=1)
        reference = run.audit.audit_attack(a, victim, meter, actor, first, 0, 1, .3)
        params = [p.detach().clone() for p in victim.parameters()]
        counts = {"victim": 0, "actor": 0}

        def vh(*_):
            counts["victim"] += 1

        def ah(*_):
            counts["actor"] += 1

        hv, ha = victim.register_forward_hook(vh), actor.register_forward_hook(ah)
        try:
            with patch("torch.autograd.grad", side_effect=AssertionError("no victim backward")):
                result = run.controlled_attack(a, victim, meter, actor, first, 0, 1, .3, reference)
        finally:
            hv.remove()
            ha.remove()
        self.assertEqual(result["original_row"], reference["row"])
        self.assertEqual(counts["victim"], result["execution"]["victim_forwards_total"])
        self.assertEqual(counts["actor"], 4)
        current = first.clone()
        for step in range(1, 5):
            trials = [t for t in result["trials"] if t["step"] == step]
            self.assertEqual([t["condition"] for t in trials], list(run.CONDITIONS))
            original = trials[0]["plan"]
            for trial in trials:
                plan = tuple(run.torch.tensor(trial["plan"][k], dtype=run.torch.long) for k in ("src", "dst", "amount"))
                self.assertEqual(trial["plan"]["src"], original["src"])
                self.assertEqual(trial["plan"]["amount"], original["amount"])
                candidate = run.core.rt.apply_plan(current[0], plan).unsqueeze(0)
                observed, _, _ = run.observe(victim, meter, candidate)
                baseline = reference["snapshots"][step]
                clean = reference["snapshots"][0]
                for key, metric in (("spikes", "spike_change_vs_original_pp"), ("synops", "synops_change_vs_original_pp")):
                    self.assertAlmostEqual(trial[metric], 100*(observed[key]-baseline[key])/clean[key])
                    self.assertAlmostEqual(sum(layer[metric] for layer in trial["layer_differences"]), trial[metric])
            plan = tuple(run.torch.tensor(original[k], dtype=run.torch.long) for k in ("src", "dst", "amount"))
            current = run.core.rt.apply_plan(current[0], plan).unsqueeze(0)
        for p, old in zip(victim.parameters(), params):
            self.assertTrue(run.torch.equal(p, old))
            self.assertIsNone(p.grad)

    def test_validation_only_reference_matching_resume_and_old_artifacts_preserved(self):
        helper = SelectedModelTests()
        with tempfile.TemporaryDirectory() as tmp, helper.mocked():
            root = Path(tmp)
            cli = helper.establish(root)
            cli.model = "vgg"
            run.parent.fit(run.parent.prepare(cli))
            common = ["--experiment_root", str(root / "measured"), "--model", "vgg",
                      "--reference_capacity", cli.reference_capacity, "--reference_heads", cli.reference_heads]
            with patch("sys.argv", ["train_fullquota_dagger.py", *common, "--n_teacher_images", "1", "--n_dagger_images", "1",
                                    "--base_epochs", "1", "--dagger_epochs", "1"]):
                run.fit.main()
            epoch = run.nm.read_json(root / "measured/fullquota_dagger_pilot_v1/vgg/done.json")["best_epoch"]
            with patch("sys.argv", ["diagnose_vgg_mechanism.py", *common, "--expected_epoch", str(epoch)]):
                run.audit.main()
            protected = {p: run.core.sha(p) for p in (root / "measured").rglob("*") if p.is_file()}
            argv = ["probe_vgg_destinations.py", *common, "--expected_epoch", str(epoch)]
            original_save = run.core.atomic_json

            def interrupt(path, blob):
                original_save(path, blob)
                if Path(path).name.startswith("sample") and "destination_control_v1" in Path(path).parts:
                    raise InterruptedError("synthetic interruption after complete image")

            def train_only(a, train):
                self.assertTrue(train)
                return LabeledDataset()

            with patch("sys.argv", argv), patch.object(run.core, "make_dataset", side_effect=train_only), \
                    patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no teacher")):
                with patch.object(run.core, "atomic_json", side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        run.main()
                with patch.object(run.heads, "build_victim", side_effect=AssertionError("cached record must be reused")):
                    run.main()
                    run.main()
            out = root / "measured/destination_control_v1/vgg"
            self.assertTrue(run.nm.read_json(out / "done.json")["original_trajectory_reproduced"])
            for path, checksum in protected.items():
                self.assertEqual(run.core.sha(path), checksum)
            self.assertFalse((root / "measured/test_subset1000_seed2026").exists())


if __name__ == "__main__":
    unittest.main()
