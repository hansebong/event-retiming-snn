"""Synthetic profiling/parity fixtures, not experimental observations."""
import argparse
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from spikingjelly.activation_based import functional, layer, neuron
import diagnose_vgg_mechanism as run
from selector import TinySelector
from test_aligned_dagger import fixture_victim
from test_nmnist_measured import LabeledDataset
from test_nmnist_selected_model import SelectedModelTests


class MechanismTests(unittest.TestCase):
    def test_reset_reconstruction_and_odd_pool_border_accounting(self):
        lif = neuron.LIFNode(tau=2., decay_input=False, v_threshold=1., v_reset=0.)
        functional.set_step_mode(lif, "m")
        current = run.torch.tensor([.8, .8, -.3, 2.4]).view(4, 1, 1, 1, 1)
        spikes = lif(current)
        record = run.lif_record(lif, current, spikes)
        self.assertEqual(record["reset_reconstruction_valid"], 1)
        self.assertEqual(record["spike_reconstruction_mismatches"], 0)
        self.assertGreater(record["reset_excess_sum"], 0.)
        pool = layer.AvgPool2d(2)
        functional.set_step_mode(pool, "m")
        x = run.torch.ones(2, 1, 1, 5, 5)
        result = run.pool_record(pool, x, pool(x))
        self.assertEqual(result["pool_discarded_border_sum"], 18.)
        self.assertEqual(result["pool_scaled_output_minus_retained"], 0.)

    def test_attack_parity_query_counts_and_additive_layer_attribution(self):
        victim = fixture_victim()
        meter = run.heads.WorkloadMeter(victim)
        first = run.torch.randint(1, 4, (1, 4, 2, 4, 4),
                                 generator=run.torch.Generator().manual_seed(91)).float()
        state = run.heads.extract_state(victim, meter, first)
        actor = run.heads.PlanHeads(TinySelector(state["glob"].shape[1]+3, hidden=2,
                                               n_deep=state["deep"].shape[1], wide_time=True)).eval()
        a = argparse.Namespace(steps=4, max_dt=1, rho_values=[.1, .2, .3])
        params = [p.detach().clone() for p in victim.parameters()]
        attacks = []
        for rho in a.rho_values:
            original = run.heads.attack(a, victim, meter, actor, first, 0, 2, rho)
            counts = {"victim": 0, "actor": 0}

            def vh(*_):
                counts["victim"] += 1

            def ah(*_):
                counts["actor"] += 1

            hv, ha = victim.register_forward_hook(vh), actor.register_forward_hook(ah)
            try:
                with patch("torch.autograd.grad", side_effect=AssertionError("no victim input backward")):
                    result = run.audit_attack(a, victim, meter, actor, first, 0, 2, rho)
            finally:
                hv.remove()
                ha.remove()
            self.assertEqual(original, result["row"])
            self.assertEqual(counts, {"victim": 5, "actor": 4})
            self.assertEqual(result["victim_backward"], 0)
            for snap in result["snapshots"]:
                self.assertTrue(all(r["reset_reconstruction_valid"] == 1 for r in snap["layers"] if r["kind"] == "lif"))
            self.assertTrue(all(action["selected"] == action["requested"] for action in result["actions"]))
            attacks.append(result)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run.publish(out, [{"idx": 2, "attacks": attacks}], a, "vgg", 4)
            with (out / "rho_layer_summary.csv").open(encoding="utf-8-sig") as stream:
                differences = list(csv.DictReader(stream))
            for low, high in ((.1, .2), (.2, .3)):
                group = [r for r in differences if float(r["rho_low"]) == low and float(r["rho_high"]) == high]
                left, right = [next(atk for atk in attacks if atk["row"]["rho"] == rho)["row"] for rho in (low, high)]
                for kind, field, ratio in (("lif", "mean_spike_change_contribution_pp", "spike_ratio"),
                                            ("synops", "mean_synops_change_contribution_pp", "synops_ratio")):
                    self.assertAlmostEqual(sum(float(r[field]) for r in group if r["kind"] == kind),
                                           100*(right[ratio]-left[ratio]), places=6)
        for p, old in zip(victim.parameters(), params):
            self.assertTrue(run.torch.equal(p, old))
            self.assertIsNone(p.grad)

    def test_validation_only_resume_matches_saved_final_validation_and_preserves_old_files(self):
        helper = SelectedModelTests()
        with tempfile.TemporaryDirectory() as tmp, helper.mocked():
            root = Path(tmp)
            cli = helper.establish(root)
            cli.model = "vgg"
            run.parent.fit(run.parent.prepare(cli))
            argv = ["train_fullquota_dagger.py", "--experiment_root", str(root / "measured"), "--model", "vgg",
                    "--reference_capacity", cli.reference_capacity, "--reference_heads", cli.reference_heads,
                    "--n_teacher_images", "1", "--n_dagger_images", "1", "--base_epochs", "1", "--dagger_epochs", "1"]
            with patch("sys.argv", argv):
                run.fit.main()
            source = root / "measured"
            done = run.nm.read_json(source / "fullquota_dagger_pilot_v1/vgg/done.json")
            protected = {p: run.core.sha(p) for p in source.rglob("*") if p.is_file()}
            argv = ["diagnose_vgg_mechanism.py", "--experiment_root", str(source), "--model", "vgg",
                    "--expected_epoch", str(done["best_epoch"]), "--reference_capacity", cli.reference_capacity,
                    "--reference_heads", cli.reference_heads]

            def train_only(a, train):
                self.assertTrue(train)
                return LabeledDataset()

            with patch("sys.argv", argv), patch.object(run.core, "make_dataset", side_effect=train_only), \
                    patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no teacher")):
                run.main()
                with patch.object(run.heads, "build_victim", side_effect=AssertionError("cached run needs no forwards")):
                    run.main()
            out = source / "mechanism_audit_v1/vgg"
            self.assertTrue(run.nm.read_json(out / "done.json")["selected_validation_reproduced"])
            for path, checksum in protected.items():
                self.assertEqual(run.core.sha(path), checksum)
            self.assertFalse((source / "test_subset1000_seed2026").exists())


if __name__ == "__main__":
    unittest.main()
