"""Synthetic algorithm/control-flow fixtures, not real attack measurements."""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train_batch_corrected_dagger as run
from selector import TinySelector
from test_aligned_dagger import fixture_victim
from test_nmnist_selected_model import SelectedModelTests
from test_nmnist_measured import LabeledDataset


class BatchCorrectedTests(unittest.TestCase):
    def test_full_actor_anchor_actual_costs_constraints_and_exact_label_training(self):
        victim = fixture_victim()
        meter = run.heads.WorkloadMeter(victim)
        first = run.torch.randint(1, 4, (1, 4, 2, 4, 4), generator=run.torch.Generator().manual_seed(44)).float()
        state = run.heads.extract_state(victim, meter, first)
        guide = run.heads.PlanHeads(TinySelector(state["glob"].shape[1]+3, hidden=2,
                                               n_deep=state["deep"].shape[1], wide_time=True)).eval()
        a = argparse.Namespace(steps=4, max_dt=1)
        original = run.heads.attack(a, victim, meter, guide, first, 0, 0, .3)
        params = [p.detach().clone() for p in victim.parameters()]
        counters = {"victim": 0, "guide": 0, "backward": 0}
        grad = run.torch.autograd.grad

        def vh(*_):
            counters["victim"] += 1

        def ah(*_):
            counters["guide"] += 1

        def bg(*args, **kwargs):
            counters["backward"] += 1
            return grad(*args, **kwargs)

        hv, ha = victim.register_forward_hook(vh), guide.register_forward_hook(ah)
        oracle = run.Oracle(victim, meter, guide)
        try:
            with patch("torch.autograd.grad", side_effect=bg):
                chosen, anchor, clean = run.search(a, oracle, first, first, .3)
        finally:
            hv.remove()
            ha.remove()
        self.assertEqual(counters, {"victim": oracle.forwards, "guide": oracle.guide_forwards, "backward": oracle.backward})
        self.assertEqual(anchor["actual"]["spikes"], original["spikes_adv"])
        self.assertEqual(anchor["actual"]["synops"], original["synops_adv"])
        self.assertTrue(run.fit.teacher.no_worse(chosen, anchor))
        self.assertEqual(sum(int(action["plan"][2].sum()) for action in chosen["path"]), int(run.core.rt.budget(first, .3)[0]))
        for action in chosen["path"]:
            run.fit.validate_plan(action["x"][0], action["plan"], action["k"], 1)
            suffix, base, _ = run.search(a, oracle, first, action["x"], .3, action["step"])
            self.assertTrue(run.fit.teacher.no_worse(suffix, base))
            self.assertEqual(suffix["path"][0]["step"], action["step"])
        action = chosen["path"][0]
        record = run.fit.state_record(action, oracle.state(action["x"]), 0, 0, .3, "synthetic")
        # Labels are the stored source/destination/amount, not a regenerated field.
        with patch.object(run.core.rt, "plan_greedy", side_effect=AssertionError("do not regenerate labels")):
            loss, _ = run.fit.decision_loss(guide(*run.fit.inputs(record, "cpu")), record, a, .1)
            loss.backward()
        self.assertTrue(bool(run.torch.isfinite(loss)))
        for p, old in zip(victim.parameters(), params):
            self.assertTrue(run.torch.equal(p, old))
            self.assertIsNone(p.grad)

    def test_real_dagger_resume_gate_and_unchanged_deployment(self):
        helper = SelectedModelTests()
        with tempfile.TemporaryDirectory() as tmp, helper.mocked():
            root = Path(tmp)
            cli = helper.establish(root)
            cli.model = "vgg"
            run.parent.fit(run.parent.prepare(cli))
            common = ["--experiment_root", str(root / "measured"), "--model", "vgg",
                      "--reference_capacity", cli.reference_capacity, "--reference_heads", cli.reference_heads,
                      "--n_teacher_images", "1", "--n_dagger_images", "1", "--base_epochs", "1", "--dagger_epochs", "1"]
            with patch("sys.argv", ["train_fullquota_dagger.py", *common]):
                run.fit.main()
            source = root / "measured"
            protected = {p: run.core.sha(p) for p in source.rglob("*") if p.is_file()}
            atomic = run.core.atomic_save

            def interrupt(path, value):
                atomic(path, value)
                if Path(path).parent.name == "student_visited":
                    raise InterruptedError("synthetic interruption after committed image")

            def train_only(a, train):
                self.assertTrue(train)
                return LabeledDataset()

            # Force the gate for this synthetic control-flow test, independent
            # of whether this tiny fixture has any improvable spike counts.
            argv = ["train_batch_corrected_dagger.py", *common]
            with patch("sys.argv", argv), patch.object(run.core, "make_dataset", side_effect=train_only), \
                    patch.object(run, "has_training_gain", return_value=True):
                with patch.object(run.core, "atomic_save", side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        run.main()
                out = source / "batch_corrected_dagger_v1/vgg"
                visited = next((out / "student_visited").glob("*.pt"))
                checksum = run.core.sha(visited)
                with patch.object(run.Oracle, "joint_field", side_effect=AssertionError("reuse saved labels")):
                    run.main()
                    run.main()
                self.assertEqual(run.core.sha(visited), checksum)
                done = run.nm.read_json(out / "done.json")
                self.assertTrue(done["trained"])
                self.assertFalse(done["test_evaluated"])
                actor = run.heads.load_actor(out / "best.pt", "cpu", done["identity"])
                _, job, _, _ = run.previous.pilot_job(run.parent.prepare(cli))
                victim = helper.victim(job["a"].checkpoint)
                meter = run.heads.WorkloadMeter(victim)
                x, label = LabeledDataset()[0]
                with patch.object(run.Oracle, "joint_field", side_effect=AssertionError("deployment has no teacher")):
                    measured = run.heads.attack(job["a"], victim, meter, actor, x.unsqueeze(0).float(), label, 0, .3)
                self.assertEqual(measured["victim_backward"], 0)
                self.assertEqual(measured["selector_forwards"], job["a"].steps)
            # Separate output for the no-gain gate: no fitting/visited collection.
            with patch("sys.argv", [*argv, "--out_root", str(source / "synthetic_no_gain")]), \
                    patch.object(run, "has_training_gain", return_value=False), \
                    patch.object(run.torch.optim.Adam, "step", side_effect=AssertionError("no gain: no optimizer step")):
                run.main()
            no_gain = source / "synthetic_no_gain/vgg"
            self.assertFalse(run.nm.read_json(no_gain / "done.json")["trained"])
            self.assertFalse((no_gain / "student_visited").exists())
            original = run.heads.load_actor(job["best"], "cpu", job["identity"])
            unchanged = run.heads.load_actor(no_gain / "best.pt", "cpu", run.nm.read_json(no_gain / "identity.json"))
            self.assertTrue(all(run.torch.equal(v, unchanged.state_dict()[k]) for k, v in original.state_dict().items()))
            self.assertTrue(run.has_training_gain([{"spike_gain_pp": .1}]))
            self.assertFalse(run.has_training_gain([{"spike_gain_pp": 0.}]))
            for path, checksum in protected.items():
                self.assertEqual(run.core.sha(path), checksum)
            self.assertFalse((source / "test_subset1000_seed2026").exists())


if __name__ == "__main__":
    unittest.main()
