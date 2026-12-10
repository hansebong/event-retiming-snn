"""Optional-action pilot logic fixtures; no measured dataset results."""
import argparse
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pilot_optional_moves as run
from selector import TinySelector
from test_aligned_dagger import fixture_victim
from test_nmnist_measured import LabeledDataset
from test_nmnist_selected_model import SelectedModelTests


class OptionalTests(unittest.TestCase):
    def setup_models(self):
        victim = fixture_victim()
        meter = run.heads.WorkloadMeter(victim)
        x = run.torch.ones(1, 4, 2, 4, 4)
        state = run.heads.extract_state(victim, meter, x)
        base = run.heads.PlanHeads(TinySelector(state["glob"].shape[1]+3, hidden=2,
                                              n_deep=state["deep"].shape[1], wide_time=True)).eval()
        actor = run.OptionalHeads(base).eval()
        return victim, meter, x, state, base, actor

    def test_initial_policy_exactly_preserves_actor_and_noop_has_no_backward(self):
        victim, meter, x, state, base, actor = self.setup_models()
        a = argparse.Namespace(steps=2, max_dt=1)
        k, context = run.core.schedule(x, .3, 0, a.steps)
        inputs = (x, state["stem"], run.core.conditioned_glob(state["glob"], context), state["deep"])
        q, r = base(*inputs)
        output = actor(*inputs)
        self.assertTrue(run.torch.equal(q, output[0]))
        self.assertTrue(run.torch.equal(r, output[1]))
        action, choice = run.plan(x[0], output[0][0], output[1][0], output[2][0], k, 1)
        self.assertEqual(choice, 4)
        reference = run.heads.actor_plan(x[0], q[0], r[0], k, 1)
        self.assertTrue(all(run.torch.equal(a, b) for a, b in zip(action, reference)))
        params = [p.detach().clone() for p in victim.parameters()]
        with patch("torch.autograd.grad", side_effect=AssertionError("deployment may not query input gradients")):
            old = run.heads.attack(a, victim, meter, base, x, 0, 0, .3)
            new = run.attack(a, victim, meter, actor, x, 0, 0, .3)
            for key in ("spikes_adv", "synops_adv", "rho_eff", "adv_ok"):
                self.assertEqual(new[key], old[key])
            with run.torch.no_grad():
                actor.amount_head.bias.fill_(0.)
                actor.amount_head.bias[0] = 2.
            noop = run.attack(a, victim, meter, actor, x, 0, 0, .3)
            self.assertEqual(noop["selected_moves"], 0)
            self.assertEqual(noop["noop_steps"], 2)
            self.assertEqual(noop["spike_ratio"], 1.)
            self.assertEqual(noop["synops_ratio"], 1.)
            self.assertEqual(noop["selector_forwards"], 2)
            self.assertEqual(noop["victim_backward"], 0)
        for p, previous in zip(victim.parameters(), params):
            self.assertTrue(run.torch.equal(p, previous))
            self.assertIsNone(p.grad)

    def test_verified_plans_and_noop_direct_supervision(self):
        victim, meter, x, state, base, actor = self.setup_models()
        a = argparse.Namespace(steps=2, max_dt=1)
        k, context = run.core.schedule(x, .3, 0, a.steps)
        gradient = run.core.teacher_gradient(victim, meter, x, "synops")
        q, r = base(x, state["stem"], run.core.conditioned_glob(state["glob"], context), state["deep"])
        label = run.verified_label(a, victim, meter, x, gradient, q, r, k)
        before, after = label["teacher_measurement"]["before"], label["teacher_measurement"]["after"]
        for key in ("spikes", "synops"):
            self.assertGreaterEqual(after[key], before[key])
        self.assertLessEqual(int(label["plan"][2].sum()), run.quota(k, label["action_class"]))
        # All-negative source labels must train source scores, unlike the old loss.
        empty = run.torch.empty(0, dtype=run.torch.long)
        record = {"x": x[0].long(), "action_class": 0, "plan": (empty, empty, empty)}
        destination = run.torch.randn_like(x, requires_grad=True)
        source = run.torch.zeros_like(x, requires_grad=True)
        amount = run.torch.zeros(1, 5, requires_grad=True)
        loss, _ = run.decision_loss((destination, source, amount), record, a)
        loss.backward()
        self.assertTrue(bool(run.torch.isfinite(loss)))
        self.assertGreater(float(source.grad.abs().sum()), 0.)
        self.assertGreater(float(amount.grad.abs().sum()), 0.)

    def test_train_only_dagger_resume_and_original_artifacts_preserved(self):
        helper = SelectedModelTests()
        with tempfile.TemporaryDirectory() as tmp, helper.mocked():
            root = Path(tmp)
            cli = helper.establish(root)
            prepared = run.parent.prepare(cli)
            run.parent.fit(prepared)
            baseline = root / "measured"
            protected = {p: run.core.sha(p) for p in baseline.rglob("*") if p.is_file()}
            argv = ["pilot_optional_moves.py", "--experiment_root", str(baseline), "--model", "resnet",
                    "--reference_capacity", cli.reference_capacity, "--reference_heads", cli.reference_heads,
                    "--n_oracle_images", "1", "--n_old_visited_images", "1", "--n_new_visited_images", "1",
                    "--base_epochs", "1", "--dagger_epochs", "1", "--log_every", "2"]
            dataset_requests = []

            def train_data(a, train):
                dataset_requests.append(train)
                if not train:
                    raise AssertionError("pilot must not access test data")
                return LabeledDataset()

            original_save = run.core.atomic_save

            def interrupt(path, value):
                original_save(path, value)
                if Path(path).parent.name == "new_visited":
                    raise InterruptedError("fixture interruption after saved on-policy prefix")

            gradient = run.core.teacher_gradient
            with patch.object(run.core, "make_dataset", side_effect=train_data), patch("sys.argv", argv):
                with patch.object(run.core, "atomic_save", side_effect=interrupt), \
                        patch.object(run.core, "teacher_gradient", wraps=gradient) as observed:
                    with self.assertRaises(InterruptedError):
                        run.main()
                    self.assertEqual(observed.call_count, 1)
                pilot = baseline / "optional_moves_pilot_v1/resnet"
                cached = next((pilot / "new_visited").glob("*.pt"))
                saved_digest = run.core.sha(cached)
                with patch.object(run.core, "teacher_gradient", wraps=gradient) as observed:
                    run.main()
                    self.assertEqual(observed.call_count, 1)
                self.assertEqual(run.core.sha(cached), saved_digest)
                done = run.nm.read_json(pilot / "done.json")
                self.assertFalse(done["test_evaluated"])
                with (pilot / "teacher_labels.csv").open(encoding="utf-8-sig") as stream:
                    labels = list(csv.DictReader(stream))
                self.assertEqual(len(labels), 6)
                self.assertEqual(sum(int(r["teacher_backward"]) for r in labels), 2)
                self.assertTrue(all(float(r["delta_spikes"]) >= 0 and float(r["delta_synops"]) >= 0 for r in labels))
                # Simulate interruption after final epoch save but before completion.
                (pilot / "done.json").unlink()
                (pilot / "teacher_labels.csv").unlink()
                with patch.object(run.core, "teacher_gradient", side_effect=AssertionError("completed labels must be reused")):
                    run.main()
                    run.main()
                with (pilot / "teacher_labels.csv").open(encoding="utf-8-sig") as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), 6)
                for path, digest in protected.items():
                    self.assertEqual(run.core.sha(path), digest)
                self.assertTrue(all(dataset_requests))
                self.assertFalse((baseline / "test_subset1000_seed2026").exists())


if __name__ == "__main__":
    unittest.main()
