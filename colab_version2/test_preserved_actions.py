"""Synthetic regression tests for the action-preservation loss and runner."""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train_preserved_actions as run
from selector import TinySelector
from test_aligned_dagger import fixture_victim
from test_nmnist_selected_model import SelectedModelTests


class PreservedActionTests(unittest.TestCase):
    def test_exact_guide_action_has_zero_loss_and_zero_gradient_unlike_old_loss(self):
        victim = fixture_victim()
        meter = run.heads.WorkloadMeter(victim)
        x = run.torch.ones(1, 4, 2, 4, 4)
        state = run.heads.extract_state(victim, meter, x)
        actor = run.heads.PlanHeads(TinySelector(state["glob"].shape[1]+3, hidden=2,
                                               n_deep=state["deep"].shape[1], wide_time=True)).eval()
        a = argparse.Namespace(device="cpu", max_dt=1, steps=4)
        k, context = run.core.schedule(x, .3, 0, 4)
        record = {"x": x[0].long(), "stem": state["stem"][0], "glob": state["glob"][0],
                  "deep": state["deep"][0], "context": run.torch.tensor(context), "k": k, "field": "guide_actor"}
        q, r = actor(*run.fit.inputs(record, "cpu"))
        record["plan"] = run.heads.actor_plan(x[0], q[0], r[0], k, 1)
        record["target"] = run.fit.teacher.normalize_target(q.detach(), x)[0]
        entry = {"record": record, "reference_q": q.detach().clone(), "reference_r": r.detach().clone()}
        old, _ = run.fit.decision_loss((q, r), record, a, .1)
        self.assertGreater(float(old), 0.)
        loss, stats = run.action_loss((q, r), entry, a)
        self.assertEqual(float(loss), 0.)
        self.assertEqual(stats["move_overlap"], 1.)
        loss.backward()
        self.assertTrue(all(p.grad is None or float(p.grad.abs().sum()) == 0. for p in actor.parameters()))

    def test_source_ranking_corrects_wrong_selected_source_with_fixed_capacity(self):
        # Direct score fixture: teacher moves from time 0, while the student
        # overselects time 1. No normalized-field regression is involved.
        x = run.torch.ones(1, 3, 1, 1, 1)
        q = run.torch.tensor([0., 0., 2.]).reshape_as(x).requires_grad_(True)
        residual = run.torch.tensor([0., 3., 0.]).reshape_as(x).requires_grad_(True)
        record = {"x": x[0].long(), "k": 1, "field": "batch_corrected",
                  "plan": (run.torch.tensor([0]), run.torch.tensor([2]), run.torch.tensor([1]))}
        entry = {"record": record, "reference_q": q.detach().clone(), "reference_r": residual.detach().clone()}
        loss, stats = run.action_loss((q, residual), entry, argparse.Namespace(max_dt=2), retention_weight=0.)
        self.assertGreater(stats["source_ranking_loss"], 0.)
        self.assertEqual(stats["destination_ranking_loss"], 0.)
        loss.backward()
        self.assertLess(float(residual.grad.flatten()[0]), 0.)
        self.assertGreater(float(residual.grad.flatten()[1]), 0.)

    def test_saved_label_fit_preserves_files_skips_unhelpful_dagger_and_resumes(self):
        helper = SelectedModelTests()
        with tempfile.TemporaryDirectory() as tmp, helper.mocked():
            root = Path(tmp)
            cli = helper.establish(root)
            cli.model = "vgg"
            run.parent.fit(run.parent.prepare(cli))
            common = ["--experiment_root", str(root / "measured"), "--model", "vgg",
                      "--reference_capacity", cli.reference_capacity, "--reference_heads", cli.reference_heads]
            small = ["--n_teacher_images", "1", "--n_dagger_images", "1", "--base_epochs", "1", "--dagger_epochs", "1"]
            with patch("sys.argv", ["train_fullquota_dagger.py", *common, *small]):
                run.fit.main()
            with patch("sys.argv", ["train_batch_corrected_dagger.py", *common, *small]), \
                    patch.object(run.repair, "has_training_gain", return_value=True):
                run.repair.main()
            source = root / "measured"
            protected = {p: run.core.sha(p) for p in source.rglob("*") if p.is_file()}
            # Hold the validation score fixed to exercise the no-improvement
            # branch without claiming anything about this synthetic network.
            argv = ["train_preserved_actions.py", *common, "--base_epochs", "1", "--dagger_epochs", "1"]
            with patch("sys.argv", argv), patch.object(run.core, "validation_score", return_value=(1., 0.)), \
                    patch.object(run.repair.Oracle, "joint_field", side_effect=AssertionError("reuse existing teacher labels")):
                run.main()
                out = source / "preserved_actions_v1/vgg"
                done = run.nm.read_json(out / "done.json")
                self.assertEqual(done["last_epoch"], 1)
                self.assertFalse(done["fresh_dagger_collected"])
                self.assertTrue((out / "imitation.csv").is_file())
                with patch.object(run.heads, "build_victim", side_effect=AssertionError("completed run cached")):
                    run.main()
            # Transfer the saved artifacts to a different runtime and measure
            # epoch zero there as part of a separate validation run.
            measure = run.heads.evaluate
            with patch.object(run.torch, "__version__", "changed-torch"), \
                    patch.object(run.torch.backends.cudnn, "version", return_value=91900), \
                    patch.object(run.heads, "evaluate", wraps=measure) as evaluate, \
                    patch.object(run.core, "validation_score", return_value=(1., 0.)):
                with patch("sys.argv", argv):
                    with self.assertRaisesRegex(ValueError, "current protocol differs"):
                        run.main()
                with patch("sys.argv", argv + ["--allow_runtime_change"]):
                    run.main()
                self.assertEqual(evaluate.call_count, 2)
                transferred = source / "preserved_actions_runtime_v1/vgg"
                environment = run.nm.read_json(transferred / "identity.json")["execution_environment"]
                self.assertNotEqual(environment["source"]["torch_version"], "changed-torch")
                self.assertEqual(environment["current"]["torch_version"], "changed-torch")
                self.assertEqual(environment["current"]["cudnn_version"], 91900)
                self.assertTrue((transferred / "selected_validation.csv").is_file())
            for path, checksum in protected.items():
                self.assertEqual(run.core.sha(path), checksum)
            # Exercise the fresh DAgger gate and interrupted collection, using
            # synthetic monotonically increasing scores solely for control flow.
            argv += ["--out_root", str(source / "synthetic_fresh_gate")]
            atomic = run.core.atomic_save

            def interrupt(path, value):
                atomic(path, value)
                if Path(path).parent.name == "fresh_visited":
                    raise InterruptedError("synthetic interruption after new visited image")

            with patch("sys.argv", argv), patch.object(run.core, "validation_score", side_effect=[(1., 0.), (2., 0.)]):
                with patch.object(run.core, "atomic_save", side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        run.main()
            with patch("sys.argv", argv), patch.object(run.core, "validation_score", return_value=(3., 0.)), \
                    patch.object(run.repair.Oracle, "joint_field", side_effect=AssertionError("reuse new visited image")):
                run.main()
            done = run.nm.read_json(source / "synthetic_fresh_gate/vgg/done.json")
            self.assertTrue(done["fresh_dagger_collected"])
            self.assertEqual(done["last_epoch"], 2)
            self.assertFalse(done["test_evaluated"])


if __name__ == "__main__":
    unittest.main()
