"""Synthetic saved-feature audit checks; no real attack measurements."""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import audit_batch_imitation as run
from selector import TinySelector
from test_aligned_dagger import fixture_victim
from test_nmnist_selected_model import SelectedModelTests


class BatchImitationTests(unittest.TestCase):
    def test_exact_stored_plan_scores_one_without_victim_or_gradients(self):
        victim = fixture_victim()
        meter = run.heads.WorkloadMeter(victim)
        x = run.torch.ones(1, 4, 2, 4, 4)
        state = run.heads.extract_state(victim, meter, x)
        actor = run.heads.PlanHeads(TinySelector(state["glob"].shape[1]+3, hidden=2,
                                               n_deep=state["deep"].shape[1], wide_time=True)).eval()
        a = argparse.Namespace(device="cpu", steps=4, max_dt=1)
        k, context = run.core.schedule(x, .3, 0, 4)
        record = {"x": x[0].long(), "stem": state["stem"][0], "glob": state["glob"][0],
                  "deep": state["deep"][0], "context": run.torch.tensor(context), "k": k}
        with run.torch.no_grad():
            q, residual = actor(*run.fit.inputs(record, "cpu"))
            record["plan"] = run.heads.actor_plan(x[0], q[0], residual[0], k, 1)
            record["target"] = run.fit.teacher.normalize_target(q, x)[0]
        with patch.object(run.heads, "build_victim", side_effect=AssertionError("no victim")), \
                patch("torch.autograd.grad", side_effect=AssertionError("no gradients")):
            stats = run.measure(actor, record, a, .1)
        self.assertEqual(stats["move_overlap"], 1.)
        self.assertEqual(stats["source_overlap"], 1.)
        self.assertEqual(stats["destination_accuracy_on_teacher_sources"], 1.)
        self.assertTrue(all(p.grad is None for p in actor.parameters()))

    def test_reads_only_saved_states_preserves_artifacts_and_completed_audit_reuses_results(self):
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
            with patch("sys.argv", ["audit_batch_imitation.py", *common]), \
                    patch.object(run.core, "make_dataset", side_effect=AssertionError("saved states only")), \
                    patch.object(run.heads, "build_victim", side_effect=AssertionError("zero victim queries")), \
                    patch.object(run.core, "build_victim", side_effect=AssertionError("zero victim queries")), \
                    patch("torch.autograd.grad", side_effect=AssertionError("no gradients")):
                run.main()
                with patch.object(run.heads, "load_actor", side_effect=AssertionError("completed audit cached")):
                    run.main()
            out = source / "batch_imitation_audit_v1/vgg"
            done = run.nm.read_json(out / "done.json")
            self.assertEqual(done["manifest"]["victim_forwards"], 0)
            self.assertEqual(done["manifest"]["optimization_steps"], 0)
            self.assertTrue((out / "by_field.csv").is_file())
            for path, checksum in protected.items():
                self.assertEqual(run.core.sha(path), checksum)


if __name__ == "__main__":
    unittest.main()
