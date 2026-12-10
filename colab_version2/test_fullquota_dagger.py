"""Synthetic logic checks, not experimental data or performance estimates."""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import train_fullquota_dagger as run
from selector import TinySelector
from test_aligned_dagger import fixture_victim
from test_nmnist_measured import LabeledDataset
from test_nmnist_selected_model import SelectedModelTests


class FullQuotaDaggerTests(unittest.TestCase):
    def test_same_recipe_handles_all_three_saved_model_profiles(self):
        helper = SelectedModelTests()
        with tempfile.TemporaryDirectory() as tmp, helper.mocked():
            root = Path(tmp)
            cli = helper.establish(root)
            recipes = []
            for model in ("resnet", "vgg", "simple"):
                cli.model = model
                run.parent.fit(run.parent.prepare(cli))
                argv = ["train_fullquota_dagger.py", "--experiment_root", str(root / "measured"),
                        "--model", model, "--reference_capacity", cli.reference_capacity,
                        "--reference_heads", cli.reference_heads, "--n_teacher_images", "1",
                        "--n_dagger_images", "1", "--base_epochs", "1", "--dagger_epochs", "1"]
                with patch("sys.argv", argv):
                    run.main()
                out = root / "measured/fullquota_dagger_pilot_v1" / model
                done = run.nm.read_json(out / "done.json")
                self.assertFalse(done["test_evaluated"])
                identity = done["identity"]
                recipes.append({key: identity[key] for key in ("teacher", "selection", "student_runtime",
                                                               "lr", "mse_weight", "base_epochs", "dagger_epochs")})
                loaded = run.heads.load_actor(out / "best.pt", "cpu", identity)
                self.assertIsInstance(loaded, run.heads.PlanHeads)
            self.assertEqual(recipes[0], recipes[1])
            self.assertEqual(recipes[1], recipes[2])

    def test_teacher_parity_suffix_quotas_and_direct_loss_uses_stored_actions(self):
        victim = fixture_victim()
        meter = run.heads.WorkloadMeter(victim)
        a = argparse.Namespace(steps=4, max_dt=1)
        x = run.torch.randint(1, 4, (1, 4, 2, 4, 4),
                             generator=run.torch.Generator().manual_seed(21)).float()
        original = [p.detach().clone() for p in victim.parameters()]
        rows, trace = run.teacher.search(a, victim, meter, x, 1, 0, .3)
        oracle = run.teacher.Oracle(victim, meter)
        chosen, anchor = run.search_remaining(a, oracle, x, x, .3)
        self.assertEqual(oracle.forwards, rows[1]["offline_search_forwards"])
        self.assertEqual(oracle.backward, rows[1]["offline_search_backward"])
        self.assertEqual(chosen["actual"]["spikes"], rows[1]["spikes_adv"])
        self.assertEqual(chosen["actual"]["synops"], rows[1]["synops_adv"])
        self.assertEqual([a["field"] for a in chosen["path"]],
                         [t["field"] for t in trace if t["policy"] == "fullquota_teacher"])
        self.assertTrue(run.teacher.no_worse(chosen, anchor))
        for step in range(a.steps):
            current = chosen["path"][step]["x"]
            result, _ = run.search_remaining(a, oracle, x, current, .3, step)
            expected = sum(run.core.schedule(x, .3, s, a.steps)[0] for s in range(step, a.steps))
            self.assertEqual(sum(int(t["plan"][2].sum()) for t in result["path"]), expected)
            self.assertEqual(result["path"][0]["step"], step)
        action = chosen["path"][0]
        state = run.heads.extract_state(victim, meter, action["x"])
        record = run.state_record(action, state, 1, 0, .3, "teacher_path")
        actor = run.heads.PlanHeads(TinySelector(state["glob"].shape[1]+3, hidden=2,
                                               n_deep=state["deep"].shape[1], wide_time=True))
        with patch.object(run.core.rt, "plan_greedy", side_effect=AssertionError("stored action must not be regenerated")):
            loss, stats = run.decision_loss(actor(*run.inputs(record, "cpu")), record, a, .1)
            loss.backward()
        self.assertTrue(bool(run.torch.isfinite(loss)))
        self.assertTrue(all(run.torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None))
        self.assertIn("move_overlap", stats)
        self.assertGreater(float(actor.source_head.weight.grad.abs().sum()), 0.)
        for p, old in zip(victim.parameters(), original):
            self.assertTrue(run.torch.equal(p, old))
            self.assertIsNone(p.grad)

    def test_train_only_dagger_resume_loader_compatibility_and_unchanged_deployment_cost(self):
        helper = SelectedModelTests()
        with tempfile.TemporaryDirectory() as tmp, helper.mocked():
            root = Path(tmp)
            cli = helper.establish(root)
            run.parent.fit(run.parent.prepare(cli))
            source = root / "measured"
            protected = {p: run.core.sha(p) for p in source.rglob("*") if p.is_file()}
            argv = ["train_fullquota_dagger.py", "--experiment_root", str(source), "--model", "resnet",
                    "--reference_capacity", cli.reference_capacity, "--reference_heads", cli.reference_heads,
                    "--n_teacher_images", "1", "--n_dagger_images", "1",
                    "--base_epochs", "1", "--dagger_epochs", "1"]
            original_save = run.core.atomic_save

            def interrupted(path, blob):
                original_save(path, blob)
                if Path(path).parent.name == "student_visited":
                    raise InterruptedError("synthetic interruption after committed visited image")

            def train_only(a, train):
                self.assertTrue(train)
                return LabeledDataset()

            gradient = run.core.teacher_gradient
            with patch("sys.argv", argv), patch.object(run.core, "make_dataset", side_effect=train_only):
                with patch.object(run.core, "atomic_save", side_effect=interrupted):
                    with self.assertRaises(InterruptedError):
                        run.main()
                out = source / "fullquota_dagger_pilot_v1/resnet"
                visited_path = next((out / "student_visited").glob("*.pt"))
                checksum = run.core.sha(visited_path)
                with patch.object(run.core, "teacher_gradient", side_effect=AssertionError("saved labels must be reused")):
                    run.main()
                    run.main()
                self.assertEqual(run.core.sha(visited_path), checksum)
                done = run.nm.read_json(out / "done.json")
                self.assertFalse(done["test_evaluated"])
                identity = run.nm.read_json(out / "identity.json")
                actor = run.heads.load_actor(out / "best.pt", "cpu", identity)
                prepared = run.parent.prepare(cli)
                job = run.parent.selected_job(prepared)
                a = job["a"]
                old_actor = run.heads.load_actor(job["best"], "cpu", job["identity"])
                self.assertEqual(list(actor.state_dict()), list(old_actor.state_dict()))
                for path in (out / "teacher_paths").glob("*.pt"):
                    bundle = run.torch.load(path, map_location="cpu", weights_only=False)
                    self.assertNotIn(bundle["idx"], identity["val_ids"])
                bundle = run.torch.load(visited_path, map_location="cpu", weights_only=False)
                for left, right in zip(bundle["records"], bundle["records"][1:]):
                    self.assertEqual(left["student_after_sha256"], right["input_before_sha256"])
                victim = helper.victim(a.checkpoint)
                meter = run.heads.WorkloadMeter(victim)
                calls = {"victim": 0, "actor": 0}

                def vh(*_):
                    calls["victim"] += 1

                def ah(*_):
                    calls["actor"] += 1

                hv, ha = victim.register_forward_hook(vh), actor.register_forward_hook(ah)
                try:
                    x, label = LabeledDataset()[0]
                    with patch("torch.autograd.grad", side_effect=AssertionError("deployment has no victim backward")):
                        row = run.heads.attack(a, victim, meter, actor, x.unsqueeze(0).float(), label, 0, .3)
                finally:
                    hv.remove()
                    ha.remove()
                self.assertEqual(calls, {"victim": a.steps+1, "actor": a.steps})
                self.assertEqual(row["victim_backward"], 0)
                for path, fingerprint in protected.items():
                    self.assertEqual(run.core.sha(path), fingerprint)
                # Recover after the final epoch checkpoint was committed but the
                # completion report was lost, using cached labels only.
                (out / "done.json").unlink()
                with patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no recollection")):
                    run.main()
                self.assertTrue((out / "done.json").is_file())
                self.assertFalse((source / "test_subset1000_seed2026").exists())


if __name__ == "__main__":
    unittest.main()
