"""Controller logic fixtures only; these are not N-MNIST measurements."""
import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_nmnist_selected_model as run
from test_nmnist_measured import MeasuredTests, LabeledDataset
from test_nmnist_plan_heads import NmnistTests
from test_resnet_plan_heads import ResnetPlanHeadTests


class SelectedModelTests(unittest.TestCase):
    def profile(self, path, model):
        return MeasuredTests().profile(path, model)

    def victim(self, checkpoint, *args, **kwargs):
        victim = NmnistTests().victim()
        victim.net.arch_name = {v: k for k, v in run.nm.FOLDERS.items()}[Path(checkpoint).parent.name]
        return victim

    def establish(self, root):
        base, adopted = MeasuredTests().inputs(root)
        simple = root / "victims/simplenet/checkpoint_max.pth"
        simple.parent.mkdir()
        simple.write_bytes(b"fixture simple")
        for argv in (base, adopted):
            argv[argv.index("--models") + 1] = "resnet,vgg,simple"
        for argv, stage in ((base, "clean"), (adopted, "audit"), (adopted, "probe")):
            with patch("sys.argv", argv + ["--stage", stage]):
                (run.nm.main if stage == "clean" else run.bridge.main)()
        return argparse.Namespace(
            experiment_root=str(root / "measured"), model="resnet", stage="fit-evaluate",
            reference_capacity=str(root / "reference_capacity/vgg"),
            reference_heads=str(root / "reference_heads/vgg"), log_every=2)

    def mocked(self):
        from contextlib import ExitStack
        stack = ExitStack()
        stack.enter_context(patch.object(run.nm, "read_profile", side_effect=self.profile))
        stack.enter_context(patch.object(run.core, "check_common_args", side_effect=ResnetPlanHeadTests.common_args))
        stack.enter_context(patch.object(run.core, "make_dataset", return_value=LabeledDataset()))
        stack.enter_context(patch.object(run.nm.heads, "build_victim", side_effect=self.victim))
        stack.enter_context(patch.object(run.core, "build_victim", side_effect=self.victim))
        return stack

    def test_partial_capacity_resume_only_one_model_and_frozen_test(self):
        with tempfile.TemporaryDirectory() as tmp, self.mocked():
            root = Path(tmp)
            cli = self.establish(root)
            prepared = run.prepare(cli)
            experiment = root / "measured/experiment.json"
            original_digest = run.core.sha(experiment)
            original_save = run.core.atomic_save

            def interrupted(path, value):
                original_save(path, value)
                if Path(path).parent == root / "measured/capacity/resnet/oracle":
                    raise InterruptedError("fixture interruption after saved teacher prefix")

            with patch.object(run.core, "atomic_save", side_effect=interrupted):
                with self.assertRaises(InterruptedError):
                    run.fit(prepared)
            warm = root / "measured/warm/resnet"
            protected = {p: run.core.sha(p) for p in warm.rglob("*") if p.is_file()}
            partial = list((root / "measured/capacity/resnet/oracle").glob("*.pt"))
            self.assertEqual(len(partial), 1)
            prefix_digest = run.core.sha(partial[0])
            gradient = run.core.teacher_gradient
            with patch.object(run.core, "teacher_gradient", wraps=gradient) as teacher:
                run.fit(run.prepare(cli))
            self.assertEqual(teacher.call_count, 5)  # remaining five fixture states
            for path, digest in protected.items():
                self.assertEqual(run.core.sha(path), digest)
            self.assertEqual(run.core.sha(partial[0]), prefix_digest)
            for model in ("vgg", "simple"):
                for phase in ("warm", "capacity", "heads"):
                    self.assertFalse((root / "measured" / phase / model).exists())
            self.assertFalse((root / "measured/fit_done.json").exists())
            self.assertEqual(run.core.sha(experiment), original_digest)
            best = root / "measured/heads/resnet/best.pt"
            best_digest = run.core.sha(best)
            with patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no recollection")):
                run.fit(run.prepare(cli))
            self.assertEqual(run.core.sha(best), best_digest)

            attack = run.nm.heads.attack

            def stop_test(*args, **kwargs):
                if args[6] == 3:
                    raise InterruptedError("fixture test interruption")
                return attack(*args, **kwargs)

            with patch("torch.autograd.grad", side_effect=AssertionError("no victim backward at test")):
                with patch.object(run.nm.heads, "attack", side_effect=stop_test):
                    with self.assertRaises(InterruptedError):
                        run.evaluate(run.prepare(cli))
                run.evaluate(run.prepare(cli))
            out = root / "measured/test_resnet"
            self.assertTrue((out / "done.json").is_file())
            self.assertFalse((root / "measured/test").exists())
            rows, completed = run.nm.frozen.load_prefix(out / "resnet/samples.csv", [.1, .2, .3], 2, 6)
            self.assertEqual(completed, 6)
            self.assertEqual(len(rows), 18)
            self.assertTrue(all(r["victim_backward"] == 0 and r["selector_forwards"] == 2 for r in rows))
            self.assertEqual(run.core.sha(experiment), original_digest)

    def test_changed_baseline_still_blocks_selected_fit(self):
        with tempfile.TemporaryDirectory() as tmp, self.mocked():
            root = Path(tmp)
            cli = self.establish(root)
            path = root / "measured/clean/resnet/result.json"
            value = run.nm.read_json(path)
            value["reproduced"] = True
            run.core.atomic_json(path, value)
            with self.assertRaisesRegex(ValueError, "adopted clean result changed"):
                run.prepare(cli)


if __name__ == "__main__":
    unittest.main()
