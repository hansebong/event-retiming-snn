"""Measured-baseline continuation integrity on logic fixtures only."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import continue_nmnist_measured as run
from test_nmnist_plan_heads import NmnistTests, Dataset
from test_resnet_plan_heads import ResnetPlanHeadTests


class LabeledDataset(Dataset):
    labels = [0] * 6


class MeasuredTests(unittest.TestCase):
    def inputs(self, root):
        baseline_argv = NmnistTests().inputs(root)
        args = list(baseline_argv)
        args[0] = "continue_nmnist_measured.py"
        args[args.index("--out_root") + 1] = str(root / "measured")
        args.extend(("--baseline_root", str(root / "nm"), "--audit_per_class", "2"))
        return baseline_argv, args

    def profile(self, checkpoint, model):
        profile = NmnistTests().profile(checkpoint, model)
        profile["recorded_accuracy"] = 5 / 6
        return profile

    def test_false_preserved_audit_probe_fit_and_evaluate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_args, argv = self.inputs(root)
            with patch.object(run.original, "read_profile", side_effect=self.profile), \
                    patch.object(run.core, "check_common_args", side_effect=ResnetPlanHeadTests.common_args), \
                    patch.object(run.core, "make_dataset", return_value=LabeledDataset()), \
                    patch.object(run.heads, "build_victim", side_effect=NmnistTests().victim), \
                    patch.object(run.core, "build_victim", side_effect=NmnistTests().victim):
                with patch("sys.argv", base_args + ["--stage", "clean"]):
                    run.original.main()
                source = root / "nm/clean/resnet/result.json"
                digest = run.core.sha(source)
                self.assertFalse(run.original.read_json(source)["reproduced"])
                with patch("sys.argv", argv + ["--stage", "audit"]), \
                        patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no teacher at audit")):
                    run.main()
                target = root / "measured/clean/resnet/result.json"
                self.assertEqual(run.core.sha(target), digest)
                self.assertFalse(run.original.read_json(target)["reproduced"])
                adoption = run.original.read_json(root / "measured/baseline_adoption.json")
                self.assertFalse(adoption["exact_reproduction_certified"])
                self.assertEqual(adoption["audit"][0]["n_audited"], 2)
                # Completed audit can be reopened without evaluating or relabeling.
                with patch("sys.argv", argv + ["--stage", "audit"]), \
                        patch.object(run.heads, "build_victim", side_effect=AssertionError("cached audit")):
                    run.main()
                with patch("sys.argv", argv + ["--stage", "probe"]):
                    run.main()
                with patch("sys.argv", argv + ["--stage", "fit"]):
                    run.main()
                protocol = run.original.read_json(root / "measured/capacity/resnet/protocol.json")
                self.assertIn("measured_baseline_continuation", protocol)
                self.assertFalse(protocol["measured_baseline_continuation"]["baselines"][0]["result"]["reproduced"])
                with patch("sys.argv", argv + ["--stage", "evaluate"]), \
                        patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no teacher at test")), \
                        patch("torch.autograd.grad", side_effect=AssertionError("no backward at test")):
                    run.main()
                self.assertEqual(run.core.sha(source), digest)
                self.assertEqual(run.core.sha(target), digest)
                # Rewriting a reproduction flag cannot silently unlock continuation.
                changed = run.original.read_json(target)
                changed["reproduced"] = True
                run.core.atomic_json(target, changed)
                with patch("sys.argv", argv + ["--stage", "probe"]):
                    with self.assertRaisesRegex(ValueError, "adopted clean result changed"):
                        run.main()

    def test_prediction_mismatch_blocks_adoption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_args, argv = self.inputs(root)
            with patch.object(run.original, "read_profile", side_effect=self.profile), \
                    patch.object(run.core, "check_common_args", side_effect=ResnetPlanHeadTests.common_args), \
                    patch.object(run.core, "make_dataset", return_value=LabeledDataset()), \
                    patch.object(run.heads, "build_victim", side_effect=NmnistTests().victim):
                with patch("sys.argv", base_args + ["--stage", "clean"]):
                    run.original.main()
                victim = NmnistTests().victim()
                victim.net.net[-1].weight.mul_(-1)
                with patch("sys.argv", argv + ["--stage", "audit"]), \
                        patch.object(run.heads, "build_victim", return_value=victim):
                    with self.assertRaisesRegex(ValueError, "baseline audit disagrees"):
                        run.main()
                self.assertFalse((root / "measured/baseline_adoption.json").exists())


if __name__ == "__main__":
    unittest.main()
