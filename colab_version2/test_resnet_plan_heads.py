"""ResNet adapter lifecycle tests on logic fixtures, not attack measurements."""

import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import run_resnet_plan_heads as run
from selector import TinySelector
from test_aligned_dagger import FixtureDataset, fixture_victim
from victim import WorkloadMeter, extract_state


class ResnetPlanHeadTests(unittest.TestCase):
    def create_reference(self, root):
        core = run.core
        victim = fixture_victim()
        state = extract_state(victim, WorkloadMeter(victim), FixtureDataset()[0][0].unsqueeze(0))
        model = TinySelector(state["glob"].shape[1] + 3, hidden=2,
                             n_deep=state["deep"].shape[1], wide_time=True).eval()
        victim_root = root / "victims"
        for folder in ("spiking_vggsnn", "spiking_resnet18"):
            path = victim_root / folder / "checkpoint_max.pth"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"fixture " + folder.encode())
        checkpoint = victim_root / "spiking_resnet18" / "checkpoint_max.pth"
        a = argparse.Namespace(dataset="DVS128Gesture", T=4, seed=2026,
                               rho_values=[.1, .2, .3], steps=2, max_dt=1,
                               source_cap=0, objective="synops", n_collect=2,
                               n_dagger=1, n_val=1, epochs=1, val_every=1,
                               batch_size=1, hidden=2, lr=.002, mse_weight=.1)
        permutation = torch.randperm(len(FixtureDataset()), generator=torch.Generator().manual_seed(a.seed)).tolist()
        split = {"dataset_length": len(FixtureDataset()), "val_ids": permutation[:1],
                 "train_ids": permutation[1:3], "dagger_ids": permutation[1:2]}
        warm = root / "reference_warm" / "vgg"
        (warm / "dagger").mkdir(parents=True)
        warm_protocol = core.protocol_for(a, victim_root / "spiking_vggsnn" / "checkpoint_max.pth")
        core.atomic_json(warm / "protocol.json", warm_protocol)
        core.atomic_json(warm / "split.json", split)
        core.save_student(warm / "dagger" / "best.pt", model, warm_protocol, 1, 1.)
        capacity = root / "reference_capacity" / "vgg"
        (capacity / "dagger").mkdir(parents=True)
        capacity_protocol = {
            **warm_protocol,
            "version": run.capacity_driver.VERSION,
            "planner_policy": "minimum_feasible_source_cap",
            "planner_sha256": core.sha(run.heads.capacity.__file__),
            "driver_sha256": core.sha(run.capacity_driver.__file__),
            "warm_start": {"path": str((warm / "dagger" / "best.pt").absolute()),
                           "sha256": core.sha(warm / "dagger" / "best.pt"),
                           "split_sha256": core.sha(warm / "split.json"),
                           "source_protocol_version": warm_protocol["version"]},
        }
        core.atomic_json(capacity / "protocol.json", capacity_protocol)
        core.atomic_json(capacity / "split.json", split)
        core.save_student(capacity / "dagger" / "best.pt", model, capacity_protocol, 1, 1.)
        reference_heads = root / "reference_heads" / "vgg"
        reference_heads.mkdir(parents=True)
        identity = {
            "format": run.heads.VERSION, "input_protocol": capacity_protocol,
            "parent_sha256": core.sha(capacity / "dagger" / "best.pt"),
            "split_sha256": core.sha(capacity / "split.json"),
            "source_sha256": core.sha(run.heads.__file__),
            "epochs": 1, "lr": .0005, "mse_weight": .1, "teacher_queries": 0,
            "data": "fixed existing oracle and DAgger visited records; no new collection",
        }
        core.atomic_json(reference_heads / "identity.json", identity)
        run.heads.save_actor(reference_heads / "best.pt", run.heads.PlanHeads(model), identity, 1, 1.)
        clean = root / "clean.json"
        clean_data = {"checkpoint": str(checkpoint), "T": 4, "height": 4, "width": 4,
                      "n": 6, "correct": 6, "measured_clean_accuracy": 1., "checkpoint_recorded_accuracy": 1.}
        core.atomic_json(clean, clean_data)
        probe = root / "probe"
        probe.mkdir()
        probe_manifest = {"reference_protocol": capacity_protocol,
                          "checkpoint_sha256": core.sha(checkpoint), "val_ids": split["val_ids"], "alpha": 1.,
                          "clean_reproduction": clean_data, "parameter_training": False,
                          "deployed_attack": False, "victim_backward_per_image_rho": a.steps}
        core.atomic_json(probe / "run.json", probe_manifest)
        core.atomic_json(probe / "done.json", {"manifest": probe_manifest, "images": len(split["val_ids"])})
        return ["run_resnet_plan_heads.py", "--reference_capacity", str(capacity),
                "--reference_heads", str(reference_heads), "--checkpoint", str(checkpoint),
                "--clean_check", str(clean), "--probe_dir", str(probe),
                "--out_root", str(root / "output"), "--data_root", "fixture", "--device", "cpu",
                "--n_test", "6", "--log_every", "2"]

    @staticmethod
    def common_args(a):
        a.frame_hw, a.frame_hh, a.frame_split, a.frame_norm = 4, 4, "number", None
        a.ckpt_spec = {"T": 4, "height": 4, "width": 4, "acc": 1., "model_name": "spiking_resnet18"}

    def test_three_stage_fit_resume_and_frozen_zero_backward_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self.create_reference(root)
            original_registry = dict(run.core.MODEL_DIRS)
            protected = [Path(run.core.__file__), Path(run.capacity_driver.__file__), Path(run.heads.__file__),
                         *root.glob("reference_*/*/*.json"), *root.glob("reference_*/*/dagger/best.pt"),
                         *root.glob("reference_heads/*/best.pt"), *root.glob("victims/*/*.pth")]
            before_hashes = {path: run.core.sha(path) for path in protected}
            dataset_requests, built_victims = [], []

            def build(*args, **kwargs):
                victim = fixture_victim()
                victim.net.arch_name = "resnet"
                built_victims.append((victim, [p.detach().clone() for p in victim.parameters()]))
                return victim

            def dataset(_args, train):
                dataset_requests.append(train)
                return FixtureDataset()

            with patch.object(run.core, "check_common_args", side_effect=self.common_args), \
                    patch.object(run.core, "build_victim", side_effect=build), \
                    patch.object(run.heads, "build_victim", side_effect=build), \
                    patch.object(run.core, "make_dataset", side_effect=dataset):
                gradient = run.core.teacher_gradient
                with patch("sys.argv", argv), patch.object(run.core, "teacher_gradient", wraps=gradient) as observed:
                    run.main()
                self.assertEqual(observed.call_count, 2 * (2 + 1) * 2)
                self.assertTrue(dataset_requests)
                self.assertTrue(all(dataset_requests), "fit must not inspect the test split")
                self.assertEqual(run.core.MODEL_DIRS, original_registry)
                for phase in ("warm", "capacity", "heads"):
                    artifact = root / "output" / phase / "resnet"
                    if phase != "heads":
                        artifact = artifact / "dagger"
                    self.assertTrue((artifact / "done.json").is_file())
                warm_protocol = json.loads((root / "output/warm/resnet/protocol.json").read_text())
                capacity_protocol = json.loads((root / "output/capacity/resnet/protocol.json").read_text())
                for protocol in (warm_protocol, capacity_protocol):
                    self.assertEqual(protocol["resnet_adapter_sha256"], run.core.sha(run.__file__))
                warm_path = root / "output/warm/resnet/dagger/best.pt"
                self.assertEqual(Path(capacity_protocol["warm_start"]["path"]), warm_path)
                self.assertEqual(capacity_protocol["warm_start"]["sha256"], run.core.sha(warm_path))
                head_path = root / "output/heads/resnet/best.pt"
                head_blob = torch.load(head_path, map_location="cpu", weights_only=False)
                self.assertEqual(head_blob["identity"]["input_protocol"], capacity_protocol)
                self.assertTrue(any(key.startswith("source_head.") for key in head_blob["state_dict"]))
                selected_hash = run.core.sha(head_path)
                # A repeated fit uses all completed artifacts without new teacher queries.
                with patch("sys.argv", argv), patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no recollection")):
                    run.main()
                self.assertEqual(run.core.sha(head_path), selected_hash)
                self.assertEqual(run.core.MODEL_DIRS, original_registry)
                dataset_requests.clear()
                attack = run.heads.attack

                def interrupted(*args, **kwargs):
                    if args[6] == 3:
                        raise RuntimeError("simulated interruption")
                    return attack(*args, **kwargs)

                eval_argv = argv + ["--stage", "evaluate"]
                with patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no teacher at test")), \
                        patch("torch.autograd.grad", side_effect=AssertionError("no victim backward")):
                    with patch("sys.argv", eval_argv), patch.object(run.heads, "attack", side_effect=interrupted):
                        with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                            run.main()
                    self.assertEqual(run.core.MODEL_DIRS, original_registry)
                    with patch("sys.argv", eval_argv), patch.object(run.heads, "attack", wraps=attack) as evaluated:
                        run.main()
                        self.assertEqual(evaluated.call_count, 12)
                    with patch("sys.argv", eval_argv), \
                            patch.object(run.heads, "attack", side_effect=AssertionError("already complete")):
                        run.main()
                self.assertTrue(dataset_requests)
                self.assertFalse(any(dataset_requests), "evaluation must only request test data")
            self.assertEqual(run.core.MODEL_DIRS, original_registry)
            self.assertEqual(run.core.sha(head_path), selected_hash)
            with (root / "output/test/resnet/summary.csv").open(encoding="utf-8-sig", newline="") as stream:
                summary = list(csv.DictReader(stream))
            self.assertEqual(len(summary), 3)
            self.assertTrue(all(int(row["n"]) == 6 and int(row["victim_backward"]) == 0
                                and int(row["selector_forwards"]) == 2 for row in summary))
            for path, digest in before_hashes.items():
                self.assertEqual(run.core.sha(path), digest)
            for victim, weights in built_victims:
                for parameter, old in zip(victim.parameters(), weights):
                    self.assertTrue(torch.equal(parameter, old))
                    self.assertIsNone(parameter.grad)

    def test_probe_checkpoint_mismatch_fails_before_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = self.create_reference(root)
            (root / "victims/spiking_resnet18/checkpoint_max.pth").write_bytes(b"changed checkpoint")
            with patch("sys.argv", argv), \
                    patch.object(run.core, "check_common_args", side_effect=self.common_args), \
                    patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no teacher")):
                with self.assertRaises(ValueError):
                    run.main()


if __name__ == "__main__":
    unittest.main()
