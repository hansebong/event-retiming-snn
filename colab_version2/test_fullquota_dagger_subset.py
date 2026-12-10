"""Synthetic evaluator/reuse fixtures; no real dataset performance estimates."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import eval_fullquota_dagger_subset as run
from test_nmnist_selected_model import SelectedModelTests


class FullQuotaSubsetTests(unittest.TestCase):
    def test_frozen_new_actor_resume_and_exact_original_reuse(self):
        helper = SelectedModelTests()
        with tempfile.TemporaryDirectory() as tmp, helper.mocked():
            root = Path(tmp)
            cli = helper.establish(root)
            prepared = run.parent.prepare(cli)
            run.parent.fit(prepared)
            run.subset.evaluate(prepared, 3, 2026)
            argv = ["train_fullquota_dagger.py", "--experiment_root", str(root / "measured"),
                    "--model", "resnet", "--reference_capacity", cli.reference_capacity,
                    "--reference_heads", cli.reference_heads, "--n_teacher_images", "1", "--n_dagger_images", "1",
                    "--base_epochs", "1", "--dagger_epochs", "1"]
            with patch("sys.argv", argv):
                run.fit.main()
            folder = root / "measured/fullquota_dagger_pilot_v1/resnet"
            identity = run.nm.read_json(folder / "identity.json")
            original = run.parent.selected_job(prepared)
            original_blob = run.torch.load(original["best"], map_location="cpu", weights_only=False)
            original_state = {k: v.clone() for k, v in original_blob["state_dict"].items()}
            done = run.nm.read_json(folder / "done.json")

            def freeze(state, epoch):
                actor = run.heads.load_actor(original["best"], "cpu", original["identity"])
                run.core.atomic_save(folder / "best.pt", run.fit.actor_blob(identity, state, epoch, done["best_score"], actor))
                done.update(best_epoch=epoch, best_sha256=run.core.sha(folder / "best.pt"))
                run.core.atomic_json(folder / "done.json", done)

            # Make the synthetic test explicitly exercise the identical actor
            # case, independent of optimizer outcomes in this logic fixture.
            freeze(original_state, 0)
            protected = {p: run.core.sha(p) for p in (root / "measured").rglob("*") if p.is_file()}
            with patch("torch.autograd.grad", side_effect=AssertionError("no victim backward")), \
                    patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no teacher")), \
                    patch.object(run.heads, "build_victim", side_effect=AssertionError("equal actor should reuse")):
                result = run.evaluate(prepared, 3, 2026)
                again = run.evaluate(prepared, 3, 2026)
            self.assertEqual(result, again)
            out = root / "measured/fullquota_dagger_test_subset3_seed2026/resnet"
            completion = run.nm.read_json(out / "done.json")
            self.assertEqual(completion["execution"]["reused_new_cache_images"], 3)
            self.assertEqual(completion["execution"]["new_images"], 0)
            for p, checksum in protected.items():
                self.assertEqual(run.core.sha(p), checksum)
            # Use a separate output size, with its own existing fixed IDs, to
            # exercise a changed learned actor and interrupted image caching.
            run.subset.evaluate(prepared, 4, 2026)
            modified = {k: v.clone() for k, v in original_state.items()}
            key = next(k for k in modified if "source_head.bias" in k)
            modified[key] += .25
            freeze(modified, 1)
            self.assertFalse(run.pilot_job(prepared)[2])
            calls = []
            attack = run.heads.attack

            def observed(*args, **kwargs):
                calls.append(args[6])
                return attack(*args, **kwargs)

            original_save = run.core.atomic_json

            def interrupt(path, value):
                original_save(path, value)
                if Path(path).parent.name == "image_cache":
                    raise InterruptedError("synthetic interruption after complete image rho group")

            with patch("torch.autograd.grad", side_effect=AssertionError("no input backward")), \
                    patch.object(run.heads, "attack", side_effect=observed):
                with patch.object(run.core, "atomic_json", side_effect=interrupt):
                    with self.assertRaises(InterruptedError):
                        run.evaluate(prepared, 4, 2026)
                first = calls[0]
                self.assertEqual(len(calls), 3)
                calls.clear()
                result = run.evaluate(prepared, 4, 2026)
                self.assertNotIn(first, calls)
                self.assertEqual(len(calls), 9)
                self.assertTrue(all(r["n"] == 4 and r["victim_backward"] == 0 for r in result))
            # Existing frozen outputs reject a later actor replacement.
            freeze(original_state, 0)
            with self.assertRaisesRegex(ValueError, "frozen evaluation settings differ"):
                run.evaluate(prepared, 4, 2026)


if __name__ == "__main__":
    unittest.main()
