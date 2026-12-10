"""Sampling, resume and reuse tests on logic fixtures, not dataset performance."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import eval_nmnist_subset as run
from test_nmnist_selected_model import SelectedModelTests


class SubsetTests(unittest.TestCase):
    def test_proportional_sampling_is_fixed_unique_and_not_a_prefix(self):
        labels = [0] * 50 + [1] * 30 + [2] * 20
        ids, classes = run.select_ids(labels, 17, 2026)
        self.assertEqual(Counter(labels[i] for i in ids), {0: 9, 1: 5, 2: 3})
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(run.select_ids(labels, 17, 2026), (ids, classes))
        self.assertNotEqual(run.select_ids(labels, 17, 2027)[0], ids)
        self.assertNotEqual(set(ids), set(range(17)))
        self.assertEqual(set(run.select_ids(labels, 100, 2026)[0]), set(range(100)))
        with self.assertRaises(ValueError):
            run.select_ids(labels, 101, 2026)

    def test_reuse_frozen_prefix_resume_and_expand_without_training(self):
        helper = SelectedModelTests()
        with tempfile.TemporaryDirectory() as tmp, helper.mocked():
            root = Path(tmp)
            cli = helper.establish(root)
            prepared = run.parent.prepare(cli)
            run.parent.fit(prepared)
            attack = run.nm.heads.attack

            def stop_full(*args, **kwargs):
                if args[6] == 2:
                    raise InterruptedError("fixture full-test interruption")
                return attack(*args, **kwargs)

            with patch.object(run.nm.heads, "attack", side_effect=stop_full):
                with self.assertRaises(InterruptedError):
                    run.parent.evaluate(prepared)
            folder = root / "measured"
            source = folder / "test_resnet/resnet/samples.csv"
            protected = {p: run.core.sha(p) for p in [
                source, folder / "test_resnet/frozen.json", folder / "experiment.json",
                folder / "heads/resnet/best.pt", folder / "heads/resnet/identity.json"]}
            chosen, _ = run.select_ids([0] * 6, 3, 2026)
            first = chosen[0]
            original_save = run.core.atomic_json

            def stop_after_record(path, value):
                original_save(path, value)
                if Path(path).name == f"sample{first:05d}.json" and "test_image_cache_v1" in Path(path).parts:
                    raise InterruptedError("fixture interruption after cached complete rho group")

            with patch.object(run.core, "teacher_gradient", side_effect=AssertionError("no teacher")), \
                    patch("torch.autograd.grad", side_effect=AssertionError("no victim backward")):
                with patch.object(run.core, "atomic_json", side_effect=stop_after_record):
                    with self.assertRaises(InterruptedError):
                        run.evaluate(prepared, 3, 2026)
                cached_first = next((folder / "test_image_cache_v1").rglob(f"sample{first:05d}.json"))
                cached_digest = run.core.sha(cached_first)
                calls = []

                def observed(*args, **kwargs):
                    calls.append(args[6])
                    return attack(*args, **kwargs)

                with patch.object(run.nm.heads, "attack", side_effect=observed):
                    summary = run.evaluate(prepared, 3, 2026)
                self.assertNotIn(first, calls)
                self.assertEqual(len(calls), 3 * len(set(chosen) - {0, 1, first}))
                self.assertEqual(run.core.sha(cached_first), cached_digest)
                output = folder / "test_subset3_seed2026/resnet"
                self.assertTrue((output / "done.json").is_file())
                self.assertTrue(all(r["n"] == 3 and r["victim_backward"] == 0 and r["selector_forwards"] == 2 for r in summary))
                selected = run.nm.read_json(folder / "test_subsets/n3_seed2026.json")
                self.assertEqual(selected["ids"], chosen)
                calls.clear()
                with patch.object(run.nm.heads, "attack", side_effect=observed):
                    run.evaluate(prepared, 6, 2026)
                self.assertEqual(len(calls), 3 * len(set(range(6)) - set(chosen) - {0, 1}))
                self.assertGreater(len(calls), 0)
                self.assertTrue((folder / "test_subset6_seed2026/resnet/done.json").is_file())
                # A completed subset re-opened under the same protocol needs no queries.
                with patch.object(run.nm.heads, "build_victim", side_effect=AssertionError("all results already cached")):
                    again = run.evaluate(prepared, 3, 2026)
                self.assertEqual(again, summary)
                for p, fingerprint in protected.items():
                    self.assertEqual(run.core.sha(p), fingerprint)
                for model in ("vgg", "simple"):
                    self.assertFalse((folder / "heads" / model).exists())
            # Cached results must not hide a mismatched old actor manifest.
            frozen = folder / "test_resnet/frozen.json"
            meta = run.nm.read_json(frozen)
            meta["selected"]["best_sha256"] = "different fixture actor"
            run.core.atomic_json(frozen, meta)
            with self.assertRaisesRegex(ValueError, "actor/controller differs"):
                run.evaluate(prepared, 3, 2026)


if __name__ == "__main__":
    unittest.main()
