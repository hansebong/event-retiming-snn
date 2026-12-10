"""Cap-control invariance checks with deterministic logic fixtures only."""

import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path

import torch

import check_vgg_source_cap as check
import run_aligned_dagger as core
from test_aligned_dagger import fixture_victim
from victim import WorkloadMeter


class SourceCapTests(unittest.TestCase):
    def test_same_teacher_loop_as_retime_for_both_caps(self):
        victim = fixture_victim()
        meter = WorkloadMeter(victim)
        x = torch.ones(1, 4, 2, 4, 4)
        a = argparse.Namespace(steps=2, max_dt=1, source_cap=0)
        original = [p.detach().clone() for p in victim.parameters()]
        for cap in (0, 1):
            adv, row, trace = check.teacher_attack(a, victim, meter, x, 0, 0, .2, cap)
            expected = core.rt.retime(x, .2, "greedy", steps=2,
                                     score_fn=lambda current: core.teacher_gradient(victim, meter, current, "synops"),
                                     max_per_voxel=cap, max_dt=1)
            self.assertTrue(torch.equal(adv, expected))
            self.assertEqual(len(trace), 2)
            self.assertEqual(a.source_cap, 0, "original training protocol must not mutate")
            self.assertEqual(row["rho_eff"], float(core.rt.rho_eff(x, expected)[0]))
        for parameter, before in zip(victim.parameters(), original):
            self.assertTrue(torch.equal(parameter, before))

    def test_cache_requires_exact_ids_and_budget_coverage(self):
        protocol = {"rho_values": [.1, .2], "source_cap": 0}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            core.atomic_json(folder / "run.json", {"models": {"vgg": {"protocol": protocol, "val_ids": [3]}}})
            row = {key: 1 for key in check.FIELDS}
            row.update({"idx": 3, "rho": .1, "model": "vgg", "policy": "teacher_synops"})
            core.write_csv(folder / "samples.csv", [row, {**row, "rho": .2}])
            cached = check.load_baseline(folder, "vgg", protocol, [3])
            self.assertEqual(set(cached), {(3, .1), (3, .2)})
            self.assertIsInstance(cached[(3, .1)]["idx"], int)
            with self.assertRaisesRegex(ValueError, "different protocol or validation IDs"):
                check.load_baseline(folder, "vgg", protocol, [4])
            core.write_csv(folder / "samples.csv", [row, row])
            with self.assertRaisesRegex(ValueError, "incomplete or duplicated"):
                check.load_baseline(folder, "vgg", protocol, [3])


if __name__ == "__main__":
    unittest.main()
