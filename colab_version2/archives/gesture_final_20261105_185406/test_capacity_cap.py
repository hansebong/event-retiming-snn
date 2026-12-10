"""Minimal-capacity rule and teacher-loop logic checks, not experimental data."""

import argparse
import unittest

import torch

import check_capacity_cap as check
from test_aligned_dagger import fixture_victim
from victim import WorkloadMeter


class CapacityTests(unittest.TestCase):
    def test_smallest_feasible_cap_with_unequal_counts(self):
        cases = [([1, 1, 1], 2, 1), ([1, 1, 100], 10, 8), ([0, 8, 2], 6, 4), ([0, 0], 0, 1)]
        for counts, request, expected in cases:
            with self.subTest(counts=counts, request=request):
                x = torch.tensor(counts, dtype=torch.float32)
                cap = check.minimum_capacity_cap(x, request)
                self.assertEqual(cap, expected)
                self.assertGreaterEqual(int(x.long().clamp(max=cap).sum()), request)
                if cap > 1:
                    self.assertLess(int(x.long().clamp(max=cap - 1).sum()), request)
        with self.assertRaises(ValueError):
            check.minimum_capacity_cap(torch.ones(2), 3)

    def test_teacher_uses_full_gross_budget_without_mutating_victim(self):
        victim = fixture_victim()
        meter = WorkloadMeter(victim)
        x = torch.zeros(1, 4, 2, 4, 4)
        x[:, 0] = 8
        a = argparse.Namespace(steps=2, max_dt=1, source_cap=0)
        original = [p.detach().clone() for p in victim.parameters()]
        adv, row, trace = check.trajectory(a, victim, meter, x, 0, 0, .7, "capacity")
        self.assertEqual(sum(s["selected"] for s in trace), int(check.core.rt.budget(x, .7)[0]))
        self.assertTrue(all(s["unspent"] == 0 for s in trace))
        check.core.rt.check_retiming(x, adv)
        self.assertEqual(a.source_cap, 0)
        for parameter, before in zip(victim.parameters(), original):
            self.assertTrue(torch.equal(parameter, before))
            self.assertIsNone(parameter.grad)


if __name__ == "__main__":
    unittest.main()
