"""Finite-action acceptance and budget tests with logic fixtures only."""

import argparse
import unittest
from unittest.mock import patch

import torch

import check_finite_teacher as check
from test_aligned_dagger import fixture_victim
from victim import WorkloadMeter


class FiniteTeacherTests(unittest.TestCase):
    def test_smaller_measured_candidate_beats_harmful_full_chunk(self):
        victim = fixture_victim()
        first = torch.zeros(1, 4, 2, 4, 4)
        first[:, 0] = 4
        args = argparse.Namespace(steps=1, max_dt=1, source_cap=0)

        def artificial_measure(_victim, _meter, x):
            # An explicit nonlinear logic fixture: too much movement is harmful.
            net = float((first - x).clamp_min(0).sum())
            value = 100. + net if net <= 16 else 99.
            return {"pred": 0, "spikes": value, "synops": value}

        with patch.object(check, "measure", side_effect=artificial_measure):
            _, row, trace, candidates = check.finite_teacher(
                args, victim, WorkloadMeter(victim), first, 0, 0, .25, [1., .5, .25])
        self.assertEqual(trace[0]["selected_fraction"], .5)
        self.assertEqual(row["selected_moves"], 16)
        self.assertEqual(row["unspent"], 16)
        self.assertTrue(any(c["acceptable"] == 0 for c in candidates))

    def test_rejects_candidates_that_hurt_either_metric(self):
        before = {"spikes": 10., "synops": 20.}
        self.assertFalse(check.acceptable(before, {"spikes": 11., "synops": 19.}))
        self.assertFalse(check.acceptable(before, {"spikes": 9., "synops": 21.}))
        self.assertTrue(check.acceptable(before, before))
        self.assertTrue(check.acceptable(before, {"spikes": 11., "synops": 20.}))
        improved = {"spikes": 11., "synops": 21.}
        self.assertGreater(check.candidate_rank(before, before, improved, 1),
                           check.candidate_rank(before, before, improved, 2))

    def test_measured_steps_budget_and_frozen_parameters(self):
        victim = fixture_victim()
        meter = WorkloadMeter(victim)
        x = torch.ones(1, 4, 2, 4, 4)
        a = argparse.Namespace(steps=2, max_dt=1, source_cap=0)
        before = [p.detach().clone() for p in victim.parameters()]
        adv, row, steps, candidates = check.finite_teacher(a, victim, meter, x, 0, 0, .2, [1., .5, .25])
        self.assertLessEqual(row["selected_moves"], row["budget"])
        self.assertEqual(row["victim_backward"], 4)
        for step in steps:
            self.assertGreaterEqual(step["spikes_after"], step["spikes_before"])
            self.assertGreaterEqual(step["synops_after"], step["synops_before"])
            self.assertLessEqual(step["selected_max_dt"], a.max_dt)
        self.assertEqual(sum(c["chosen"] for c in candidates), a.steps)
        self.assertEqual(sum(s["selected_moves"] for s in steps), row["selected_moves"])
        check.core.rt.check_retiming(x, adv)
        for parameter, original in zip(victim.parameters(), before):
            self.assertTrue(torch.equal(parameter, original))
            self.assertIsNone(parameter.grad)

    def test_zero_budget_is_noop_without_teacher_bptt(self):
        victim = fixture_victim()
        x = torch.ones(1, 4, 2, 4, 4)
        a = argparse.Namespace(steps=2, max_dt=1, source_cap=0)
        adv, row, steps, _ = check.finite_teacher(a, victim, WorkloadMeter(victim), x, 0, 0, 0., [1., .5])
        self.assertTrue(torch.equal(x, adv))
        self.assertEqual(row["victim_backward"], 0)
        self.assertEqual(row["noop_steps"], 2)
        self.assertTrue(all(s["selected_objective"] == "noop" for s in steps))


if __name__ == "__main__":
    unittest.main()
