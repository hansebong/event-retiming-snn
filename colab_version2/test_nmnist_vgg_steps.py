"""Finite-step instrumentation parity/cost fixtures, not dataset measurements."""
import argparse
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import diagnose_nmnist_vgg_steps as run
from test_aligned_dagger import fixture_victim
from victim import WorkloadMeter


class FiniteStepTests(unittest.TestCase):
    def test_exact_trajectory_parity_cost_and_telescoping(self):
        victim = fixture_victim()
        meter = WorkloadMeter(victim)
        x = torch.zeros(1, 4, 2, 4, 4)
        x[:, 0] = 8
        a = argparse.Namespace(steps=4, max_dt=1, source_cap=0)
        params = [p.detach().clone() for p in victim.parameters()]
        expected_adv, expected_row, expected_trace = run.capacity.trajectory(a, victim, meter, x, 0, 0, .6, "capacity")
        gradient, forward, planner = run.core.teacher_gradient, victim.forward, run.core.rt.plan_greedy
        with patch.object(run.core, "teacher_gradient", wraps=gradient) as backward_calls, \
                patch.object(victim, "forward", wraps=forward) as forward_calls:
            adv, row, trace, observed = run.observed_trajectory(a, victim, meter, x, 0, 0, .6)
        self.assertEqual(backward_calls.call_count, 4)
        self.assertEqual(forward_calls.call_count, 10)
        self.assertIs(run.core.rt.plan_greedy, planner)
        self.assertTrue(torch.equal(expected_adv, adv))
        self.assertEqual(trace, expected_trace)
        for key in run.capacity.FIELDS:
            self.assertEqual(row[key], expected_row[key])
        self.assertEqual(len(observed), 4)
        self.assertGreater(observed[0]["source_cap"], 1)
        self.assertEqual(observed[0]["spikes_before"], row["spikes_clean"])
        self.assertEqual(observed[-1]["spikes_after"], row["spikes_adv"])
        self.assertAlmostEqual(sum(r["actual_delta_spikes_pct_clean"] for r in observed), 100 * (row["spike_ratio"] - 1))
        self.assertAlmostEqual(sum(r["actual_delta_synops_pct_clean"] for r in observed), 100 * (row["synops_ratio"] - 1))
        self.assertTrue(all(r["selected"] == r["requested"] for r in observed))
        for p, old in zip(victim.parameters(), params):
            self.assertTrue(torch.equal(p, old))
            self.assertIsNone(p.grad)

    def test_summary_preserves_final_increase(self):
        victim = fixture_victim()
        meter = WorkloadMeter(victim)
        x = torch.ones(1, 4, 2, 4, 4)
        a = argparse.Namespace(steps=2, max_dt=1, source_cap=0)
        rows, steps = [], []
        for rho in [.1, .2, .3]:
            _, row, _, observed = run.observed_trajectory(a, victim, meter, x, 0, 0, rho)
            rows.append(row)
            steps.extend(observed)
        with tempfile.TemporaryDirectory() as tmp:
            run.publish(Path(tmp), [{"rows": rows, "steps": steps}], [.1, .2, .3])
            with (Path(tmp) / "step_summary.csv").open(encoding="utf-8-sig", newline="") as file:
                summaries = list(csv.DictReader(file))
            self.assertEqual(len(summaries), 6)
            for row in rows:
                last = next(r for r in summaries if float(r["rho"]) == row["rho"] and int(r["step"]) == 2)
                self.assertAlmostEqual(float(last["mean_spike_increase_after_pct"]), 100 * (row["spike_ratio"] - 1))


if __name__ == "__main__":
    unittest.main()
