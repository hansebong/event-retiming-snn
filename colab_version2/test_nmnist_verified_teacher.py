import argparse
import unittest
import torch
import check_nmnist_verified_teacher as run
from test_aligned_dagger import fixture_victim
from victim import WorkloadMeter


class VerifiedTests(unittest.TestCase):
    def test_capacity_verified_steps_and_nested_budget(self):
        victim = fixture_victim()
        meter = WorkloadMeter(victim)
        first = torch.ones(1, 4, 2, 4, 4) * 8
        a = argparse.Namespace(steps=4, max_dt=1, source_cap=0)
        old = None
        params = [p.detach().clone() for p in victim.parameters()]
        for rho in [.1, .2, .3]:
            with run.nm.shared.capacity_driver.capacity_planning():
                adv, row, trace, _ = run.finite.finite_teacher(a, victim, meter, first, 0, 0, rho, run.FRACTIONS)
            selected = run.choose_trajectory(first, rho, 4, (adv, row, trace), old)
            if old:
                for key in ("spikes_adv", "synops_adv"):
                    self.assertGreaterEqual(selected[1][key], old[1][key])
            self.assertLessEqual(selected[1]["selected_moves"], int(run.core.rt.budget(first, rho)[0]))
            self.assertTrue(all(r["spikes_after"] >= r["spikes_before"] and r["synops_after"] >= r["synops_before"] for r in selected[2]))
            self.assertEqual(row["victim_backward"], 8)
            self.assertEqual(row["victim_forwards"], 42)
            old = selected
        for p, old_p in zip(victim.parameters(), params):
            self.assertTrue(torch.equal(p, old_p))
            self.assertIsNone(p.grad)

    def test_lower_budget_whole_trajectory_retained(self):
        first = torch.ones(1, 4, 2, 4, 4)
        trace = [{"selected_moves": 1} for _ in range(4)]
        previous = (first.clone(), {"rho": .1, "selected_moves": 4, "spikes_adv": 10., "synops_adv": 20.}, trace)
        proposed = (first.clone(), {"rho": .2, "selected_moves": 8, "spikes_adv": 11., "synops_adv": 19.}, trace)
        chosen = run.choose_trajectory(first, .2, 4, proposed, previous)
        self.assertEqual(chosen[1]["selection_origin"], "retained_lower_rho")
        self.assertEqual(chosen[1]["selected_plan_rho"], .1)
        self.assertEqual(chosen[1]["selected_moves"], 4)
        self.assertEqual(len(chosen[2]), 4)


if __name__ == "__main__":
    unittest.main()
