"""Paired-probe invariance checks with logic fixtures, not experiment results."""

import argparse
import unittest

import torch

import audit_aligned_validation as audit
import run_aligned_dagger as core
from diagnose_retiming import LayerProbe, diagnose_sample
from selector import TinySelector
from test_aligned_dagger import fixture_victim
from victim import WorkloadMeter, extract_state


class PairedAuditTests(unittest.TestCase):
    def test_student_actions_unchanged_and_teacher_reference_matches(self):
        victim = fixture_victim()
        meter = WorkloadMeter(victim)
        x = torch.ones(1, 4, 2, 4, 4)
        state = extract_state(victim, meter, x)
        student = TinySelector(state["glob"].shape[1] + 3, hidden=2,
                               n_deep=state["deep"].shape[1], wide_time=True).eval()
        args = argparse.Namespace(steps=2, max_dt=1, source_cap=0, objective="synops")
        parameters = [p.detach().clone() for p in victim.parameters()]
        adv, row, prefixes = audit.paired_attack(args, victim, meter, student, x, 0, 0, .2)
        reference = core.attack_sample(args, victim, meter, student, x, 0, 0, .2)
        for field in ("spikes_adv", "synops_adv", "adv_ok", "rho_eff"):
            self.assertEqual(row[field], reference[field])
        self.assertEqual(row["policy_backward"], 0)
        self.assertEqual(row["extra_audit_backward"], 2)
        self.assertEqual(len(prefixes), 2)
        teacher_adv, teacher_row = audit.teacher_trajectory(args, victim, meter, x, 0, 0, .2)
        expected_adv, _, _, expected = diagnose_sample(
            victim, meter, None, LayerProbe(victim), x, .2, 2, 0, 1, "teacher_synops")
        self.assertTrue(torch.equal(teacher_adv, expected_adv))
        self.assertEqual(teacher_row["spike_ratio"], expected["spike_ratio"])
        self.assertEqual(teacher_row["synops_ratio"], expected["synops_ratio"])
        for parameter, original in zip(victim.parameters(), parameters):
            self.assertTrue(torch.equal(parameter, original))
            self.assertIsNone(parameter.grad)


if __name__ == "__main__":
    unittest.main()
