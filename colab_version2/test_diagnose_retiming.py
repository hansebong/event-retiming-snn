"""Deterministic logic fixtures, not experimental data or performance results."""

import unittest
import csv
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
from spikingjelly.activation_based import functional, layer, neuron

import diagnose_retiming as diagnostic
import retiming as rt
from selector import TinySelector
from victim import Victim, WorkloadMeter, synops_grad


class MovementDiagnosticsTests(unittest.TestCase):
    def test_same_attack_output_and_restored_planner(self):
        x = torch.tensor([[4., 0.], [0., 4.], [1., 1.], [0., 0.]]).reshape(1, 4, 1, 1, 2)
        field = torch.tensor([[0., 2.], [1., 0.], [3., 1.], [2., 3.]]).reshape_as(x)
        score_fn = lambda current: field - current * 0.25
        original = rt.plan_greedy
        reference = rt.retime(x, 0.7, "greedy", steps=4, score_fn=score_fn,
                              max_per_voxel=1, max_dt=1)
        observed, rows = diagnostic.diagnose_retiming(x, 0.7, 4, score_fn, 1, 1)
        self.assertTrue(torch.equal(reference, observed))
        self.assertIs(rt.plan_greedy, original)
        self.assertEqual(sum(r["requested"] for r in rows), int(rt.budget(x, 0.7)[0]))

    def test_capacity_limit_is_separate_from_cancellation(self):
        x = torch.tensor([4., 0., 0., 4., 0., 0., 0., 0.]).reshape(1, 4, 1, 1, 2)
        score = torch.tensor([0., 0., 1., -1., 3., 3., 2., 2.]).reshape_as(x)
        _, rows = diagnostic.diagnose_retiming(x, 0.75, 1, lambda current: score, 1, 1)
        row = rows[0]
        self.assertEqual(row["source_capacity"], 2)
        self.assertEqual(row["selected"], 2)
        self.assertEqual(row["unspent"], 4)
        self.assertEqual(row["capacity_limited"], 1)
        self.assertEqual(row["net_step"], 2)
        self.assertEqual(row["gross_minus_net"], 0)

    def test_simultaneous_exchange_does_not_count_as_net_movement(self):
        x = torch.tensor([4., 4.]).reshape(1, 2, 1, 1, 1)
        score = torch.tensor([0., 1.]).reshape_as(x)
        adv, rows = diagnostic.diagnose_retiming(x, 0.5, 1, lambda current: score, 1, 1)
        self.assertTrue(torch.equal(x, adv))
        self.assertEqual(rows[0]["selected"], 2)
        self.assertEqual(rows[0]["net_step"], 0)
        self.assertEqual(rows[0]["gross_minus_net"], 2)
        self.assertEqual(rows[0]["selected_negative_gain"], 1)

    def test_cross_step_return_is_visible_as_gross_net_gap(self):
        x = torch.tensor([2., 0.]).reshape(1, 2, 1, 1, 1)

        def score(current):
            return torch.tensor([-1., 1.] if current.flatten()[0] == 2 else [1., -1.]).reshape_as(x)

        adv, rows = diagnostic.diagnose_retiming(x, 1.0, 2, score, 1, 1)
        self.assertTrue(torch.equal(x, adv))
        self.assertEqual(rows[0]["net_cumulative"], 1)
        self.assertEqual(rows[-1]["gross_cumulative"], 2)
        self.assertEqual(rows[-1]["rho_eff_after"], 0)
        self.assertEqual(rows[-1]["gross_minus_net"], 2)

    def test_zero_budget_and_exception_cleanup(self):
        x = torch.tensor([2., 0.]).reshape(1, 2, 1, 1, 1)
        adv, rows = diagnostic.diagnose_retiming(x, 0, 4, torch.zeros_like, 1, 1)
        self.assertTrue(torch.equal(x, adv))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["selected"] == 0 for row in rows))
        original = rt.plan_greedy
        with self.assertRaisesRegex(ValueError, "non-finite"):
            diagnostic.diagnose_retiming(x, 1, 1, lambda current: current * float("nan"), 1, 1)
        self.assertIs(rt.plan_greedy, original)


class HookDiagnosticsTests(unittest.TestCase):
    def test_hooks_preserve_output_and_are_removed(self):
        net = nn.Sequential(
            neuron.LIFNode(tau=2., decay_input=False, step_mode="m"),
            layer.MaxPool2d(2, step_mode="m"),
        ).eval()
        x = torch.tensor([1.5, 0., 1.5, 0., 0., 1.5, 0., 1.5]).reshape(2, 1, 1, 2, 2)
        functional.reset_net(net)
        expected = net(x).detach().clone()
        functional.reset_net(net)
        probe = diagnostic.LayerProbe(net)
        with probe.capture() as rows:
            actual = net(x)
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual([r["kind"] for r in rows], ["lif", "pool"])
        self.assertEqual(rows[0]["output_sum"], rows[1]["input_sum"])
        self.assertTrue(all(not mod._forward_hooks for _, mod in probe.modules))
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with probe.capture():
                raise RuntimeError("intentional")
        self.assertTrue(all(not mod._forward_hooks for _, mod in probe.modules))


class PipelineTests(unittest.TestCase):
    def test_cli_pipeline_with_logic_fixture(self):
        class FixtureNet(nn.Module):
            stage_lif_indices = (2, 6)
            arch_name = "logic_fixture"

            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    layer.Conv2d(2, 2, 3, padding=1, bias=False),
                    layer.BatchNorm2d(2),
                    neuron.LIFNode(tau=2., decay_input=False),
                    layer.MaxPool2d(2),
                    layer.Conv2d(2, 2, 3, padding=1, bias=False),
                    layer.BatchNorm2d(2),
                    neuron.LIFNode(tau=2., decay_input=False),
                    layer.Flatten(), layer.Linear(8, 2),
                    neuron.LIFNode(tau=2., decay_input=False), layer.Linear(2, 2),
                )
                functional.set_step_mode(self, "m")

            def forward(self, x):
                functional.reset_net(self)
                return self.net(x)

        victim = Victim(FixtureNet()).eval()
        for parameter in victim.parameters():
            parameter.requires_grad_(False)
        for mod in victim.modules():
            if isinstance(mod, neuron.LIFNode):
                mod.train()
        meter = WorkloadMeter(victim)
        selector = TinySelector(len(meter.groups) + 2, hidden=2, n_deep=4, wide_time=False).eval()
        selector.meta = {"T": 4}
        x = torch.ones(4, 2, 4, 4)
        saved_parameters = [p.detach().clone() for p in victim.parameters()]
        for objective in ("spikes", "synops"):
            # Must work inside the no_grad diagnostic wrapper and optimize the
            # requested meter exactly, including all spatial and classifier LIFs.
            with torch.no_grad():
                observed, _ = diagnostic.teacher_score(victim, meter, x.unsqueeze(0), objective)
            with torch.enable_grad():
                xv = x.unsqueeze(0).clone().requires_grad_(True)
                with meter.record():
                    victim(xv)
                    target = (meter.spikes if objective == "spikes" else meter.synops).sum()
                expected = torch.autograd.grad(target, xv)[0]
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            self.assertFalse(observed.requires_grad)
        observed, _ = diagnostic.teacher_score(victim, meter, x.unsqueeze(0), "synops")
        torch.testing.assert_close(observed, synops_grad(victim, meter, x.unsqueeze(0)), rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as tmp:
            for modes in ("selector", "selector,teacher_synops,teacher_spikes", "teacher_spikes"):
                with self.subTest(modes=modes):
                    out = Path(tmp) / modes.replace(",", "_")
                    args = ["diagnose_retiming.py", "--checkpoint", "fixture", "--modes", modes,
                            "--device", "cpu", "--T", "4", "--n", "1", "--out_dir", str(out),
                            "--check_equivalence"]
                    if "selector" in modes:
                        args += ["--selector", "fixture"]
                    with patch("sys.argv", args), patch.object(diagnostic, "build_victim", return_value=victim), \
                            patch.object(diagnostic, "load_selector", return_value=selector) as load, \
                            patch.object(diagnostic, "make_dataset", return_value=[(x, 0)]):
                        diagnostic.main()
                    self.assertEqual(load.call_count, int("selector" in modes))
                    with (out / "samples.csv").open(encoding="utf-8-sig", newline="") as f:
                        samples = list(csv.DictReader(f))
                    self.assertEqual(len(samples), 3 * len(modes.split(",")))
                    for row in samples:
                        teacher = row["mode"] != "selector"
                        self.assertEqual(row["equivalence_checked"], "1")
                        self.assertEqual(int(row["victim_backward"]), 4 if teacher else 0)
                        self.assertEqual(int(row["selector_forwards"]), 0 if teacher else 4)
                        self.assertEqual(int(row["equivalence_extra_victim_backward"]), 4 if teacher else 0)
                    with (out / "steps.csv").open(encoding="utf-8-sig", newline="") as f:
                        self.assertEqual(len(list(csv.DictReader(f))), 12 * len(modes.split(",")))
                    with (out / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
                        self.assertEqual(len(list(csv.DictReader(f))), len(samples))
                    self.assertTrue((out / "layer_summary.csv").is_file())
                    self.assertEqual(json.loads((out / "run.json").read_text(encoding="utf-8"))["arch"], "logic_fixture")
        for parameter, original in zip(victim.parameters(), saved_parameters):
            self.assertTrue(torch.equal(parameter, original))
            self.assertIsNone(parameter.grad)


if __name__ == "__main__":
    unittest.main()
