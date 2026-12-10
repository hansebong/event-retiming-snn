"""Offline N-MNIST VGG candidate verification, never a deployed selector test.

Uses the existing finite teacher with the same capacity planner. Allows partial
chunks/noop. For larger rho, retains a smaller-rho FOUR-STEP trajectory if the
new search would reduce either measured metric. Nondecrease across rho is thus
by construction on these validation inputs, not a learned generalization result.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

if __name__ == "__main__":
    print("[verified teacher] Loading offline validation libraries.", flush=True)

import diagnose_nmnist_vgg_steps as env
import check_finite_teacher as finite

nm, core, torch, bridge = env.nm, env.core, env.torch, env.bridge
FRACTIONS = [1., .5, .25, .125]


def choose_trajectory(first, rho, steps, proposal, previous):
    # Preserve the whole earlier trajectory, not its final input plus extra moves.
    retain = previous is not None and any(proposal[1][key] < previous[1][key]
                                          for key in ("spikes_adv", "synops_adv"))
    chosen = previous if retain else proposal
    adv, row, trace = chosen
    budget = int(core.rt.budget(first, rho)[0])
    if row["selected_moves"] > budget or len(trace) != steps:
        raise AssertionError("retained trajectory exceeds the new budget/step count")
    for step, item in enumerate(trace):
        allowance, _ = core.schedule(first, rho, step, steps)
        if item["selected_moves"] > allowance:
            raise AssertionError("retained trajectory exceeds a step allowance")
    row = {**row, "rho": rho, "budget": budget,
           "unspent": budget - row["selected_moves"],
           "selected_plan_rho": row.get("selected_plan_rho", row["rho"]),
           "selection_origin": "retained_lower_rho" if retain else "new_search"}
    return adv, row, trace


def publish(out, records, rhos):
    rows = [row for record in records for row in record["rows"]]
    steps = [row for record in records for row in record["steps"]]
    trials = [row for record in records for row in record["candidates"]]
    summary = []
    for row in core.summarize(rows, rhos):
        group = [r for r in rows if r["rho"] == row["rho"]]
        summary.append({"model": "vgg", "mode": "finite_verified_offline", **row,
                        **{"mean_" + key: core.finite_mean(r[key] for r in group)
                           for key in ("unspent", "noop_steps", "selected_moves", "incremental_offline_forwards",
                                       "cumulative_offline_forwards", "victim_backward", "cumulative_offline_backward")},
                        "retained_lower_rho_fraction": sum(r["selection_origin"] == "retained_lower_rho" for r in group) / len(group)})
    core.write_csv(out / "samples.csv", rows)
    core.write_csv(out / "steps.csv", steps)
    core.write_csv(out / "candidates.csv", trials)
    core.write_csv(out / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment_root", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    bridge.configure_numeric()
    root, out = Path(args.experiment_root), Path(args.out_dir)
    experiment = nm.read_json(root / "experiment.json")
    policy = experiment["measured_baseline_continuation"]
    bridge.validate_adoption(argparse.Namespace(out_root=str(root)), policy)
    for path, digest in ((nm.__file__, experiment["adapter_sha256"]), (bridge.__file__, policy["continuation_sha256"]),
                         (nm.shared.__file__, experiment["shared_helpers_sha256"]),
                         (nm.capacity.__file__, experiment["capacity_reference"]["planner_sha256"])):
        if core.sha(path) != digest:
            raise ValueError("frozen source changed: " + str(path))
    nm.shared.check_sources(experiment["capacity_reference"])
    if experiment["torch_version"] != str(torch.__version__) or experiment["tonic_version"] != nm.package_version("tonic") or experiment["device"] != args.device:
        raise ValueError("runtime differs from the saved experiment")
    profile = next(p for p in experiment["profiles"] if p["model"] == "vgg")
    nm.check_victim(profile)
    probe = root / "probe" / "vgg"
    split, done = nm.read_json(probe / "split.json"), nm.read_json(probe / "done.json")
    if done["val_ids"] != split["val_ids"] or done["checkpoint_sha256"] != profile["checkpoint_sha256"]:
        raise ValueError("probe split/checkpoint changed")
    manifest = {"source_sha256": core.sha(__file__), "finite_teacher_sha256": core.sha(finite.__file__),
                "experiment_sha256": core.sha(root / "experiment.json"), "profile": profile,
                "split": split, "fractions": FRACTIONS, "parameter_training": False,
                "rule": "both measured metrics nondecreasing within steps; retain smaller-rho whole trajectory across budgets; prioritize spike gain",
                "note": "offline candidate search; cross-rho nondecrease is constructed, strict increase and student transfer are not guaranteed"}
    path = out / "run.json"
    if path.exists():
        if nm.read_json(path) != manifest:
            raise ValueError("verified teacher settings changed")
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError("nonempty output without manifest")
        out.mkdir(parents=True, exist_ok=True)
        core.atomic_json(path, manifest)
    if (out / "done.json").exists():
        print("[verified teacher] Already complete: " + str(out / "summary.csv"), flush=True)
        return
    a = nm.config(argparse.Namespace(device=args.device, data_root=experiment["data_root"],
                                     checkpoint_root=str(Path(profile["checkpoint"]).parent.parent)),
                  experiment["capacity_reference"], profile)
    dataset = core.make_dataset(a, train=True)
    if nm.split_for(a, dataset) != split:
        raise ValueError("training data changed")
    victim = nm.heads.build_victim(a.checkpoint, core.NUM_CLASSES[a.dataset], a.device, alpha=1.)
    meter = nm.heads.WorkloadMeter(victim)
    records = []
    for position, index in enumerate(split["val_ids"], 1):
        saved = out / f"sample{index:05d}.pt"
        x, label = dataset[index]
        cached = nm.read_json(probe / f"sample{index:05d}.json")
        if cached["input_sha256"] != hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest() or cached["label"] != int(label):
            raise ValueError("validation input changed")
        if saved.exists():
            record = torch.load(saved, map_location="cpu", weights_only=False)
        else:
            first = x.unsqueeze(0).to(a.device).float()
            previous, rows, traces, candidates, endpoints = None, [], [], [], []
            forwards = backwards = 0
            for rho in a.rho_values:
                with nm.shared.capacity_driver.capacity_planning():
                    adv, proposed, trace, trials = finite.finite_teacher(a, victim, meter, first, index, label, rho, FRACTIONS)
                adv, row, chosen_trace = choose_trajectory(first, rho, a.steps, (adv, proposed, trace), previous)
                clean, actual = finite.measure(victim, meter, first), finite.measure(victim, meter, adv)
                if any(actual[key] != row[key + "_adv"] for key in ("spikes", "synops")):
                    raise ValueError("selected endpoint is not reproducible")
                if any(clean[key] != row[key + "_clean"] or clean[key] != cached["rows"][0][key + "_clean"] for key in ("spikes", "synops")):
                    raise ValueError("clean workload differs from the cached probe")
                forwards += proposed["victim_forwards"] + 2
                backwards += proposed["victim_backward"]
                row.update(adv_ok=int(actual["pred"] == int(label)), keep=int(actual["pred"] == clean["pred"]),
                           incremental_offline_forwards=proposed["victim_forwards"] + 2,
                           victim_forwards=proposed["victim_forwards"] + 2,
                           candidate_forwards=proposed["candidate_forwards"],
                           cumulative_offline_forwards=forwards, victim_backward=proposed["victim_backward"],
                           cumulative_offline_backward=backwards, selector_forwards=0)
                rows.append(dict(row))
                traces.extend({**r, "result_rho": rho} for r in chosen_trace)
                candidates.extend(trials)
                endpoints.append(adv[0].cpu().to(torch.int32))
                previous = adv.clone(), dict(row), chosen_trace
            record = {"rows": rows, "steps": traces, "candidates": candidates, "endpoints": endpoints}
            core.atomic_save(saved, record)
        records.append(record)
        publish(out, records, a.rho_values)
        print(f"[verified teacher] {position}/{len(split['val_ids'])} saved", flush=True)
    nm.check_victim(profile)
    core.atomic_json(out / "done.json", manifest)
    print("[verified teacher] Complete: " + str(out / "summary.csv"), flush=True)


if __name__ == "__main__":
    main()
