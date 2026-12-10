# Event Retiming for Spiking-Activity Amplification in Spiking Neural Networks

Research code and saved results for the graduation thesis by **Gunwoo Lee (이건우)**, Department of Information and Telecommunication Engineering, Incheon National University.

The attack relocates events along the time axis while preserving their spatial coordinates and polarity. A Tiny Selector chooses temporal destinations from event inputs and victim state features. The main reported outcome is the increase in internal spike counts; classification accuracy is reported alongside it. Attack-time victim backward passes for the learned selector are zero.

This release organizes the supplied Colab source snapshot, historical experiment cells, and available result records. Sources and result files have a SHA-256 provenance index. The original attack and training implementations retain their supplied contents.

## Start here

- [Execution guide](docs/REPRODUCING.md): environments, paths, evaluation examples.
- [Experiment index](docs/EXPERIMENT_INDEX.md): code corresponding to each experiment family.
- [Results and definitions](docs/RESULTS.md): budget and metric definitions, raw and reported values.
- [Source provenance](docs/PROVENANCE.md): snapshots, extracted scripts, verification scope.
- [Third-party sources](THIRD_PARTY_NOTICES.md): origins and attribution.

| Directory | Contents |
| --- | --- |
| `colab_version2/` | LIF models, Tiny Selector, retiming planner, training and evaluation scripts, existing tests |
| `colab_version2/archives/` | Saved historical source snapshot; use its own matching model and selector artifacts |
| `spikeAttack/` | PLIF temporal relocation and static-image control experiments |
| `plif-snn/` | Supplied PLIF model and training sources |
| `experiments/notebook_scripts/` | Python script strings extracted from the additional-experiments notebook |
| `notebooks/` | Historical notebook source cells with outputs and execution state removed |
| `results/raw/` | Preserved available per-sample and layer/timestep CSVs and experiment metadata |
| `results/reported/` | Clearly labeled transcriptions of final reported or saved notebook summary values |
| `results/recomputed/` | Summaries recalculated from the included raw CSVs |
| `tools/` | Arithmetic verification, spreadsheet export, and plotting |
| `provenance/` | File hashes, duplicate mapping, and verification results |

## Check the supplied result records

The first command uses the Python standard library and evaluates saved files and arithmetic:

```bash
python tools/summarize_results.py
```

To regenerate the editable workbook and the accompanying plots:

```bash
python -m pip install -r requirements-analysis.txt
python tools/export_results_xlsx.py
python tools/plot_results.py
```

The workbook is [results/experiment_results.xlsx](results/experiment_results.xlsx). Each sheet has a corresponding CSV source. Plotting inputs are saved separately from the PDFs.

## Selected reported results

Spike increase, in percent:

| Experiment | Budget ρ | Tiny Selector |
| --- | --- | --- |
| PLIF, DVS-Gesture, T=20 | 0.05 | 2.89 |
| PLIF, CIFAR10-DVS, T=20 | 0.05 | 4.25 |
| LIF ResNet-18, DVS-Gesture, T=16 | 0.10 / 0.20 / 0.30 | 9.2 / 13.0 / 15.0 |
| LIF, N-Caltech101, ResNet-18, T=10 | 0.10 / 0.20 / 0.30 | 4.374 / 6.777 / 8.719 |

The N-Caltech101 values are independently recalculable from the included per-sample CSVs. The reported tables retain their identified level of precision and evidence source. See [RESULTS.md](docs/RESULTS.md) for the full distinction.

## Runtime and artifacts

Model execution uses PyTorch and the experiment-specific SpikingJelly API. Use separate environments for the LIF `activation_based` and legacy PLIF `clock_driven` code paths. Dataset files, victim checkpoints, learned selector weights, and large collected training-label artifacts are external inputs. The static-image branch additionally imports the original `hybrid-snn-conversion/self_models` tree. The execution guide lists those dependencies.

Historical notebooks contain multiple experiment versions and installation commands. The experiment index identifies the relevant entry points. Regenerating the provided CSV summaries requires saved records only; reproducing model outputs requires the corresponding weights, preprocessing, runtime, and experiment configuration.

This repository records spike counts as a measure of activity. Direct device-energy measurements require a separate measurement setup.
