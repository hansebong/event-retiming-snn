# Experiment-to-source index

| Experiment family | Source entry points | Records |
| --- | --- | --- |
| PLIF T=20 relocation | `spikeAttack/attack_plif_temporal_sparse_cifar10dvs.py`, `collect_oracle_dest.py`, `train_dest_selector.py`, `run_gesture_tiny_selector.py` | `results/reported/plif_*.csv`; historical notebook |
| LIF T=16 generic evaluation | `colab_version2/attack_eval.py`, `retiming.py`, `selector.py`, `victim.py` | `results/reported/lif_resnet18_t16.csv`; historical notebook |
| LIF collection and DAgger variants | `collect_oracle.py`, `train_selector.py`, `run_aligned_dagger.py`, `run_capacity_dagger.py` | Experiment-specific identities and source comments |
| N-MNIST T=10 model evaluation | `run_nmnist_plan_heads.py`, `continue_nmnist_measured.py`, `run_nmnist_selected_model.py`; extracted cells 006–013 | `results/reported/nmnist_t10_baseline.csv`; additional notebook |
| N-Caltech101 VGG selector fitting | Extracted cell 019 | `results/raw/ncaltech101/vgg_training.json` |
| N-Caltech101 VGG baseline evaluation | Extracted cell 020 | `vgg_evaluation.json`, `vgg_selector_samples.csv` |
| N-Caltech101 VGG auxiliary PlanHeads evaluation | Extracted cell 027 | `vgg_plan_heads_evaluation.json`, `vgg_plan_heads_samples.csv` |
| N-Caltech101 ResNet-18/SimpleNet selector fitting/evaluation | Extracted cell 037 | Corresponding training/evaluation JSON and sample CSV files |
| Static VGG11 temporal-window control | `spikeAttack/run_static_cifar10_tw_control.py`, `layerwise_spikeattack_analysis.py`, `pgd.py`, `tco_objective.py` | `results/reported/static_temporal_window_control.csv` |
| Static VGG5/ResNet20 count series | `spikeAttack/layerwise_spikeattack_analysis.py`; source tree also supports multiple attack modes | `results/raw/static_cifar10/`; original run arguments remain a provenance dependency |

Cell numbers are zero-based indices in `notebooks/additional_experiments.ipynb`. Extracted scripts are in `experiments/notebook_scripts/`. Their original strings and SHA-256 values are listed in `provenance/source_files.json`.

The four evaluator/fitting identities below match the actual saved source strings:

| Extracted cell | SHA-256 prefix | Matching saved identity |
| --- | --- | --- |
| 019 | `13ba3b7af3db35bf` | VGG selector fitting evaluator |
| 020 | `93bc44d4a106562` | VGG baseline evaluator |
| 027 | `aefd983efb79e1de` | VGG PlanHeads evaluator |
| 037 | `2374659bee6de77f` | ResNet-18/SimpleNet evaluator |

For an extracted script, use the main LIF sources on the module path, for example:

```bash
PYTHONPATH=colab_version2 python experiments/notebook_scripts/cell_037_experiment.py --help
```

Full execution also needs its recorded weights, teacher artifacts, parent selectors, and pilot manifests. The source notebook shows the original preparation and execution commands. Its historical path names are part of those commands; choose the experiment's actual artifact locations.

The archived Gesture source snapshot and later top-level source files are retained as distinct versions. Choose matching source, weights, and manifest identities for a given run.
