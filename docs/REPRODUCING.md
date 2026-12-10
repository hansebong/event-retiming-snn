# Execution guide

## 1. Result verification and editing

Run from the repository root:

```bash
python tools/summarize_results.py
python -m pip install -r requirements-analysis.txt
python tools/export_results_xlsx.py
python tools/plot_results.py
```

The first script verifies preserved source/result hashes, recalculates N-Caltech101 per-sample means and static-image aggregate counts, and checks selector data partitions. It writes `results/recomputed/*.csv` and `provenance/verification.json`. Spreadsheet and plot exports consume those CSVs and the separately labeled reported tables.

## 2. LIF runtime

Use a dedicated Python environment or a Colab runtime. Install the appropriate PyTorch/torchvision build for the selected CPU or CUDA device, then install `requirements-lif.txt`. The SpikingJelly and tonic versions are taken from the saved additional-experiment notebook. PyTorch/torchvision versions and GPU identity should match the chosen saved run; the requirements file is a dependency list rather than a complete historic environment lock.

```bash
python -m pip install -r requirements-lif.txt
```

Existing tests use synthetic fixtures and, depending on the file, additional model libraries:

```bash
cd colab_version2
python test_v2.py
```

Inspect each test's entry point before running a wider test selection. The publication checks performed here cover Python parsing and saved-result arithmetic; PyTorch model tests require this experiment environment.

## 3. LIF T=16 evaluation example

The generic evaluator accepts a victim checkpoint, a selector checkpoint, the dataset root, and attack settings. This example illustrates the ordinary `selector_s4` path; exact paper-result reproduction uses the matching saved selector and victim weights:

```bash
cd colab_version2
python attack_eval.py \
  --dataset DVS128Gesture --T 16 \
  --data_root /path/to/neuromorphic \
  --checkpoint /path/to/victim.pth \
  --selector /path/to/sel_ensemble.pt \
  --selector_cells s4 --adaptive_steps '' \
  --rho 0.3 --max_dt 4 --max_per_voxel 1 --alpha 1 \
  --n 264 --seed 2026 --device cuda \
  --out_dir /path/to/new_evaluation
```

The script also evaluates its random cell. In this source snapshot, that cell calls `retime(..., "random")`; the random planner samples temporal destinations globally. The greedy selector path applies the configured `max_dt` and source capacity. A shared command line alone establishes neither identical candidate sets nor identical realized movements across policies. The original code is preserved for inspection.

For CIFAR10-DVS use `--dataset CIFAR10DVS --n 1000` and the corresponding victim/selector. For N-MNIST T=16 use `--dataset NMNIST --n 1000` and its dataset-only selector. Follow checkpoint resolution and normalization settings in `data.py` and `victim.py`.

The generic T=16 evaluator and the specialized T=10 evaluation scripts implement different evaluation paths. Select the experiment-specific entry point from the index.

## 4. Selector training

The LIF flow consists of victim preparation, offline oracle score collection, selector fitting, optional DAgger collection/refitting, and evaluation. Entry points are `train_victim.py`, `collect_oracle.py`, `train_selector.py`, and experiment-specific runners such as `run_aligned_dagger.py`.

Several specialized N-MNIST and N-Caltech101 runners reuse saved teacher labels, validation records, and parent selector weights. Their manifest/hash checks identify these inputs. Reconstruct the dependency chain shown in the saved notebook source before executing those stages. Generic training defaults and a historical checkpoint belong to separate experiment configurations.

## 5. PLIF runtime

The supplied PLIF models import `spikingjelly.clock_driven`. Use a separate legacy environment:

```bash
python -m pip install -r requirements-plif.txt
```

The saved notebook includes a `spikingjelly==0.0.0.0.12` installation attempt; the code includes compatibility handling for historical dataset formats. Match the actual legacy API and dataset cache to the selected saved experiment.

An explicit pipeline example:

```bash
cd spikeAttack
python run_gesture_tiny_selector.py \
  --plif_root ../plif-snn \
  --data_root /path/to/neuromorphic_datasets \
  --checkpoint /path/to/clean_PLIF_DVS128Gesture.pth \
  --dataset DVS128Gesture --T 20 --reloc_ratio 0.05 \
  --out_root /path/to/new_plif_run
```

This entry point collects labels, fits a selector, and evaluates. Inspect its documented options for existing-label/selector reuse and sample selection. Match the recorded balanced evaluation subset and training recipe when comparing against the reported 99/100-sample summaries.

## 6. Static CIFAR-10 controls

`spikeAttack/model_loader.py` imports `self_models` from the original `hybrid-snn-conversion` checkout. Supply that original source tree on `PYTHONPATH` and provide explicit victim checkpoint paths. The exported source bundle covers the three collected roots; `self_models` belongs to a separate tree.

```bash
export PYTHONPATH="/path/to/hybrid-snn-conversion:${PYTHONPATH:-}"
cd spikeAttack
python run_static_cifar10_tw_control.py \
  --data_root /path/to/CIFAR-10Dataset \
  --source_ckpt /path/to/snn_vgg11_cifar10_100.pth \
  --target_ckpt /path/to/snn_vgg11_cifar10_100.pth \
  --attack pgd --epsilon 8 --eps_iter 2 --pgd_steps 7 \
  --batch_size 32 --num_batches 5 --tw_gamma 5 \
  --out_dir /path/to/new_static_control
```

This temporal-window control perturbs static-image inputs with a time-weighted objective. Its input operation differs from the event-count relocation used in the neuromorphic experiments.
