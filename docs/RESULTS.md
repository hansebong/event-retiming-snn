# Result definitions and provenance

## Spike increase and accuracy

For sample i, spike increase is `100 × (S_attack,i / S_clean,i − 1)`. The N-Caltech101 summaries use the mean of these sample-wise ratios. A ratio of aggregate counts has a different weighting; static layer/timestep CSVs support the latter aggregation and are labeled accordingly.

**Clean accuracy** is the fraction of clean-input predictions equal to the true label. **Attack accuracy** is the fraction of attacked-input predictions equal to the true label. Some original CSVs also contain `keep`, meaning agreement with the original prediction. The public summary tables use clean/attack accuracy; the original field remains in preserved raw files.

`victim_backward = 0` describes attack-time victim differentiation for the learned selector. Offline oracle-label collection and selector training have their own costs. `selector_forwards`, total victim forwards, and final metric-evaluation forwards have distinct meanings in the source scripts.

## Budget definitions

The PLIF `active_ratio` experiments use a budget based on the number of positive input voxels, approximately `round(ρ × N_nonzero)`. The LIF planner in `colab_version2/retiming.py` implements `round(ρ × sum(input event counts))`. Store ρ together with its experiment family. A nominal budget and the realized net relocation fraction are separate values.

## Saved raw records

- `raw/ncaltech101/`: clean pilot metadata, per-sample outputs, selector-training partitions, evaluation metadata, and the auxiliary VGG PlanHeads comparison.
- `raw/static_cifar10/`: supplied aggregate and layer/timestep spike-count CSVs, preserving original names and bytes.

`tools/summarize_results.py` recalculates summaries directly from these files and checks their SHA-256 hashes against `provenance/result_files.json`.

The N-Caltech101 selector training, validation, and evaluation partitions contain 24, 16, and 61 recordings. The three partitions have zero pairwise intersections and are identical across the three models. The supplied victim metadata identifies a training-data manifest by hash; verifying individual victim-training membership additionally requires that original recording list. These results form a 101-recording, one-recording-per-class pilot with the documented evaluation subset.

The specialized N-Caltech101 path uses cumulative budgets `[0.1, 0.2, 0.25, 0.3]` and firing-count acceptance checks, including a reduced-size retry. Its forward cost and realized movement therefore follow the saved per-sample records. The generic `selector_s4` command is a separate runtime path.

## Reported tables

Files under `reported/` are labeled transcriptions of manuscript values or saved notebook summaries, rather than reconstructed per-sample logs. In particular:

- DVS-Gesture ResNet-18 T=16 retains the user-confirmed final series **9.2 / 13.0 / 15.0%** at ρ=0.1/0.2/0.3.
- PLIF summaries retain the established T=20, ρ=0.05 results and the budget curves.
- N-MNIST T=10 initial baseline values and the subsequently selected VGG checkpoint are different result records. Auxiliary tuned results belong to their identified evaluation path.
- Static CIFAR-10 VGG11 SpikeMax/TW-early comparison retains 15.794448/19.322288% from saved notebook output.

## Static-image series

The eight preserved files named `layerwise_fgsm_*_epsilon*_timestep.csv` store counts for 100 timesteps. They contain neither full attack arguments nor classification predictions. The source tree supports FGSM and PGD, and a separate saved command invokes PGD. Establishing a one-to-one attack identity for those eight files requires their originating run configuration. The recomputed table retains this provenance status instead of inferring attack identity from the filename or a separate command.

Recomputed VGG5 values include 49.29413446% and 70.75124551% for ε=24/255 and 32/255. These full-precision count-derived values have their own table. The existing manuscript's displayed values and attack labels were retained as requested during the paper review; repository arithmetic output preserves the underlying CSV values.

## Interpretation

The reported main quantity is internal spiking activity. Source CSVs may also include weighted operation counts for diagnostic purposes. Device energy and device inference latency require measurements on the corresponding hardware and runtime.
