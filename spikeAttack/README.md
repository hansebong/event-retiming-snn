# spikingNN-adversarial-attack
FGSM and PGD adversarial attack on Spiking Neural Network (SNN).
Run command:
```
./run_script.sh
```

# ANN checkpoints
[VGG5 CIFAR10](https://purdue0-my.sharepoint.com/:u:/g/personal/ssharmin_purdue_edu/EcRvZeiWBmdElUJ7azUBy8YBx1LajuLWItWavLHR1iH35w?e=0lY8q8)

# SNN checkpoints
[VGG5 CIFAR10](https://purdue0-my.sharepoint.com/:u:/g/personal/ssharmin_purdue_edu/Ee6dzyQKZbNNgjZUlNtkh30ByUdWtXzHG6Mma3niIDOq4w?e=15e739)

# Citation
The method used for generating gradient-based adversarial attack from SNN is described in this [ECCV paper](https://arxiv.org/abs/2003.10399)

# Layer-wise effect analysis (CIFAR10)
Use the script below to compare clean vs adversarial spike counts per SNN layer.

```
python layerwise_spikeattack_analysis.py \
  --dataset CIFAR10 --arch VGG5 \
  --attack pgd --type wb --source snnbp --target snnbp \
  --epsilon 8 --eps_iter 2 --pgd_steps 7 \
  --batch_size 32 --num_batches 20 \
  --source_ckpt "PATH_TO_SOURCE_CHECKPOINT.pth" \
  --target_ckpt "PATH_TO_TARGET_CHECKPOINT.pth" \
  --out_csv layerwise_report.csv
```

`--num_batches -1` to use the full CIFAR10 test set.

**Stronger attack (larger per-layer spike deltas, lower accuracy):** add `--preset strong` (Linf 16/255, PGD steps ≥20) or `--preset extreme` (32/255, PGD steps ≥50). The script also prints **TOTAL spikes** = sum of per-layer `clean` / `adv` counts.

**Hybrid VGG16 (e.g. `snn_vgg16_cifar10_t100.pth`):** run `hybrid-snn-conversion/hybrid_layerwise_spikeattack_analysis.py`. To match the paper table on **L_inf in [0,1]** (ε=0.12, step=0.02, 75 steps):

```
cd hybrid-snn-conversion
python hybrid_layerwise_spikeattack_analysis.py --ckpt PATH.pth --architecture VGG16 \
  --data_root PATH --attack pgd --preset paper --batch_size 8 --num_batches -1 --out_csv out.csv
```

Gradient is still cross-entropy; the paper’s spike-increase curves use the SNN spike objective in the original `spikeAttack` code path.

Use a local CIFAR-10 copy (no download): pass `--data_root` to the folder that **contains** `cifar-10-batches-py`, or the parent of `CIFAR-10Dataset/cifar-10-batches-py` (nested layout is auto-detected).

Example (Windows):

```
python layerwise_spikeattack_analysis.py ... --data_root "C:\Users\you\...\CIFAR-10Dataset"
```
