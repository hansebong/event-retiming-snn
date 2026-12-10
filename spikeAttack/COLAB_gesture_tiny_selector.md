# Gesture tiny selector (TA: amortized dest, state-aware features)

Drive? ?? ??? ?? ? ?????.

- `dest_selector.py`
- `collect_oracle_dest.py`
- `train_dest_selector.py`
- `run_gesture_tiny_selector.py`
- `attack_plif_temporal_sparse_cifar10dvs.py`
- `plif_state_score.py`

??:

1. TRAIN?? Adaptive oracle dest ?? ?? (backward? ????)
2. 1? `v^-`, spike, tau, event? ???? tiny 1D CNN ??
3. TEST ??? `dest_policy=selector` ? ??? **backward 0**

`plif_oldsplit_swapp` / clean acc ~0.97 ?? validate? ??? ??? ??? `--skip_collect` ?? ? ?? ?? ???.

---

## Smoke (?? ? ??)

TRAIN 20??? ?? ???, ?? ?? TEST 20?? ?????.

```python
import os
os.chdir(os.environ["SPIKEATTACK_DIR"])

!python run_gesture_tiny_selector.py \
  --plif_root "$PLIF_ROOT" \
  --data_root "$DATA_ROOT" \
  --checkpoint "$CKPT" \
  --smoke \
  --epochs 20 \
  --reloc_ratio 0.05 \
  --out_root results_gesture_selector_smoke
```

? ?:

- collect: `eval_split=train`, `labeled_loc` > 0
- train: `selector params` ?? ?, `dest_acc`? epoch?? ????
- attack: `dest_policy=selector`, `n_backward=0`, `n_forward=5`
- Spike?? random(-0.39%) / S_t(??)?? ???, oracle(+2.54%)? ??? ????
- `mean_t_src` / `dest_hist` (? ???? ??? ???)

?? CSV: `results_gesture_selector_smoke/rho_selector.csv`

??? ?? ? ??? ?? ???:

```python
!python run_gesture_tiny_selector.py \
  --plif_root "$PLIF_ROOT" \
  --data_root "$DATA_ROOT" \
  --checkpoint "$CKPT" \
  --smoke \
  --skip_collect --skip_train \
  --selector_ckpt results_gesture_selector_smoke/dest_selector.pt \
  --out_root results_gesture_selector_smoke
```

??? **train**??? ????. test? collect ?? ???.
