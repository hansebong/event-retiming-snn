# Gesture: State-aware dest (no backward) vs Gradient oracle

Drive? ?? ??? **?? ???/???**? ? ?????.

- `attack_plif_temporal_sparse_cifar10dvs.py`
- `plif_state_score.py`
- `run_gesture_state_aware.py`
- `plif-snn/models.py`

??? `api:plif_oldsplit_swapp` ? `clean_acc ? 0.97` ? ??? ???.
`attack_script_rev: 2026-09-10-state-aware-st-v1` ??? ?????.

?? ?? dest? ????. ??? ?? mass-conserving move???.

| dest_policy | dest ?? | victim backward |
|---|---|---|
| `random` | ?? timestep | 0 |
| `state_aware` | 1? \(v^-, \tau,\) ATan \(S_t\) | 0 |
| `adaptive` | SpikeMax \(\nabla_X\) (oracle) | steps? |

---

## 0) Paths

??? ckpt / frames ??. CIFAR ckpt? ??? ???.

```python
from google.colab import drive
drive.mount("/content/drive", force_remount=False)
import os

BASE = "/content/drive/MyDrive/spikeattack/spikeattack/spikeattack"
SPIKEATTACK_DIR = os.path.join(BASE, "spikeAttack", "spikeAttack")
PLIF_ROOT = os.path.join(BASE, "plif-snn")
DATA_ROOT = os.path.join(BASE, "neuromorphic_datasets")
CKPT = os.path.join(BASE, "clean_PLIF_DVS128Gesture.pth")
if not os.path.isfile(CKPT):
    alt = os.path.join(BASE, "clean_PLIF_DVS128Gesture")
    if os.path.isfile(alt):
        CKPT = alt

os.chdir(SPIKEATTACK_DIR)
assert os.path.isfile("plif_state_score.py"), "upload plif_state_score.py"
assert os.path.isfile("run_gesture_state_aware.py")
assert os.path.isfile(CKPT), CKPT

os.environ.update(
    SPIKEATTACK_DIR=SPIKEATTACK_DIR,
    PLIF_ROOT=PLIF_ROOT,
    DATA_ROOT=DATA_ROOT,
    CKPT=CKPT,
)
print("CKPT:", CKPT)
```

```python
!pip -q install "spikingjelly==0.0.0.0.12" || pip -q install spikingjelly
```

---

## 1) Smoke (~20 samples, rho=5%)

?? ?? ????? ???. `state_aware` ?? `n_backward=0` ??? ???.

```python
import os
os.chdir(os.environ["SPIKEATTACK_DIR"])

!python run_gesture_state_aware.py \
  --plif_root "$PLIF_ROOT" \
  --data_root "$DATA_ROOT" \
  --checkpoint "$CKPT" \
  --smoke \
  --ratios 0.05 \
  --out_root results_gesture_state_aware_smoke
```

? ?:

- validate: `Using PLIF-matched Gesture frames` / `plif_oldsplit_swapp` / `clean_acc` ~ 0.97
- `dest_policy=state_aware` debug: `n_backward=0`
- `dest_policy=adaptive` debug: `n_backward=10` (steps=10)
- Spike? : random < state_aware ? adaptive ?? ??? ????.

?? CSV: `results_gesture_state_aware_smoke/state_aware_vs_oracle.csv`

---

## 2) n~100, rho=5% (??? 1?)

smoke? ????:

```python
!python run_gesture_state_aware.py \
  --plif_root "$PLIF_ROOT" \
  --data_root "$DATA_ROOT" \
  --checkpoint "$CKPT" \
  --n100 \
  --ratios 0.05 \
  --out_root results_gesture_state_aware_n100_rho005
```

oracle(`adaptive`)? ?? ?? ????. ?? `state_aware`? ???:

```python
!python run_gesture_state_aware.py \
  --plif_root "$PLIF_ROOT" \
  --data_root "$DATA_ROOT" \
  --checkpoint "$CKPT" \
  --n100 --ratios 0.05 \
  --methods state_aware \
  --skip_validate \
  --out_root results_gesture_state_aware_n100_rho005
```

---

## 3) ??? rho sweep

smoke / n100 rho=0.05 ? ?? ???:

```text
--ratios 0.04,0.05,0.06,0.10,0.12
```

CIFAR10-DVS? ? Gesture ??? ?? ??? ????.
