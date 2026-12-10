# CIFAR10-DVS DAgger (Colab)

`colab_version2`? ??? ???. ??? 10GB? ?? ??? ???.
**1? ?(Adaptive ?=0.05)? ?? ??? ??? ???.** SynOps? +2%? ? ?? ?? ??? ?? ?? ???.

---

## 0) ?? / ??

```python
from google.colab import drive
drive.mount("/content/drive", force_remount=False)

import os, glob, torch

cands = [
    "/content/drive/MyDrive/colab_version2",
    "/content/drive/MyDrive/tiny_selector/colab_version2",
    "/content/drive/MyDrive/spikeattack/spikeattack/spikeattack/colab_version2",
]
CODE = next((p for p in cands if os.path.isfile(os.path.join(p, "run_cifar_colab.py"))), None)
assert CODE, "colab_version2 ??? ? ??. Drive?? run_cifar_colab.py ??? ?????."

data_cands = [
    "/content/drive/MyDrive/spikeattack/spikeattack/spikeattack/neuromorphic_datasets",
    "/content/drive/MyDrive/neuromorphic_datasets",
]
DATA_ROOT = next((p for p in data_cands if os.path.isdir(p)), None)
if DATA_ROOT is None:
    hits = glob.glob("/content/drive/MyDrive/**/neuromorphic_datasets", recursive=True)
    DATA_ROOT = hits[0] if hits else None
assert DATA_ROOT, "??? ??? ? ??. DATA_ROOT? ?? ????."

CKPT = os.path.join(CODE, "runs/victim_cifar/checkpoint_max.pth")
assert os.path.isfile(CKPT), CKPT
assert os.path.isdir(DATA_ROOT), DATA_ROOT
print("CODE     ", CODE)
print("DATA_ROOT", DATA_ROOT)
print("CKPT     ", CKPT)
print("listdir DATA_ROOT", os.listdir(DATA_ROOT)[:20])
print("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

os.chdir(CODE)
os.environ.update(CODE=CODE, DATA_ROOT=DATA_ROOT, CKPT=CKPT)
```

```python
!pip -q install tonic "spikingjelly==0.0.0.0.12"
```

---

## 1) Adaptive-10, ?=0.05, n=100, cap=1  ? ?? ? ?

```python
import os
os.chdir(os.environ["CODE"])

!python run_cifar_colab.py --data_root "$DATA_ROOT" --stage adaptive_005
```

?? ? `adaptive_s10 SynOps`? ???.

- **+? % ??**?? teacher? ? ???. 2???.
- **+1% ?? / 1.00 ??**? DAgger? ???? ???.

??? `runs/cifar/adaptive_rho0p05/summary.csv`

---

## 2) Adaptive-10, ?=0.2 (1?? ??? ??)

```python
import os
os.chdir(os.environ["CODE"])

!python run_cifar_colab.py --data_root "$DATA_ROOT" --stage adaptive_02
```

---

## 3) DAgger ?? (1?? ??? ??, ? ??)

path-avg teacher 400?:

```python
import os
os.chdir(os.environ["CODE"])
!python run_cifar_colab.py --data_root "$DATA_ROOT" --stage collect_path
```

selector ??:

```python
import os
os.chdir(os.environ["CODE"])
!python run_cifar_colab.py --data_root "$DATA_ROOT" --stage train_path
```

DAgger ?? 200?:

```python
import os
os.chdir(os.environ["CODE"])
!python run_cifar_colab.py --data_root "$DATA_ROOT" --stage collect_dagger
```

DAgger selector ??:

```python
import os
os.chdir(os.environ["CODE"])
!python run_cifar_colab.py --data_root "$DATA_ROOT" --stage train_dagger
```

---

## 4) ?? ?: s4 / s32 / Adaptive-1 / Adaptive-10

```python
import os
os.chdir(os.environ["CODE"])
!python run_cifar_colab.py --data_root "$DATA_ROOT" --stage attack_005
```

```python
import os
os.chdir(os.environ["CODE"])
!python run_cifar_colab.py --data_root "$DATA_ROOT" --stage attack_02
```

?? `runs/cifar/atk_dagger_rho0p05/summary.csv` ? `atk_dagger_rho0p2/summary.csv`
