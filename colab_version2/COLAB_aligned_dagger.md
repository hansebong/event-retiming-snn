동일 프로토콜로 VGG와 SimpleNet을 다시 학습하는 새 실험

이번에는 추가 teacher 진단을 반복하지 않고 선택기를 실제로 다시 학습한다. 아직 개선된 실험 수치를 측정한 것은 아니다. 로컬 검증은 로직 검증용 작은 fixture에 대한 것이며 Gesture 성능 결과가 아니다.

중요한 조건 변경: 아래 레시피는 두 모델 모두 source_cap=0이다. 기존 원시 이벤트의 목적지 추가 상한 1을 구현한 방법이 아니다. 현재 모델별 리사이즈 count 프레임에서 이동하며 목적지 유입은 제한하지 않고, ±4도 각 단계의 현재 시각 기준이다. 이 실험 결과를 기존 cap 1 논문 설정의 개선 결과라고 보고하면 안 된다. 피해자 구조, 체크포인트, 클린 bilinear 전처리와 입력 스케일은 유지한다.

공통 설정과 변경 사항:

- 두 모델 모두 SynOps 목적 teacher를 사용한다. 사용자가 측정한 직접 teacher 비교를 바탕으로 두 모델에서 발화와 SynOps를 함께 늘리는 출발점으로 정한 것이다. VGG의 cap 0 재학습 성능을 미리 가정하지 않는다.
- ρ 0.1/0.2/0.3, s4, ±4, alpha 1, source cap 0을 teacher·DAgger 방문·SPO+·검증·평가에서 공유한다.
- 예산은 이미지마다 세 값 중 하나를 순환 배정한다. 각 이미지의 4단계 중간 상태 모두에 teacher 라벨을 만든다. 각 이미지에서 세 예산을 모두 실행하는 것은 아니다.
- base는 학습 이미지 400개, DAgger 방문은 그중 200개다. prefix 기록은 각각 이미지당 4개다. 기존 SynOps/거리 제한 없는 라벨이나 기존 선택기 가중치를 섞지 않는다.
- 학습용 검증 이미지 16개를 먼저 분리한다. 같은 원본 이미지의 clean/visited 상태가 학습과 검증으로 나뉘지 않는다. 이 신규 학습은 처음부터 시작하므로 과거 선택기의 샘플 분할과 섞이지 않는다.
- 선택기에 rho, 단계 진행률, 계획상 남은 예산 비율을 추가 global 특징으로 준다.
- 30 epoch씩 base와 DAgger를 학습한다. 5 epoch마다 그리고 처음/마지막 epoch에 실제 s4 공격으로 검증한다. 평균 스파이크 비율에서 예산 증가 시 감소량을 뺀 점수로 체크포인트를 선택한다. 평평한 곡선에는 감소 패널티가 없으므로 엄격한 단조 증가를 보장하는 기준은 아니다.
- DAgger의 초기 후보로 base를 유지하므로 DAgger 후보가 검증 점수를 개선하지 못하면 base 가중치를 남긴다. 최종 테스트에서의 비감소를 보장한다는 뜻은 아니다.
- teacher 수집은 BPTT를 사용하고, 학습된 선택기의 검증·최종 공격에는 피해자 BPTT를 사용하지 않는다. 최종 결과 측정용 forward는 별도로 센다.

준비: `run_aligned_dagger.py`를 내려받고 현재 Colab에서 아래 셀을 실행한다. 업로드 창에서 그 파일을 선택하면 된다. 기존 diagnose_retiming.py는 수정하지 않는다.

```python
from google.colab import files
from pathlib import Path
import subprocess
import sys
import shutil

CODE = Path("/content/drive/MyDrive/spikeattack/spikeattack/spikeattack/colab_version2")
DATA_ROOT = "/content/data"
CKPT_ROOT = CODE / "nmnist_dvsgesture_shd/nmnist_dvsgesture_shd/dvsgesture"
OUT = CODE / "runs_aligned_cap0_v1"

uploaded = files.upload()
assert len(uploaded) == 1, "run_aligned_dagger.py 하나를 선택해 주세요."
_, content = next(iter(uploaded.items()))
text = content.decode("utf-8-sig")
assert "aligned-dagger-v1" in text and "def run_model(" in text

script = CODE / "run_aligned_dagger.py"
backup = CODE / "run_aligned_dagger.before_update.py"
if script.exists() and script.read_bytes() != content and not backup.exists():
    shutil.copy2(script, backup)
script.write_bytes(content)

for path in [CODE / "retiming.py", CODE / "victim.py", CODE / "selector.py",
             Path(DATA_ROOT), CKPT_ROOT / "spiking_vggsnn/checkpoint_max.pth",
             CKPT_ROOT / "simplenet/checkpoint_max.pth"]:
    assert path.exists(), str(path)

BASE = [
    sys.executable, str(script),
    "--data_root", DATA_ROOT,
    "--checkpoint_root", str(CKPT_ROOT),
    "--out_root", str(OUT),
    "--models", "vgg,simple",
    "--device", "cuda", "--T", "16",
    "--source_cap", "0", "--objective", "synops",
    "--rhos", "0.1,0.2,0.3", "--steps", "4", "--max_dt", "4",
    "--n_collect", "400", "--n_dagger", "200",
    "--n_val", "16", "--epochs", "30", "--val_every", "5",
    "--batch_size", "1",
]
subprocess.run(BASE + ["--stage", "fit"], cwd=CODE, check=True)
```

진행 순서는 VGG의 oracle 수집 → base 학습 → visited 수집 → DAgger 학습이며, 그다음 SimpleNet에서 같은 순서를 실행한다. Drive에 많은 prefix 파일을 저장하므로 작업량은 기존 단일 상태 학습보다 많다. 어느 정도 걸리는지는 측정하지 않았으며 시간을 단정하지 않는다.

중단된 경우에는 CODE, CKPT_ROOT, OUT과 같은 BASE 인자를 다시 설정하고 동일한 fit 명령을 실행한다. 완료한 수집 단계·학습 단계는 건너뛰고, 진행 중 수집은 원자적으로 저장한 prefix부터 이어가며, 학습은 마지막 완료 epoch부터 이어간다. 설정·소스·피해자 체크포인트가 바뀌면 기존 라벨을 재사용하지 못하게 검사한다. 그 경우 새 OUT 폴더를 사용한다. 기존 논문 결과 폴더에는 쓰지 않는다.

학습 종료 후 선택된 체크포인트의 검증 결과를 본다.

```python
import pandas as pd
import torch

tables = []
for model in ["vgg", "simple"]:
    folder = OUT / model / "dagger"
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    log = pd.read_csv(folder / "validation.csv")
    selected = log[log["epoch"] == checkpoint["epoch"]].copy()
    selected.insert(0, "model", model)
    tables.append(selected)

display(pd.concat(tables, ignore_index=True)[[
    "model", "epoch", "rho", "n", "selection_score", "monotonic_drop",
    "mean_spike_ratio", "mean_synops_ratio", "mean_adv_ok", "mean_rho_eff",
]])
```

먼저 이 검증 표로 실제 발화 증가와 두 모델의 예산별 경향을 평가한다. 개선을 미리 가정하지 않는다. 손실 감소만으로 성공이라고 판단하지 않는다.

프로토콜과 체크포인트를 확정한 뒤 테스트는 별도 명령으로 실행한다.

```python
subprocess.run(BASE + ["--stage", "evaluate"], cwd=CODE, check=True)

for model in ["vgg", "simple"]:
    print(model)
    display(pd.read_csv(OUT / model / "test" / "summary.csv"))
```

최종 테스트는 기본 264장이다. 테스트 출력을 덮어쓰지 않는다. 새 체크포인트는 추가 context 특징을 요구하므로 기존 attack_eval.py에 best.pt 경로만 넣어 실행하면 안 된다. 이 runner의 evaluate 단계를 사용한다.

두 모델의 성능이 같은 크기로 증가하거나 모든 예산에서 엄격하게 증가한다고 보장할 수 없다. 이 코드는 확인된 학습·공격 불일치를 줄이고 source cap 0이라는 공통 후보 설정을 실제로 학습·검증하기 위한 것이다. 원래 이벤트 단위의 목적지 상한을 유지하는 논문 방법을 원한다면 별도 공통 raw-event 이동 구현과 재평가가 여전히 필요하다.
