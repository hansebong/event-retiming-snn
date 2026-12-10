스파이크 목적 teacher 비교 실행

이번 단계는 재학습 전에 현재 이동 규칙에서 어떤 점수장이 실제 전체 발화를 늘리는지 확인한다. 기존 선택기, SynOps 목적의 직접 기울기 teacher, 전체 스파이크 목적의 직접 기울기 teacher를 같은 샘플과 예산에서 비교한다. 두 teacher는 모두 매 단계 현재 입력에서 기울기를 다시 구하는 Adaptive-s4다. 기존 학습 데이터의 Adaptive-5 path-average teacher 라벨을 재현하는 실행은 아니다.

업데이트한 `diagnose_retiming.py`를 Colab 코드 폴더의 같은 이름 파일에 교체한다. 다른 실험 소스와 체크포인트는 바꾸지 않는다. 기본 모드는 여전히 selector이며, 이전 단일 선택기 명령도 동작한다. 새 출력에는 mode 열이 추가된다.

아래는 사용자가 알려 준 VGG 경로다. DATA_ROOT는 기존 데이터 루트 값을 재사용한다.

```python
from pathlib import Path
import subprocess
import sys

CODE = Path("/content/drive/MyDrive/spikeattack/spikeattack/spikeattack/colab_version2")
CHECKPOINT = str(CODE / "nmnist_dvsgesture_shd/nmnist_dvsgesture_shd/dvsgesture/spiking_vggsnn/checkpoint_max.pth")
SELECTOR = "/content/runs/gesture_vgg_count4/sel_dagger.pt"

assert "DATA_ROOT" in globals(), "DATA_ROOT에 기존 데이터 루트를 설정해 주세요."
for path in [CODE / "diagnose_retiming.py", Path(DATA_ROOT), Path(CHECKPOINT), Path(SELECTOR)]:
    assert path.exists(), str(path)

help_text = subprocess.check_output(
    [sys.executable, str(CODE / "diagnose_retiming.py"), "--help"],
    cwd=CODE, text=True,
)
assert "--modes" in help_text, "Colab의 diagnose_retiming.py를 최신 파일로 교체해 주세요."

def compare_teachers(n, out_dir):
    subprocess.run([
        sys.executable, str(CODE / "diagnose_retiming.py"),
        "--dataset", "DVS128Gesture", "--data_root", str(DATA_ROOT),
        "--checkpoint", CHECKPOINT, "--selector", SELECTOR,
        "--modes", "selector,teacher_synops,teacher_spikes",
        "--device", "cuda", "--T", "16", "--alpha", "1",
        "--rhos", "0.1,0.2,0.3", "--steps", "4",
        "--max_dt", "4", "--max_per_voxel", "1",
        "--split", "train", "--n", str(n), "--workers", "0",
        "--check_equivalence", "--out_dir", out_dir,
    ], cwd=CODE, check=True)

# 기존 샘플 하나로 정상 실행과 기록을 먼저 확인한다.
compare_teachers(1, "/content/teacher_vgg_smoke")
```

정상 종료 후 같은 설정에서 학습 분할의 소수 샘플을 비교한다. 아래 n은 실행량을 제한하기 위한 설정이며 예상 실험 결과가 아니다.

```python
compare_teachers(32, "/content/teacher_vgg_train32")
```

이 샘플들은 train split의 앞부분이다. 이전 선택기 학습에서 보지 않은 별도의 검증 집합이라는 보장은 없으며, 작은 진단 결과를 전체 테스트 성능으로 보고하면 안 된다. 이번 비교는 teacher 탐색의 반응을 확인하는 용도다. 이후 학습과 체크포인트 선택에는 별도로 고정한 학습용 검증 샘플을 사용하고 최종 테스트를 분리해야 한다.

결과 셀:

```python
import pandas as pd

OUT = Path("/content/teacher_vgg_train32")
s = pd.read_csv(OUT / "summary.csv")
display(s[[
    "mode", "rho", "n", "mean_clean_ok", "mean_adv_ok",
    "mean_spike_ratio", "mean_synops_ratio", "mean_rho_eff",
    "mean_gross_fraction", "mean_unspent_total",
    "mean_victim_backward", "mean_selector_forwards",
]])

# 각 칸은 측정 후 CSV에서 읽은 값이다. 값이 1보다 크면 발화 증가다.
display(s.pivot(index="rho", columns="mode", values="mean_spike_ratio"))
```

mode 해석:

- selector: 기존 DAgger 선택기, 공격 단계의 피해자 backward 없음.
- teacher_synops: 기존 synops_grad와 같은 SynOps 목적의 직접 기울기로 이동을 고르는 Adaptive-s4. 단계마다 피해자 backward를 사용한다.
- teacher_spikes: WorkloadMeter가 센 전체 LIF 발화 합을 직접 미분하는 Adaptive-s4. 분류기 LIF가 있는 모델에서는 그것도 포함한다. 단계마다 피해자 backward를 사용한다.

전체 스파이크를 클린 값으로 나누는 상수 정규화만으로는 단일 샘플의 기울기 순위가 바뀌지 않는다. 이번 변화의 핵심은 SynOps에서 전체 스파이크로 목적 자체를 바꾸는 것이다. 보고 지표는 기존과 같이 클린 대비 비율이다.

비교 결과를 해석하는 기준:

- teacher_spikes가 실제 전체 발화 증가를 더 잘 만들면, 그 목적의 라벨과 동일한 제약으로 DAgger를 재학습할 근거가 생긴다. 여기서 성공한 직접 기울기 계획을 작은 선택기가 재현할 수 있는지는 별도로 검증해야 한다.
- teacher_synops도 강하지만 기존 selector가 약하면, 현재 선택기와 학습·공격 분포의 차이를 우선 검토한다. 단, 이번 직접 teacher와 기존 path-average teacher는 같은 알고리즘이 아니므로 모방 오차만의 효과로 단정할 수는 없다.
- 두 teacher 모두 약하면, 현재 greedy 계획과 surrogate teacher의 한계를 먼저 검토한다. 구조적으로 불가능하다는 증거는 아니다.
- 어느 경우에도 두 모델에서 같은 증가율이나 예산별 엄격한 증가를 보장하지 않는다.

SimpleNet도 CHECKPOINT와 SELECTOR를 해당 모델의 기존 경로로 바꾸고 새 출력 폴더에서 동일하게 실행한다. DATA_ROOT와 나머지 설정은 유지한다. 기존 진단에서 확인한 SimpleNet의 출발 용량 제한은 이번에도 그대로 남는다.

이번에는 현재 구현의 출발 voxel당 cap 1과 각 단계 현재 시각 기준 ±4를 그대로 유지한다. 목적지 유입 상한이나 원래 시각 기준의 누적 이동 제약으로 교정한 실험이 아니다. 입력 해상도·정규화·피해자 구조도 바꾸지 않는다. 목적 비교가 끝나면 의도한 공격 제약을 확정하고 teacher·DAgger·검증·공격 전체에 함께 반영해야 한다.

teacher 실행 비용을 backward 0 공격 결과로 보고하면 안 된다. 최종 측정과 첫 샘플의 equivalence 확인에 드는 추가 forward/backward도 samples.csv에 분리해 기록한다. 진단용 hook과 동기화 때문에 실행 시간 역시 원래 공격의 지연 시간으로 쓸 수 없다.
