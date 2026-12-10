기존 학습 결과를 이용한 이동·발화 진단 안내

업데이트 안내: 기본 selector 모드는 이전과 같다. `--modes teacher_synops,teacher_spikes`로 teacher 진단도 지원하며, teacher 모드는 피해자 BPTT를 사용한다. 그 실행은 별도 `COLAB_teacher_spikes.md`를 따른다. 아래 설명은 기본 selector 모드에 해당한다.

`diagnose_retiming.py`만 기존 Colab의 `colab_version2` 코드 폴더에 추가하면 된다. 기존 `retiming.py`, `victim.py`, 학습 코드, 가중치를 수정하지 않는다. 단일 선택기의 greedy s4 경로만 지원한다. 검증형 공격이나 앙상블 결과를 이 실행과 동일한 설정으로 간주하면 안 된다.

기존 데이터와 체크포인트를 읽어 새 진단 측정을 수행한다. 데이터 합성, 선택기 학습, teacher BPTT는 하지 않는다. 출력은 기존 결과와 다른 새 폴더에 저장한다. 실행한 측정만 CSV로 기록하며 이 안내에는 예상 성능값을 넣지 않았다.

아래 셀의 네 경로를 현재 SimpleNet 공격에서 사용한 실제 경로로 바꾼다. CODE는 `attack_eval.py`가 있는 폴더이며, SELECTOR는 피해자 체크포인트가 아니라 학습한 SimpleNet용 선택기 파일이다. `gesture_simple_max`와 `gesture_vgg_count4` 결과 폴더 이름만으로 선택기 파일 위치를 알 수는 없다.

```python
from pathlib import Path
import subprocess
import sys

CODE = Path("/content/colab_version2")  # 실제 attack_eval.py 폴더
DATA_ROOT = "기존 --data_root 경로"
CHECKPOINT = "기존 SimpleNet --checkpoint 경로"
SELECTOR = "기존 SimpleNet --selector 경로"

for path in [CODE / "diagnose_retiming.py", CODE / "retiming.py",
             Path(DATA_ROOT), Path(CHECKPOINT), Path(SELECTOR)]:
    assert path.exists(), str(path)

def run_diagnosis(out_dir, n):
    command = [
        sys.executable, str(CODE / "diagnose_retiming.py"),
        "--dataset", "DVS128Gesture", "--data_root", DATA_ROOT,
        "--checkpoint", CHECKPOINT, "--selector", SELECTOR,
        "--device", "cuda", "--T", "16", "--alpha", "1",
        "--rhos", "0.1,0.2,0.3", "--steps", "4",
        "--max_dt", "4", "--max_per_voxel", "1",
        "--split", "test", "--n", str(n), "--workers", "0",
        "--check_equivalence", "--out_dir", out_dir,
    ]
    subprocess.run(command, cwd=CODE, check=True)

# 첫 샘플로 파일 경로·모델 호환성·기존 공격과의 일치를 확인한다.
# 이 확인 실행으로 모델의 전체 경향을 판단하지 않는다.
run_diagnosis("/content/diagnose_simple_smoke", 1)
```

정상 종료하면 같은 설정으로 기존 전체 테스트를 진단한다.

```python
run_diagnosis("/content/diagnose_simple_full", 264)
```

VGG에서는 CHECKPOINT와 SELECTOR를 기존 VGG 공격 때의 경로로 바꿔서 새 출력 폴더로 실행한다. 피해자 구조, 입력 스케일, 프레임 캐시 설정은 기존 `build_victim`과 `make_dataset`을 그대로 사용한다. SimpleNet에서 `run.json`의 input_scale과 관찰 모듈이 기존 설정과 맞는지 확인한다. VGG에서도 같은 확인을 한다.

재실행할 때 이미 존재하는 출력 폴더는 덮어쓰지 않는다. 다른 새 폴더 이름을 지정한다. 학습 코드가 실행 중인 커널과 모듈 캐시가 섞이지 않게 별도 Python 프로세스로 실행한다.

결과 확인 셀:

```python
import pandas as pd

OUT = Path("/content/diagnose_simple_full")
summary = pd.read_csv(OUT / "summary.csv")
steps = pd.read_csv(OUT / "step_summary.csv")
layers = pd.read_csv(OUT / "layer_summary.csv")

display(summary[[
    "rho", "n", "mean_clean_ok", "mean_adv_ok", "mean_spike_ratio",
    "mean_synops_ratio", "mean_rho_eff", "mean_gross_fraction",
    "mean_unspent_total", "mean_capacity_limited_steps",
]])
display(steps[[
    "rho", "step", "mean_requested", "mean_source_capacity",
    "mean_selected", "mean_unspent", "mean_capacity_limited",
    "selected_over_requested_agg", "mean_gross_fraction", "mean_rho_eff_after",
    "mean_spike_ratio_clean", "mean_synops_ratio_clean",
]])
display(layers[layers.after_step == 4][[
    "rho", "kind", "layer", "module", "mean_input_delta", "mean_output_delta",
    "mean_input_ratio_clean", "mean_output_ratio_clean",
]])
```

결과를 읽는 기준:

- `steps.csv`는 각 샘플의 원본 기록이고 `step_summary.csv`는 단계별 평균이다. 평균만 보고 모든 샘플에서 같은 제한이 발생했다고 판단하지 않는다.
- `requested`는 원래 retime이 해당 단계에서 요청한 이벤트 이동 수다. `source_capacity`는 현재 출발 칸과 cap으로 가능한 총량이며 cap 1에서는 이벤트가 있는 출발 voxel 수와 같다. `selected`는 원래 계획의 이동 개수 합이다. `unspent`가 생기고 `capacity_limited`가 켜지면 그 단계의 출발 용량 부족을 직접 확인한 것이다.
- `gross_fraction`은 단계들을 합쳐 선택한 이동 수를 입력 count 총합으로 나눈 값이다. 동일 이벤트 재이동도 포함될 수 있으므로 고유 이벤트 이동률이 아니다. `rho_eff_after`는 최종 히스토그램의 순이동 비율이다. 둘의 차이가 크면 이동이 순변화로 남지 않은 것이다. 이 기록만으로 재이동과 상쇄를 각각 정확히 분해할 수는 없다.
- 선택량이 계속 늘지만 순이동은 늘지 않으면 이동 상쇄·재이동을 점검한다. 순이동까지 늘지만 발화가 정체되면 층별 발화 전달과 선택기 품질을 본다. 이 경우에도 구조만의 원인이라고 확정하지 않는다.
- `layers.csv`와 `layer_summary.csv`에서 `after_step=0`은 클린, 나머지는 해당 단계 이동 뒤의 측정이다. `kind=lif`의 output_sum이 발화 수다. `kind=pool`의 input/output_sum은 신호값 합이며 평균 풀링 뒤의 소수를 발화 횟수로 부르면 안 된다.
- MaxPool의 입력 발화 증가가 출력 증가로 이어지지 않는지, VGG의 어느 LIF에서 증가·감소가 나타나는지 본다. 풀링은 출력 크기를 바꾸므로 입력 합과 출력 합 자체의 비율을 다른 구조와 직접 비교하지 말고, 같은 모듈의 클린 대비 변화와 절대 변화량을 확인한다.
- `selected_negative_gain`은 선택기가 예측한 음수 이득의 이동 수다. 실제 스파이크나 SynOps 감소를 증명하지 않는다. `spike_delta_step`과 `synops_delta_step`은 실제 피해자 측정의 단계별 변화다.
- 비율 분모가 0이면 NaN으로 저장한다. 조용한 층의 경우 절대 변화량을 확인한다. summary의 `mean_spike_ratio`는 샘플별 비율의 평균이고 `spike_ratio_agg`는 전체 합의 비율이므로 서로 구분한다.
- `summary.csv`의 최종 정확도·비율·rho_eff가 같은 샘플·설정의 기존 결과와 맞는지 먼저 확인한다. 맞지 않으면 체크포인트, 선택기, 입력 설정, 샘플 순서와 코드 버전부터 확인한다. `run.json`에 실행 설정과 소스 해시를 남긴다.

실행 비용에 관하여: 공격은 원래처럼 단계마다 피해자 상태 forward와 선택기 forward를 수행하고 피해자 backward는 없다. 마지막 이동 결과 측정을 위한 피해자 forward가 추가된다. `--check_equivalence`는 각 예산의 첫 샘플에서 원래 공격을 다시 실행해 최종 입력이 완전히 같은지 검사하므로 별도 forward가 추가된다. 이 추가 비용은 samples.csv에 구분해 기록한다. hook·통계 계산도 있으므로 이 진단 실행을 기존 공격의 지연 시간으로 보고하지 않는다.

처음 공유할 파일은 두 모델의 `summary.csv`, `step_summary.csv`, `layer_summary.csv`, `run.json`이다. 특정 샘플을 조사할 때 `steps.csv`, `layers.csv`를 함께 본다. 이 측정은 현상 진단용이며 테스트 결과로 재학습 설정이나 체크포인트를 고르지 않는다.
