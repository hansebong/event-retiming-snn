# 저장된 capacity DAgger 기록으로 직접 선택 학습 비교

이 비교는 효과가 확인된 해결책이 아니다. 저장된 상태에서 선형 utility 비율이 높아도 실제 발화 증가는 낮다는 관찰을 바탕으로, 학습 목표와 선택기 표현을 함께 바꾸는 파일럿이다. 따라서 좋아져도 어느 변경이 원인인지는 추가 분리가 필요하다.

- 기존 capacity 파일럿의 oracle/visited 상태와 이미 저장된 gradient target을 재사용한다. 새로운 victim backward나 teacher 질의는 없다.
- 기존 선택기 몸통과 목적지 점수 출력을 유지하고, 출발 위치 우선순위를 보정하는 작은 1×1 헤드를 추가한다. 0 초기화하므로 시작 시 기존 capacity 선택과 같다.
- 저장된 target에 같은 capacity planner를 적용하여 출발 위치와 목적지 선택을 직접 지도한다. 이는 기존 DAgger 집계 데이터에서의 오프라인 추가 학습이며, 새 on-policy DAgger 수집 라운드는 아니다.
- VGG만 5 epoch를 비교한다. 기존 결과는 보존하고 새 폴더에 저장한다. epoch 0도 최종 선택 후보다.
- 각 epoch에서 기존 검증 16장에 대해 실제 스파이크/SynOps를 측정한다. 검증 데이터는 최종 테스트 264장과 다르다.
- 공격 시 선택기 4회, victim backward 0이다. 선택기 구조가 소폭 달라지므로 지연시간이 같다는 주장은 하지 않는다.
- capacity 규칙은 출발 voxel의 스텝별 제한이다. 원래 이벤트 기준 목적지 유입 cap 1이나 원래 시각 기준 ±4를 구현한 것으로 해석하면 안 된다.

## 1. 새 파일 업로드

`finetune_plan_heads.py` 한 파일을 다운로드한 뒤 아래 셀에서 선택한다. 이름에 `(1)`이 붙어도 정상 파일명으로 설치한다. 기존 `run_aligned_dagger.py`, `check_capacity_cap.py`, `selector.py`, `victim.py` 등은 capacity 파일럿 실행 당시 버전이어야 한다.

```python
from pathlib import Path
from google.colab import files

CODE = Path('/content/drive/MyDrive/spikeattack/spikeattack/spikeattack/colab_version2')
uploaded = files.upload()
names = [name for name in uploaded if name.startswith('finetune_plan_heads') and name.endswith('.py')]
assert len(names) == 1, 'finetune_plan_heads.py 한 파일을 선택해 줘.'
script = CODE / 'finetune_plan_heads.py'
script.write_bytes(uploaded[names[0]])
assert 'direct-plan-heads-v1' in script.read_text(encoding='utf-8')
print('설치:', script)
```

## 2. 저장된 데이터로 5 epoch 실행

`PARENT`는 방금 audit한 capacity 파일럿의 출력 루트다. 아래 경로와 다르게 실행했다면 해당 경로만 맞춘다. 그 안에 `vgg/protocol.json`, `vgg/oracle`, `vgg/visited`, `vgg/dagger/best.pt`가 있어야 한다.

```python
import os
import subprocess
import sys

PARENT = CODE / 'runs_capacity_pilot_v1'
HEAD_OUT = CODE / 'runs_plan_heads_pilot_v1'
CKPT_ROOT = CODE / 'nmnist_dvsgesture_shd/nmnist_dvsgesture_shd/dvsgesture'
assert (PARENT / 'vgg/protocol.json').is_file(), f'capacity 파일럿 경로 확인: {PARENT}'
assert (PARENT / 'vgg/dagger/best.pt').is_file()

cmd = [sys.executable, '-u', str(CODE / 'finetune_plan_heads.py'),
       '--parent_root', str(PARENT), '--out_root', str(HEAD_OUT),
       '--checkpoint_root', str(CKPT_ROOT), '--data_root', '/content/data',
       '--model', 'vgg', '--device', 'cuda', '--stage', 'fit',
       '--epochs', '5', '--lr', '0.0005']
env = os.environ.copy()
env['PYTHONUNBUFFERED'] = '1'
process = subprocess.Popen(cmd, cwd=str(CODE), env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, bufsize=1)
print('저장된 기록으로 추가 학습 시작. PID:', process.pid, flush=True)
try:
    for line in process.stdout:
        print(line, end='', flush=True)
    result = process.wait()
    if result:
        raise RuntimeError(f'프로세스 종료 코드: {result}. 위 로그 확인.')
except KeyboardInterrupt:
    process.terminate()
    print('중단 요청을 보냈어. 재실행하면 마지막으로 저장된 epoch에서 재개해.', flush=True)
    raise
```

초기 검증 후 64개 기록마다 진행 로그가 나온다. `last.pt`는 epoch 종료 때 저장되므로 epoch 도중 중단하면 그 epoch는 다시 실행한다. 새 파일이나 설정으로 바꿨다면 기존 출력 대신 새 `HEAD_OUT`을 쓴다.

## 3. 전후 실제 발화 확인

```python
import pandas as pd
import torch

folder = HEAD_OUT / 'vgg'
best = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
log = pd.read_csv(folder / 'validation.csv')
before = log[log.epoch == 0].assign(stage='추가 학습 전')
after = log[log.epoch == best['epoch']].assign(stage='검증으로 선택한 가중치')
table = pd.concat([before, after], ignore_index=True)
table['스파이크 증가(%)'] = (table.mean_spike_ratio - 1) * 100
table['SynOps 증가(%)'] = (table.mean_synops_ratio - 1) * 100
display(table[['stage', 'epoch', 'rho', '스파이크 증가(%)', 'SynOps 증가(%)', 'mean_adv_ok']])
display(pd.read_csv(folder / 'training.csv'))
```

`move_overlap`는 저장된 학습 상태에서 teacher와 같은 출발·목적지로 옮긴 양의 겹침이다. 학습 중 변화하는 가중치로 평균낸 값이며, 검증 발화 증가와 같지 않다. 실제 개선 판단은 위 전후 검증표로 한다. 최종 테스트는 이 비교가 끝나고 설정과 가중치를 고정한 뒤 별도로 실행한다.

새 `best.pt`에는 source head가 포함되므로 예전 `attack_eval.py`에 바로 넣지 않는다. 이 스크립트의 평가 경로를 사용한다.
