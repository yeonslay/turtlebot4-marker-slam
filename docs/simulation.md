# Gazebo 시뮬레이션 가이드

시뮬레이션은 ROS 2 Jazzy와 Gazebo를 사용합니다. 시험마다 시작 자세, 마커 위치, 책상·상자·의자 배치를
[실험 설정](../resources/experiments.yaml)에서 선택하고 시드로 재현합니다.

## 시험 컨테이너 준비

Docker와 NVIDIA Container Toolkit을 설정한 호스트에서 저장소 루트로 이동합니다. 호스트 쪽 실험 스크립트는
`python3-yaml`을 사용합니다.

```bash
sudo apt install python3-yaml
docker build -t osp-jazzy:local -f resources/Dockerfile resources
docker create --name osp-jazzy-gpu0 --gpus '"device=0"' --shm-size 2g \
  -v "$PWD":/work osp-jazzy:local sleep infinity
docker start osp-jazzy-gpu0
docker exec osp-jazzy-gpu0 bash script/validate_server.sh
```

## 배치와 시드 선택

```bash
bash script/run_trial.sh environment_3 7301
```

| 배치 | 환경 |
|---|---|
| `environment_1` | 책상과 상자·기둥이 있는 배치 |
| `environment_2` | 책상 긴 면에 돌출 정도와 각도가 다른 의자를 배치 |
| `environment_3` | 벽 쪽 의자와 착석자, 통로, 시드에 따른 마커·출발 위치 |
| `environment_sidewalls` | 양쪽 벽에 의자와 착석자를 둔 고정 배치 |

[`run_trial.sh`](../script/run_trial.sh)는 지정한 GPU 0 컨테이너를 주행별로 재시작합니다. 시뮬레이션 미션은
Gazebo `/clock` 기준으로 최대 600초 진행합니다. 호스트 경과 시간은 Gazebo 실시간 배율에 따라 달라집니다.

## 실험 결과

`run/tuning_validation/` 아래의 주행 폴더에 설정, 지도, 궤적과 `simulation_evaluation.json`이 저장됩니다.
시뮬레이션에서만 평가기가 실제 배치와 추정 결과를 비교합니다. 학습이나 탐색에 정답 위치를 주입하지 않습니다.

```bash
python3 dashboard/sim_board.py --root run/tuning_validation
```

[실험 보드](http://127.0.0.1:8780)에서 각 시험의 주행 경로와 지도, 마커별 결과를 확인할 수 있습니다.
