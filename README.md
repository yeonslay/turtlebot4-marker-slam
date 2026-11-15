# TurtleBot4 SLAM · 마커 탐색

Ubuntu 24.04 / ROS 2 Jazzy에서 온라인 SLAM으로 지도를 만들며 ArUco 마커 3개를
탐지·접근하고 ID·좌표를 저장합니다. 학습 모델이나 사전 정답 지도를 사용하지 않습니다.

처음 사용하는 경우 [clone·빌드](#빌드테스트) → [r32 실기 실행](#실기-실행-r32) 순서로
진행합니다. 구현 방식은 [현재 탐색 로직](#현재-탐색-로직-r32)에서 확인할 수 있습니다.

## 구현 구조

- `src/`: 탐색·주행·마커 인식·기록, 환경 생성·실험·평가 및 테스트
- `resources/`: 미션·환경 설정, ROS launch, RViz, Dockerfile
- `script/`: 컨테이너 시뮬레이션 실행·검증 스크립트
- `package.xml`, `setup.py`, `setup.cfg`: ROS 패키지 등록·빌드 설정

`resources/osp_project`는 빈 파일이지만 ROS 패키지 등록에 필요합니다.
교안·인쇄 자료·실험 보고서(`docs/`, `VALIDATION.md`), 실험 결과(`run/`),
배포본(`releases/`), 보관본(`archive/`)은 로컬에만 보관하며 Git에서 제외합니다.

## 빌드·테스트

ROS 2 Jazzy가 설치된 Ubuntu 24.04에서 실행합니다. 새 컴퓨터에서는 저장소에 접근 권한이
있는 GitHub 계정으로 기본 브랜치 main을 받아 프로젝트 루트로 이동합니다.

```bash
git clone https://github.com/yeonslay/turtlebot4-marker-slam.git
cd turtlebot4-marker-slam
```

```bash
sudo apt update
sudo apt install python3-colcon-common-extensions python3-numpy python3-scipy \
  python3-opencv python3-yaml python3-matplotlib python3-pytest \
  ros-jazzy-turtlebot4-desktop ros-jazzy-turtlebot4-navigation \
  ros-jazzy-cv-bridge ros-jazzy-message-filters ros-jazzy-nav2-bringup \
  ros-jazzy-slam-toolbox ros-jazzy-rviz2
source /opt/ros/jazzy/setup.bash
mkdir -p run && touch run/COLCON_IGNORE
colcon --log-base run/log build --base-paths . --build-base run/build --install-base run/install --symlink-install
source run/install/setup.bash
```

테스트는 선택 사항입니다. 실제 로봇이 연결되지 않은 별도 ROS 도메인에서 실행합니다.

```bash
ROS_DOMAIN_ID=86 python3 -m pytest -q
```

시뮬레이션은 `resources/Dockerfile`의 Jazzy 환경을 사용합니다. `script/`는
프로젝트가 `/work`로 마운트된 컨테이너를 전제로 합니다. 실행은 A6000 GPU 0을
사용하며, 시뮬레이션 ROS 도메인 85와 테스트 도메인 86을 분리합니다.

## 실기 실행 (r32)

`resources/mission_r32_hardware.yaml`은 시뮬레이션에서 검증한 r32 탐색·주행 설정을
사용하며, 제한 시간 600초는 실기에서 실제 경과 시간으로 계산합니다. 실제 로봇에서의
센서 연결과 주행 검증은 현장에서 진행합니다.

위 빌드를 마친 뒤 프로젝트 루트에서 실행합니다. 로봇과 PC의 `ROS_DOMAIN_ID`,
`RMW_IMPLEMENTATION`, 시스템 시간을 맞추고 `ros2 topic list -t`로 `/scan`, `/odom`,
`/oakd/rgb/preview/image_raw`, `/oakd/rgb/preview/camera_info`를 확인합니다. 로봇의
카메라·라이다 토픽 이름이 다르면 r32 YAML에서 실제 이름에 맞춥니다. RGB에서 마커가
보이고 2D 라이다가 마커 부착면을 관측할 수 있어야 합니다.

출발 전에 로봇을 정지시킨 상태에서 사전 점검을 실행합니다. 시뮬레이션에서는 성립하지만
실기에서는 달라질 수 있는 조건(시계·지연, 정지 시 오도메트리 잡음, 라이다 무효 빔, 카메라 보정,
마커 검출 가능 거리, 위험 감지)을 확인하며, `FAIL`은 임무가 시작되지 않거나 멈추는 조건입니다.
`--marker-size`에는 인쇄한 마커의 검은 사각형 한 변 길이(m)를 넣습니다.

```bash
python3 script/preflight.py --config resources/mission_r32_hardware.yaml --marker-size 0.15
```

점검이 마커 검출 거리가 `camera_observation_range`보다 짧다고 보고하면 r32 YAML의
`marker_size`에 같은 값을 넣습니다. 그러면 관측 거리와 접근 거리를 실제 카메라가 마커를
측정할 수 있는 거리 이내로 줄입니다. `health_grace`(기본 10초) 동안의 센서 끊김은 임무를
끝내지 않고 제자리에서 기다린 뒤 재개하며, 범퍼·낙하 등 위험 감지는 즉시 정지합니다.
도크는 라이다보다 낮아 보이지 않으므로 도크에서 0.5m 이상 떨어진 곳에서 출발합니다.

도크에서 나온 로봇을 지정된 출발 위치에 정지시킵니다. 이 launch가 새 SLAM과 Nav2를
시작하므로 같은 ROS 도메인에 이미 실행 중인 SLAM·Nav2가 있다면 종료합니다.

```bash
source /opt/ros/jazzy/setup.bash
source run/install/setup.bash
ros2 launch osp_project mission.launch.py \
  config:="$PWD/resources/mission_r32_hardware.yaml" \
  output_directory:="$PWD/run/r32_hardware" \
  use_sim_time:=false bringup:=true rviz:=true
```

같은 프로젝트 루트와 ROS 환경을 설정한 두 번째 터미널에서 준비 상태를 확인합니다. 아래 세 명령의 결과가
각각 `active [3]`, `success=True`, `state: READY`와 `readiness: null`이면 시작합니다.
준비가 안 됐다면 상태 메시지를 확인하고 로봇을 정지 상태로 둡니다.

```bash
source /opt/ros/jazzy/setup.bash
source run/install/setup.bash
ros2 lifecycle get /slam_toolbox
ros2 service call /lifecycle_manager_navigation/is_active std_srvs/srv/Trigger '{}'
ros2 topic echo /osp/status --once --qos-durability transient_local
```

```bash
ros2 service call /osp/start std_srvs/srv/Trigger '{}'
```

마커 3개를 확인·접근하거나 600초가 지나면 자동 종료합니다. 일찍 끝내려면 아래 정지
서비스를 호출하고, `/osp/status`에서 `FINISHED`와 `stop_confirmed: true`를 확인한 뒤
launch를 종료합니다. 새 실험은 출발 위치에서 정지한 뒤 launch부터 다시 시작합니다.

```bash
ros2 service call /osp/stop std_srvs/srv/Trigger '{}'
ros2 topic echo /osp/status --once --qos-durability transient_local
```

RViz에서 확정된 마커를 지도 위에 확인할 수 있습니다. `run/r32_hardware/<run_id>/latest.json`의
`snapshot`이 최종 저장 폴더를 가리킵니다. 그 폴더의 `map.pgm`, `map.yaml`, `markers.csv`가
지도와 마커 ID·좌표입니다. `markers.csv`의 좌표는 `map` 프레임 기준 미터 단위입니다.

실기 r32는 실행별 `drive_bag/`에 RGB·깊이 영상, 라이다, 오도메트리·IMU, 속도 명령,
바퀴 출력, 충돌 감시 상태, 경로·비용 지도·TF를 함께 기록합니다. 발행되지 않는 토픽은
샘플이 없으므로 `ros2 bag info`의 메시지 수를 확인합니다. ROS 환경에서 아래 명령으로
같은 실행 폴더의 `review/`에 영상과 시간순 센서 표를 만듭니다.

```bash
python3 script/review_drive.py run/r32_hardware/<run_id>/drive_bag
```

기본 설정은 깊이 장애물 입력을 쓰지 않으므로 스테레오 스트림 없이 출발할 수 있습니다. 깊이를
켠 경우에만, 로봇 재부팅으로 카메라가 RGB 전용 모드로 돌아가면 로봇을 정지시킨 상태에서 같은
ROS 도메인으로 `python3 script/enable_oakd_depth.py`를 실행한 뒤 r32를 준비합니다.

## 현재 탐색 로직 (r32)

로봇은 **주행하면서 지도를 갱신하고, 아직 보지 않은 곳을 고른 뒤, 마커를 발견하면
접근·측정**합니다. 이 흐름을 마커 세 개에 접근하거나 제한 시간에 도달할 때까지 반복합니다.

| 단계 | 사용하는 방식 | 구현 |
|---|---|---|
| 지도 작성 | SLAM Toolbox가 2D 라이다와 오도메트리로 점유 격자 지도와 지도상 로봇 자세를 만듭니다. | [ROS launch](resources/mission.launch.py) |
| 탐색 목표 선택 | 미지 영역의 경계와 미관측 벽·상자 면을 볼 수 있는 위치를 점수로 비교합니다. 안전하게 도달 가능한 후보를 골라 Nav2에 넘깁니다. | [목표 선택](src/core.py), [미션 제어](src/mission.py) |
| 주행 | 검증한 Jazzy 설정에서 Nav2의 NavFn이 전역 경로를 만들고 MPPI가 주변 장애물을 고려해 속도 명령을 계산합니다. | [ROS launch](resources/mission.launch.py) |
| 마커 측정 | OpenCV ArUco Original로 RGB의 ID와 방향을 읽습니다. 카메라 방향과 라이다가 본 부착면을 맞춰 거리를 얻고, ROS 좌표 변환으로 지도상 위치를 계산합니다. | [마커 인식](src/perception.py) |
| 결과 저장 | 확정된 마커를 RViz에 표시하고 지도와 마커 좌표를 저장합니다. | [기록](src/recorder.py), [저장 형식](src/storage.py) |

r32는 **관측·지도 확장 보상 ÷ 이동·회전·최근 방문 비용 + 벽 구역 가산점**으로 다음
목표를 고릅니다. 보상에는 카메라가 아직 관측하지 않은 면이 들어가고, 가산점은 이미 본
벽 구역과 멀리 떨어진 새 벽을 살피도록 돕습니다. 막힌 목표는 잠시 후보에서 제외합니다.

실기 설정은 라이다(깊이를 켠 경우 스테레오 깊이 포함)를 반영한 Nav2 비용 지도에서 출발점과 연결된 목표만
전송합니다. 일반 탐색 목표가 없으면 로봇 주변의 짧은 우회 목표를 찾습니다. 처음 우회하는
방향 기준 오른쪽을 우선하며, 오른쪽이 막히면 다른 방향도 확인합니다. 이동 없이 제자리
관측 회전을 두 번 시도한 뒤에는 다른 이동 목표를 찾습니다. Nav2는 주행 중 경로를 다시
계산하며, 연결된 목표를 찾지 못하면 미션을 정지합니다.

마커 방향만 보이면 안전한 빈 공간으로 짧게 이동해 다시 봅니다. 정지 상태에서 같은 ID의
일관된 거리·위치 표본이 5개 이상 모이면 좌표를 확정하고, 마커가 실제로 관측되는 상태에서
1.9m 이내에 들어오면 접근 완료로 기록합니다. 위치 정확도는 관측 당시 SLAM 자세에 영향을
받습니다.

시뮬레이션에서 고정 배치 B·C·D는 9회 모두 탐지·접근과 저장을 완료했습니다. 새 배치 네
곳 중 세 곳에서 첫 정상 주행을 완료했고, 남은 한 곳은 주행 정체로 실패한 뒤 같은 설정의
재실행에서 성공했습니다. 실기 설정은 현장 검증용입니다.

## 설정 파일

- `mission.yaml`: 기존 기본 설정
- `mission_r32_hardware.yaml`: 위 실기 절차에서 지정하는 r32 설정
- `mission_r14_candidate.yaml`: 기존 r14 비교용 설정
- `demo_boxes_walls.yaml`: 벽·상자 마커 실험 환경
- `demo_simulation.yaml`: 사진·도면 기반 방·책상 환경
- `experiments.yaml`: 고정 seed별 재현 조건

실기 설정 자체는 `bw_r32hw_b_preset`, `bw_r32hw_c_preset`, `bw_r32hw_d_preset`으로 시뮬레이션에서
검증합니다. `mission_config`로 r32 실기 YAML을 그대로 쓰고 제한 시간만 시뮬레이션 시간으로 재며,
`script/sim_depth_relay.py`가 시뮬레이션 깊이 영상을 실기 토픽 이름으로 중계합니다. 시뮬레이션
깊이에는 잡음이 없으므로 이 시험은 배선과 경로 선택을 검증할 뿐 실제 스테레오 잡음은 검증하지 않습니다.

2026-11-15 A6000 GPU0에서 실기 설정을 두 번 돌렸습니다. 시간은 시뮬레이션 ROS 시간입니다.

| 조건 | 정체 판정 수정 전 | 수정 후 |
|---|---|---|
| B | 3/3·375.3초·정체 8회 | 3/3·377.5초·정체 8회 |
| C | **2/3·571.9초 `no_safe_route`**·정체 16회 | 3/3·404.7초·정체 6회 |
| D | 3/3·256.8초·정체 5회 | 3/3·257.4초·정체 4회 |

수정 전 정체 29건 대부분은 Nav2가 경로 쪽으로 제자리 회전하는 동안 발생했습니다. 실기 설정은
사전 정렬 회전을 생략하므로 그 회전이 주행 액션 안에서 일어납니다. 이제 회전 중에는 정체 판정을
미루되 `translation_stall_timeout`의 두 배까지만 허용합니다. 조건별 1회 실행이라 C의 개선을
이 수정의 효과로 단정할 수 없고, 회전 없이 멈춘 정체의 원인은 아직 확인하지 못했습니다.
같은 배치의 시뮬레이션 설정(r32 B/C/D, 정체 0회, 225.8/523.1/227.3초)보다 정체가 많습니다.

### 깊이 장애물 입력 비교 (2026-11-15)

같은 실기 설정에서 깊이 입력만 바꿔 비교했습니다. 조건별 1회 실행입니다.

| 조건 | B | C | D |
|---|---|---|---|
| 깊이 켬(잡음 없음) | 3/3·377.5초 | 3/3·404.7초 | 3/3·257.4초 |
| 깊이 끔 `bw_r32hw_*_nodepth` | 3/3·189.6초 | 3/3·537.8초 | 3/3·264.8초 |
| 깊이 켬+잡음 `bw_r32hw_*_noisydepth` | 0/3·21.8초 | 0/3·17.4초 | 0/3·28.6초 |

잡음 조건 세 번 모두 로봇이 0.1m 이하로 움직인 뒤 `no_safe_route`로 끝났습니다. B에서 성분을 나누면
거리 잡음(σ=0.015·z²)만으로는 3/3·333.3초로 통과했고, 임의 깊이 이상치는 화소의 0.03%만 있어도
0.5m 이동 후 86.1초에 `no_safe_route`로 끝났습니다. 깊이 층은 `mark_threshold: 0`이라 점 하나가
장애물이 되고, 이상치가 전역 비용 지도에서 로봇을 둘러싸 연결된 목표가 사라집니다.
잡음 모델은 `script/sim_depth_relay.py`의 가정이며 실제 OAK-D를 보정한 값이 아닙니다.

이 결과에 따라 r32 실기 YAML의 기본값은 `depth_obstacle_topic: ''`(깊이 끔)입니다. 비용 지도 층,
충돌 감시 입력, 변환 노드, 상태 검사와 기록 준비 조건이 함께 빠지고 라이다만으로 주행하므로,
라이다 높이에서 보이지 않는 낮은 장애물은 피하지 못합니다. 깊이를 쓰려면
`depth_obstacle_topic: /osp/depth_obstacles`로 바꾸고, 로봇을 세운 상태에서 `script/preflight.py`가
보고하는 깊이 점 수가 빈 바닥에서 0에 가까운지 먼저 확인합니다. 위 표의 깊이 켬 조건은
시험 정의에서 이 값을 명시해 재현합니다.

<details>
<summary>이전 실험 기록과 Git 관리</summary>

## r14 재시험 기록 (2026-11-06)

r14의 최초 B/C/D는 모두 성공했지만, 2026-11-06 같은 정책·seed로 재시험한 결과
B는 600초에 2/3(상자 마커 누락), C는 300.816초에 3/3, D는 240.683초에 3/3입니다.
세 시험 모두 지도·검출 좌표 저장과 최종 정지는 통과했습니다. B는 상자 근처를 지나도
마커 부착 면의 정면 관측 범위에 들어가지 못했습니다.
재현 라벨은 `bw_r14_b_edge_repeat`, `bw_r14_c_repeat_20261106`,
`bw_r14_d_repeat_20261106`이며, 시간은 시뮬레이션 ROS 시간입니다.
서버의 `run/HANDOFF_PAUSE`가 있으면 실험 실행이 차단됩니다. 이번 재시험을 위해
기존 일시정지는 해제했으며, 각 시험 종료 시 실험 컨테이너는 정지합니다.

## 실험 브랜치: 구역 순회와 미관측 면

`improve-region-sweep`에서 2026-11-06 A6000 GPU 0으로 B/C/D를 네 정책씩,
총12회 실행했습니다. **B/C/D를 모두 통과한 새 정책은 아직 없습니다.**
새 옵션은 기본 비활성이며, 기존 운영 설정을 대체하지 않습니다.

| 정책 | B (벽2·상자1) | C (상자3) | D (벽1·상자2) |
|---|---|---|---|
| r18 구역 순회 | 3/3·493.1초 | 3/3·506.2초 | 2/3·600.1초 |
| r19 구역 내부 상자 면 우선 | 3/3·183.6초 | 3/3·548.8초 | 2/3·600.1초 |
| r20 새 면 발생 시 구역 갱신 | 3/3·333.0초 | 2/3·600.2초 | 3/3·551.2초 |
| r21 미시도 면은 반복 제한에서 구분 | 3/3·212.9초 | 2/3·600.1초 | 2/3·600.0초 |

표의 수는 확정·접근한 마커 수이며 모두 동일합니다. 시간은 ROS 시뮬레이션 시간입니다.
12회 모두 지도·검출 좌표 저장과 최종 정지는 통과했고 범퍼 접촉 기록은0회입니다.
지도 품질은 별도 평가로, r20 D 경계 정밀도88.4%, r21 D 86.6%가 내부90% 기준에
못 미쳤습니다. r21 D는 검출된 ID15의 위치 오차71.8cm도 확인됐습니다.
r19 C는 위치 오차49.8cm로 내부50cm 기준에 가까웠습니다.

B는 이번 네 정책에서 성공했지만 기존 r14의 C/D 성공 시간300.8/240.7초에 비해
느려지거나 실패했습니다. 서로 다른 정책의 단일 실행 결과이므로 재현성이나 통계적
성공률을 입증하지 않습니다. 조건별 가장 좋은 실행을 골라 전체 성공으로 간주하지 않습니다.

누락의 중심 원인은 가까이 지나간 물체의 실제 마커 부착 면을 관측하지 못한 것입니다.
지도 확장 이후 새로 관측 가능한 면이 생겨도 이미 방문한 구역이 뒤로 밀렸고,
구역 안의 면 우선순위·새 면 갱신·면별 재시도 구분을 추가해도 전체 순회 지연이 남았습니다.
마지막에는 이동·관측 시간 예산 때문에 후보가 제외됐습니다. 방문 시도를 카메라 관측
완료로 취급하지는 않지만, 구역 방문 횟수만으로 필요한 면의 빠른 관측을 보장하지 못했습니다.

옵션은 `region_sweep`, `region_size`, `region_object_priority`,
`region_refresh_faces`, `region_face_budget`입니다. 구역은 센서 기반 SLAM 지도에서
생성하며 정답 지도·마커 위치를 사용하지 않습니다. `grounded_surface_coverage`가 필요하고,
기존 `face_revisit_scheduler`/`object_face_commitment`와 구역 순회의 동시 사용은 허용하지
않습니다. 선택 목표는 최신 지도에서 도달 가능성을 다시 검사합니다.
계획 진단은 `planning.jsonl`, 실행 조건은 `bw_r18_*_region_sweep`부터
`bw_r21_*_region_sweep`까지 `resources/experiments.yaml`에 보존했습니다.

이전 `improve-face-revisit`의 r15/r16/r17도 B 실패 및 C/D 지연으로 미채택했습니다.
최종 Jazzy 컨테이너 테스트157개 통과. 영상·원본 로그·상세 보고서는 Git에서 제외하며,
로컬 `run/region_sweep_20261106/REPORT.md`와 `docs/LATEST_RESULTS.md`에 기록했습니다.

## 실험 브랜치: r14 기반 제한 재관측

2026-11-07 `improve-r14-bounded-revisit`에서 A6000 GPU 0으로11회 비교했다.
초기 r22는 B에서 이미 마커를 찾은 상자를 재관측해1/3로 종료했다.
r23은 **이미 확인한 물체의 추가 재관측을 제외하고, 기존 미확인 상자 관측 목표를 보호**한다.

| 조건 | r14 대조 | r23 제한 재관측 | r23 과제·지도 품질 |
|---|---:|---:|---|
| B 벽2·상자1 | 452.6초 | 423.5초 | 통과 |
| C 상자3 | 317.1초 / 반복397.5초 | 415.5초 / 반복293.8초 | 모두 통과 |
| D 벽1·상자2 | 391.9초 | 343.1초 | 통과 |

r23 네 실행 모두3개 확정·접근, 지도·좌표 저장·정지 통과. 최대 마커 오차3.3/5.6/7.7cm,
C 반복13.1cm. C 두 실행 평균은 r14 357.3초, r23 354.6초로 비슷하지만,
표본이 적어 통계적 비열등성이나 우위를 입증하지 않는다. B에서만 추가 재관측1회가
실행됐고 C/D는0회이므로 빠른 결과를 모두 재관측 효과로 해석할 수 없다.
**기본은 r14 유지, r23은 후보로 보존한다.**

새 옵션 `face_revisit_bounded`는 기본false. 실험에서는 기존 scheduler와 함께
age180초·quota6을 사용한다. 300초 이후이고 마커 진전 없이90초가 지났을 때만 검토하며,
최대2회·간격90초, 경로4.5m 이하·기존보다 추가1.5m 이하·효용60% 이상으로 제한한다.
`30 + 경로/0.10` 예약 합90초 제한은 실제 총 우회시간의 보장은 아니다.
일반 r14의 관측과 RGB/마커 접근은 유지하고 실제 카메라 관측만 완료로 기록한다.
정답 지도/마커 위치를 계획에 입력하지 않는다.

Jazzy 테스트161개 통과. 재현 라벨 `bw_r23_b_guarded`, `bw_r23_c_guarded`,
`bw_r23_d_guarded`, `bw_r14_c_repeat_r23`, `bw_r23_c_repeat_guarded`.
원본·영상·11회 상세 비교는 Git에서 제외한 `run/r14_bounded_revisit_20261107/REPORT.md`
및 `comparison.json`에 보존했다. 다음 검증은 B/D 반복과 새로운 시작 seed 비교가 필요하다.

## 새 시작·마커 배치 비교와 반복 정체 수정

2026-11-07 A6000 GPU0에서 새 seed5111~5114로14회 임무를 완료했다.
r14/r23 각각4조건 비교 후 실패를 분석해 r24 2회, 최종 r25 4회를 실행했다.
**r14 3/4, r23 3/4, r25 4/4조건에서 마커3개 확정·접근 및 지도/좌표 저장·정지를 통과했다.**
r25는4회 모두 별도의 내부 지도 품질 검사도 통과했다.

| 조건 | r14 | r23 | r25 |
|---|---|---|---|
| 1 상자3 | 3개·502.9초 | 2개·600초 실패 | 3개·501.8초 |
| 2 벽1·상자2 | 0개·600초 실패 | 3개·394.5초 | 3개·413.6초 |
| 3 벽2·상자1 | 3개·597.7초 | 3개·595.3초 | 3개·465.9초 |
| 4 벽1·상자2 | 3개·420.3초 | 3개·406.1초 | 3개·378.2초 |

r14 조건2는 실제3cm만 움직이고 가까운 목표를457회 관측했다. 격자 경로 길이 대신
실제 직선거리0.4m 이상인 이동 관측 목표를 고르도록 수정했다(r24).
그러나 r24 조건1에서 같은 제자리 관측을 반복해1개로 실패했다.
r25는 최근8회 관측 중 위치0.25m·방향0.2rad 이내인 동일 look의 연속 선택을 제한한다.
다른 관측 후 재시도는 가능하며, 카메라 증거 없는 면을 관측 완료로 처리하지 않는다.
공통 수정은 현재 코드에 반영했고 재관측 옵션의 기본false는 유지한다.

r23 조건1은 마지막 상자 정면을 못 보고 지도 정합도 나빠졌다. 정합 저하는 재관측
개입 이전부터 발생했으며, 이번에 SLAM 알고리즘을 바꾸지는 않았다.
r25 최대 마커 위치 오차는 조건별10.9/6.4/12.4/20.0cm였다.
각조건1회로 일반화나 통계적 우위는 미검증이다. 특히 조건2는 r23보다19.1초 느렸다.

조건3 최초 배치는 기둥이 마커 일부를 가려 사전검사에서 제외하고 종이 전체 폭의
가시성을 검사하도록 생성기를 수정했다. 수정 배치를 두 버전에 동일하게 적용했다.
r25 조건2 최초 실행은 Nav2 초기화 실패로 임무 시작 전에 종료돼 동일 설정으로 재시작했다.
이 두 준비 실패는14회 임무 성공률에 포함하지 않으며 증거는 보존했다.

Jazzy163개 테스트 통과. r25 구현 커밋35785f7, 브랜치 improve-r14-bounded-revisit.
재현 라벨은 `bw_r25_var1_s5111`, `bw_r25_var2_s5112_retry`,
`bw_r25_var3_s5113`, `bw_r25_var4_s5114`다.
원본·영상·전체 비교는 Git에서 제외한 `run/r14_r23_varied_20261107/REPORT.md`와
`comparison.json`에 있다. 다음 검증은 동일조건 반복과 이전 B/C/D 회귀 확인이다.

## r25 회귀와 r26 후보 재검증 (2026-11-08)

A6000 GPU0에서 r25 4조건을 반복/회귀하고 r26 후보를 C/B에서 검증해 총6회 임무를 완료했다.

| 정책 | 5111 반복 | B | C | D |
|---|---|---|---|---|
| r25 | 3/3·450.6초 | 3/3·399.2초 | **2/3·600.1초 실패** | 3/3·270.9초 |
| r26 후보 | 미실행 | **1/3·600.0초 실패** | 3/3·500.2초 | 미실행 |

6회 모두 지도/CSV 저장·최종 정지·내부 지도 품질은 통과했다. 마커 누락은 별도 실패다.
r25 C는 ID32 상자의 부착 면을 정면 관측하지 못했고, 초반 이동 정체 후 재관측이 늦어졌다.
r26은 미확인 상자 면의 조기 재관측을 허용했지만 새 조기 개입은 C/B 모두0회였다.
C 성공은 변경 활성화 전 ID32 검출을 포함하고 B는 먼 벽 마커 구역을 누락했다.
경로가 초반부터 달라 수정의 개선/악화 인과효과나 통계적 우위를 입증하지 못했다.

**r26은 미채택하고 로컬/서버를 r25로 복원했다. r25도 모든 배치 성공을 보장하지 않는다.**
r26 후보 Jazzy164개, 복원 후163개 테스트 통과. 기본 재관측 옵션은 기존처럼 비활성이다.
미실행 r26 D/5111 라벨은 제거했다. r26 재현에는 실행 당시 source 스냅샷이 필요하다.
원본 영상·로그·6회 상세 결과·r26 patch는 Git에서 제외한
`run/r25_regression_20261107/REPORT.md`, `comparison.json` 및 각 실행 폴더에 보존했다.
후속 과제는 정체 후 미관측 면 재접근과 먼 미관측 구역까지의 시간 배분이다.

## Git 관리

저장소: https://github.com/yeonslay/turtlebot4-marker-slam (비공개)

```bash
git clone https://github.com/yeonslay/turtlebot4-marker-slam.git
cd turtlebot4-marker-slam
git switch -c improve-marker-search
# 수정·검증 후 실제 변경 파일을 지정합니다.
git diff
git add src/mission.py resources/mission_r14_candidate.yaml
git diff --cached
git commit -m "Improve marker search"
git push -u origin improve-marker-search
```

기본 브랜치는 `main`입니다. Linux 호환성을 위해 LF 줄바꿈과 셸 실행 권한을 관리합니다.
영상·로그·ZIP은 커밋에 포함하지 않습니다. 비공개 저장소를 복제하려면 GitHub 인증이 필요합니다.


## r29 단순 탐색 비교 (2026-11-08)

탐색 목표를 전역 단일 점수로 고르는 r29를 구현하고 A6000 GPU0에서 B·C·D를 완료했다.
마커 확정·접근 개수는 **r25 3/2/3 → r29 2/1/1**로 떨어졌다. 3조건 모두 지도·CSV 저장과 정지 및 내부 지도 품질 검사는 통과했다.
외곽 벽을 먼저 도는 동안 상자 마커 부착 면에 충분히 접근하지 못했다. **r29는 기본 정책으로 채택하지 않았고 기존 정책을 유지한다.**
실험 옵션은 `simple_exploration: true`, 라벨은 `bw_r29_b_simple`, `bw_r29_c_simple`, `bw_r29_d_simple`이다.
로컬158개/Jazzy165개 테스트 통과. 자세한 비교와 한계는 로컬 `docs/LATEST_RESULTS.md`와 `run/r29_simple_20261108/REPORT.md`에 기록했다.


## r30 단일 점수 보정 (2026-11-08)

단순 탐색 구조를 유지하며 한 시야의 벽 보상을 제한하고 작은 물체의 미관측 면 보상을 높였다.
회전된 얇은 벽을 상자로 가중하지 않도록 물체 크기 판정도 보정했다. 별도 우선순위/강제 재방문 상태는 추가하지 않았다.
A6000 GPU0에서 동일 배치 B·C·D를 완료했다.

| 조건 | r25 확정·접근 | r30 확정·접근 | r30 시간 | 지도·CSV 저장 |
|---|---:|---:|---:|---|
| B | 3개 | 1개 | 600.010초 | 정상 |
| C | 2개 | 3개 | 460.130초 | 정상 |
| D | 3개 | 3개 | 285.839초 | 정상 |

r29의 0/3 성공에서 r30 2/3 성공으로 개선됐다. C의 상자 ID32 누락을 해결했으나 B의 벽 마커 2개가 누락됐다.
D는 r25보다14.9초 느리고 최대 좌표 오차가8.89→32.90cm로 증가했다. **r30은 기본 정책으로 미채택하며 기존 r25 경로를 유지한다.**
로컬161개/Jazzy168개 테스트 통과. 라벨은 `bw_r30_b_balanced`, `bw_r30_c_balanced`, `bw_r30_d_balanced`이다.
옛 r29 점수식은 `ee8771e` 또는 당시 소스 스냅샷으로 복원해야 한다. 같은 seed도 주행 타이밍까지 고정하지 않으며 이번 비교는 조건별 소수 실행이다.
자세한 분석과 검증은 로컬 `docs/LATEST_RESULTS.md` 및 `run/r30_balanced_20261108/REPORT.md`에 기록했다.


## r32 먼 미관측 벽 구역 보정 (2026-11-08)

r30의 단일 전역 점수에 카메라 관측 완료 벽 패치와의 거리로 계산한 신규성 가산점(최대0.09)을 더했다.
가산점은 이동 시간으로 다시 나누지 않으며 기존 시간 예산/안전/실패 위치 제외/상자 보상을 유지한다. 별도 목표 덮어쓰기나 상태는 추가하지 않았다.
첫 r31 B 파일럿은1개로 실패했고, 수정한 r32를 A6000 GPU0에서 B·C·D 동일 소스로 검증했다.

| 조건 | r30 확정·접근/시간 | r32 확정·접근/시간 | 지도·CSV 저장 |
|---|---|---|---|
| B | 1개 / 600.010초 | 3개 / 425.922초 | 정상 |
| C | 3개 / 460.130초 | 3개 / 477.432초 | 정상 |
| D | 3개 / 285.839초 | 3개 / 242.175초 | 정상 |

최종3조건 모두 과제와 내부 지도 품질 검사를 통과했다. C/D의 탐지·접근 성공은 유지했으나 C는17.3초 느리고 최대 좌표 오차가6.55→28.73cm로 커졌다.
D는43.7초 빨라졌고 최대 오차가32.90→18.98cm로 감소했다. 이번 소수 실행 결과를 모든 배치/실제 로봇 성공 보장으로 해석하지 않는다.
로컬162개/Jazzy169개 테스트 통과. 최종 라벨은 `bw_r32_b_wall_utility`, `bw_r32_c_wall_utility`, `bw_r32_d_wall_utility`이다.
공용 하드웨어 기본 YAML은 그대로이며 각 실험은 `simple_exploration: true`를 사용한다. 옛 r30은 `4cd2761`, r31은 파일럿 소스 스냅샷으로 재현한다.
자세한 검증은 로컬 `docs/LATEST_RESULTS.md` 및 `run/r32_wall_utility_20261108/REPORT.md`에 기록했다.

</details>
