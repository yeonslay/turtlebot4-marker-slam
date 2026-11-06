# TurtleBot4 SLAM · 마커 탐색

Ubuntu 24.04 / ROS 2 Jazzy에서 온라인 SLAM으로 지도를 만들며 ArUco 마커 3개를
탐지·접근하고 ID·좌표를 저장합니다. 학습 모델이나 사전 정답 지도를 사용하지 않습니다.

## 구현 구조

- `src/`: 탐색·주행·마커 인식·기록, 환경 생성·실험·평가 및 테스트
- `resources/`: 미션·환경 설정, ROS launch, RViz, Dockerfile
- `script/`: 컨테이너 시뮬레이션 실행·검증 스크립트
- `package.xml`, `setup.py`, `setup.cfg`: ROS 패키지 등록·빌드 설정

`resources/osp_project`는 빈 파일이지만 ROS 패키지 등록에 필요합니다.
교안·인쇄 자료·실험 보고서(`docs/`, `VALIDATION.md`), 실험 결과(`run/`),
배포본(`releases/`), 보관본(`archive/`)은 로컬에만 보관하며 Git에서 제외합니다.

## 빌드·테스트

ROS 2 Jazzy가 설치된 Ubuntu 24.04에서 실행합니다.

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
ROS_DOMAIN_ID=86 python3 -m pytest -q
```

시뮬레이션은 `resources/Dockerfile`의 Jazzy 환경을 사용합니다. `script/`는
프로젝트가 `/work`로 마운트된 컨테이너를 전제로 합니다. 실행은 A6000 GPU 0을
사용하며, 시뮬레이션 ROS 도메인 85와 테스트 도메인 86을 분리합니다.

## 미션 실행

로봇과 PC의 ROS_DOMAIN_ID·RMW·시간 동기화를 맞추고 RGB, camera_info, scan,
odom 및 TF가 수신되는지 확인합니다. 토픽 이름은 미션 YAML에서 설정합니다.

```bash
source /opt/ros/jazzy/setup.bash
source run/install/setup.bash
ros2 launch osp_project mission.launch.py \
  config:="$PWD/resources/mission_r14_candidate.yaml" \
  output_directory:="$PWD/run" use_sim_time:=false rviz:=true
```

시뮬레이션에서는 `use_sim_time:=true`를 사용합니다. `rviz:=true`는 launch를
실행한 컴퓨터에서 RViz를 엽니다. 원격 서버의 창이 로컬 PC로 자동 전달되지는 않습니다.
실제 미션 시작 서비스와 준비 상태는 `resources/mission.launch.py`, `src/mission.py`를 참고하세요.

## 설정과 현재 상태

- `mission.yaml`: 기존 기본 설정
- `mission_r14_candidate.yaml`: 최신 r14 후보, 실기 제한은 실제 경과 600초
- `demo_boxes_walls.yaml`: 벽·상자 마커 실험 환경
- `demo_simulation.yaml`: 사진·도면 기반 방·책상 환경
- `experiments.yaml`: 고정 seed별 재현 조건

r14의 최초 B/C/D는 모두 성공했지만, 2026-11-06 같은 정책·seed로 재시험한 결과
B는 600초에 2/3(상자 마커 누락), C는 300.816초에 3/3, D는 240.683초에 3/3입니다.
세 시험 모두 지도·검출 좌표 저장과 최종 정지는 통과했습니다. B는 상자 근처를 지나도
마커 부착 면의 정면 관측 범위에 들어가지 못했습니다. 현재 후보는 최종 안정화 버전이 아닙니다.
재현 라벨은 `bw_r14_b_edge_repeat`, `bw_r14_c_repeat_20261106`,
`bw_r14_d_repeat_20261106`이며, 시간은 시뮬레이션 ROS 시간입니다.
서버의 `run/HANDOFF_PAUSE`가 있으면 실험 실행이 차단됩니다. 이번 재시험을 위해
기존 일시정지는 해제했으며, 각 시험 종료 시 실험 컨테이너는 정지합니다.

## 미채택 실험: 물체 면 재관측

`improve-face-revisit` 브랜치에서 2026-11-06 GPU 0 재시험을 진행했습니다.
새 옵션은 기본 비활성 상태이며 기존 r14 후보를 대체하지 않습니다.

| 정책 | B (벽2·상자1) | C (상자3) | D (벽1·상자2) |
|---|---|---|---|
| r15: 미관측 면 대기 시간 우선 | 1/3, 600초 실패 | 미실행 | 미실행 |
| r16: 대기 시간 × 이동·관측 효용 | 1/3, 600초 실패 | 3/3, 475.731초 | 3/3, 460.414초 |
| r17: 가까운 물체의 다음 면 순회 | 1/3, 600초 실패 | 미실행 | 미실행 |

시간은 ROS 시뮬레이션 기준입니다. 다섯 시험 모두 지도·검출 좌표 저장과 최종 정지는
통과했지만, B의 상자 ID 7을 찾는 대신 벽 ID 15/32를 놓쳤습니다. r16의 C/D도 기존
300.816/240.683초보다 느려졌습니다. 따라서 새 정책은 성능 개선으로 채택하지 않았습니다.
r17은 새 순회가 4회 실행됐고 같은 물체에서 순회 시작이 5회 기록됐습니다. 물체별
짧은 순회 제한만으로는 전체 방의 구역별 관측 순서를 보장하지 못했습니다.

구현 옵션은 `face_revisit_scheduler`, `face_revisit_cost_aware`,
`object_face_commitment`입니다. 대기열과 물체 순회는 효과 분리를 위해 동시 활성화를
허용하지 않습니다. `grounded_surface_coverage`가 필요하며, 새 계획은 최신 지도에서
도달 가능성을 재검사합니다. 계획별 진단은 결과 디렉토리의 `planning.jsonl`에 저장합니다.
최종 코드 테스트는 Jazzy 컨테이너에서 149개 통과했습니다. 실행한 조건만
`resources/experiments.yaml`에 보존하며 영상·상세 보고서는 Git에서 제외합니다.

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
