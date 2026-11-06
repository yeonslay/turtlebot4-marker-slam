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
