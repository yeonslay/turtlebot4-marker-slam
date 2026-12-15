# 주행 보드

이 폴더에는 보드가 두 개 있습니다. `robot_board.py`는 실기 로봇 1대의 ROS 토픽을 보는 보드이고,
`sim_board.py`는 시뮬레이션 시험 여러 개를 시험 폴더의 기록으로 함께 보는 보드입니다(아래 절).

마커 미션의 상태, 지도·경로, RGB 카메라, 근접 LiDAR를 브라우저에서 약 1초마다 갱신합니다.
실기 실행과 함께 사용하는 방법은 [실기 가이드의 대시보드](../docs/hardware.md#대시보드)에 있습니다.

```bash
source /opt/ros/jazzy/setup.bash
python3 dashboard/robot_board.py                    # 읽기 전용, http://127.0.0.1:8766
python3 dashboard/robot_board.py --enable-control   # 시작·정지 버튼 포함
python3 dashboard/robot_board.py --sim              # 시뮬레이션(/clock 기준)
```

실기 노트북의 `tb4-dashboard.service`에서는 현재 상태에 맞는 버튼 하나를 보여줍니다. 준비 중이거나 정지 확인 중에는 안내 문구를 표시합니다.

- **유선 복구**는 LAN 경로와 `/odom`, `/scan`, RGB 수신을 확인합니다. 연결은 됐지만 센서 수신이 없으면 터미널에서 센서 서비스 재시작 여부를 묻습니다.
- **주행 준비**는 새 미션의 출발 위치에서 사용합니다. 시간 동기화를 검증하고 OAK-D의 RGB 프리뷰를 400×400, 15 FPS로 설정한 뒤 SLAM·Nav2·r32를 띄웁니다. r32가 꺼져 있어도 준비할 수 있습니다.
- **미션 시작**은 지도와 센서가 준비되면 활성화됩니다. **미션 종료**를 누르면 정지를 요청하고, 미션 상태에서 정지 확인을 볼 수 있습니다.

유선 복구와 시간 동기화 검증에는 저장소의 [`script/tb4_connect.sh`](../script/tb4_connect.sh)를 사용합니다.
실기 노트북에 설정한 `tb4-wired` NetworkManager 프로필, DDS 프로필(`~/yeon_ros2/tb4-fastdds-wired.xml`),
시간 동기화 스크립트(`~/tb4_timesync.sh`), `tb4-r32-wired.service`를 사용합니다.

지도 패널에서 **SLAM 지도**, **전역 비용 지도**, **로컬 비용 지도**를 전환합니다. 비용 지도에는
팽창 비용(1–98), 몸체 충돌 범위(99), 장애물(100)을 표시합니다. 각 지도 아래에서 수신 토픽, 좌표계,
격자 크기와 해상도, 로봇 위치의 셀 값을 확인할 수 있습니다. 로컬 비용 지도가 `odom` 좌표계로
발행되면 TF로 경로·목표·마커·주행 궤적을 해당 좌표계에 맞춥니다.

미션 상태·시간·충돌 감시는 상단, 현재 목표·마커별 진행 상황·센서 화면은 지도 옆에 표시합니다.
하단의 **주행·센서 진단**을 펼치면 탐색 후보 수, 비용 지도로 제외된 셀 수, 최근 주행 결과,
토픽별 수신 시각을 확인할 수 있습니다.

| 파일 | 내용 |
|---|---|
| `robot_board.py` | ROS 구독, 1초마다 그림 생성, HTTP 서버, 시작·정지 서비스 호출 |
| `board_core.py` | ROS 없이 도는 부분: 상태 문구, 마커·목표 요약, 요청 검사 |
| `board_render.py` | 지도와 근접 LiDAR 그림(OpenCV) |
| `web/` | 페이지(HTML, JS, CSS) |
| `test_board.py` | ROS 없이 도는 테스트(가짜 제어만 사용, 로봇을 움직이지 않음) |

구독 토픽은 `/osp/status`, `/map`, `/global_costmap/costmap`, `/local_costmap/costmap`, `/plan`,
`/scan`, `/oakd/rgb/preview/image_raw`, `/collision_monitor_state`, TF입니다.
호출(`--enable-control`일 때만): `/osp/start`, `/osp/stop`.

팀원 저장소 [peter010905/simul](https://github.com/peter010905/simul)의 `dashboard/robot_board.py`를
이 프로젝트에 맞게 옮겼습니다.

## 시뮬레이션 실험 보드 (`sim_board.py`)

병렬로 도는 시뮬레이션 시험을 시험마다 카드 한 장으로 실시간 표시합니다. 각 시험이 실행 중에 쓰는 파일만
읽으므로 ROS 연결이나 시험 컨테이너 접속이 필요 없고, 네트워크·ROS 도메인이 분리된 레인 N개를 한 화면에
모을 수 있습니다. 파이썬 표준 라이브러리만 씁니다.

```bash
python3 dashboard/sim_board.py --root ~/yeon/<실험 폴더>      # http://127.0.0.1:8780
```

- `--root`를 여러 번 주면 여러 폴더를 함께 봅니다. 생략하면 이 저장소의 `run/tuning_validation`을 봅니다.
  폴더 아래에서 `simulation_trace.jsonl`이 있는 시험 폴더를 5초마다 다시 찾으므로, 나중에 시작한 시험도 자동으로 나타납니다.
- 서버에서 띄우고 내 PC에서 볼 때는 SSH 포트 전달을 씁니다: `ssh -L 8780:127.0.0.1:8780 <서버>` 후
  `http://127.0.0.1:8780`.
- 진행 중·기록 멈춤(30초 넘게 갱신 없음)·종료 시험을 표시합니다. 종료된 시험은 최근 12시간 것만 보이고,
  **종료된 시험 모두**를 켜면 전부 보입니다(`--recent-hours`로 바꿈).

카드에는 정답 배치(벽·상자·마커, `scene.json`), 최신 SLAM 지도 스냅샷(30초마다), 지나온 길, 로봇, 현재 목표,
출발 위치를 그립니다. 마커는 발견 전·확정·접근 완료로 구분합니다. 아래에는 시뮬레이션 시간, 실제 경과 시간,
실시간 대비 속도, 마커 확정·접근 수, 주행 거리, 미션 상태, 목표 종류, RGB로 인정된 면 수, 범퍼 접촉 수가 있습니다.
카드를 누르면 큰 지도(목표 순번, 마우스를 올리면 좌표·마커·목표 정보), 마커 표, SLAM 지도 진행 그래프,
최근 상태 변화, 계획기 진단을 봅니다.

| 읽는 파일 (시험 폴더 기준) | 쓰는 곳 |
|---|---|
| `simulation_trace.jsonl` | 위치·상태·목표·확정 마커(초당 5회, `src/evaluate_sim.py`) |
| `scene.json` | 방·상자·마커의 정답 배치 |
| `map_progress.jsonl` | SLAM 지도 진행(30초마다) |
| `mission_results/*/latest.json`, `snapshot_*/map.pgm` | 미션 상태(접근 완료)와 최신 SLAM 지도 |
| `simulation_evaluation.json` | 종료 후 최종 평가와 지도↔정답 좌표 변환 |

종료 전에는 SLAM 지도 좌표를 출발 자세 기준으로 정답 좌표에 맞춥니다(SLAM이 출발 자세에서 지도를 시작하므로).
종료 후에는 평가 결과의 변환을 씁니다. 테스트는 `test_sim_board.py`이며 가짜 시험 폴더만 씁니다.

실물 보드 상단에 배터리 잔량, 충전 상태, 수신 경과 시간과 전류를 표시합니다. 배터리는
`/battery_state`, `/_do_not_use/battery_state` 중 최신 측정값을 사용하고 15초 이상 된 값에는 수신 지연을 표시합니다.
충전 상태가 미제공이면 독 접촉과 양의 충전 전류가 함께 확인된 경우 전류 기준 충전 중으로 표시합니다.
DDS 중계가 끊긴 환경에서는 `--battery-ssh ubuntu@192.168.185.3`으로 로봇 원본 센서의 SSH 보조 읽기를 켤 수 있습니다.
기존 SSH 키 인증과 로봇의 ROS Jazzy 환경을 사용하며 새 비밀번호 입력은 요구하지 않습니다.
