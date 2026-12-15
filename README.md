<h1 align="center">TurtleBot4 Marker SLAM</h1>

<p align="center">
  처음 보는 실내를 자율 탐색하며 지도를 만들고, ArUco 마커 세 개를 찾아 접근합니다.
</p>

<p align="center">
  국민대학교 운영체제의 실제 2조 · TurtleBot4 · ROS 2 Jazzy
</p>

<p align="center">
  <a href="#실기-시연">실기 시연</a> ·
  <a href="#설치와-실행">설치와 실행</a> ·
  <a href="#동작-방식">동작 방식</a> ·
  <a href="#저장소-구성">저장소 구성</a>
</p>

## 실기 시연

2026년 12월 15일 자율주행스튜디오에서 사전 지도 없이 출발해 **4분 43.43초**에 세 마커를 모두 확정하고
접근했습니다. 최종 지도와 좌표를 저장한 뒤 정지를 확인했습니다.

<p align="center">
  <img src="docs/assets/studio-map.png" width="420" alt="시연에서 저장한 최종 SLAM 지도에 실제 주행 경로와 마커 ID 1, 2, 3을 표시한 그림">
</p>
<p align="center">
  <sub>파란 선은 주행 경로, 원은 근거리 관측 지점, 사각형은 마커 추정 위치입니다.</sub>
</p>

| 마커 | 확정·접근 완료 | 지도 좌표 (x, y) |
|---|---:|---:|
| ID 2 | 1분 02.43초 | (5.216, 0.026) m |
| ID 1 | 2분 00.43초 | (−0.874, 9.538) m |
| ID 3 | 4분 43.43초 | (−0.140, −5.254) m |

주행 거리 47.36m는 오도메트리 기준입니다. 지도 해상도는 한 칸에 5cm입니다.

## 동작 방식

**LiDAR로 지도를 작성하고, RGB로 마커가 붙은 면을 확인합니다.** 탐색기는 지도 경계의 프런티어와 아직
카메라로 보지 않은 벽·상자 면을 다음 관측 후보로 비교합니다. Nav2가 최신 비용 지도에서 주행 경로를 만듭니다.

```mermaid
flowchart LR
    L["2D LiDAR · 오도메트리"] --> S["SLAM Toolbox"]
    S --> P["프런티어 · 미관측 면 탐색"]
    P --> N["Nav2 · NavFn + MPPI"]
    C["OAK-D RGB"] --> A["OpenCV ArUco"]
    L --> A
    A --> R["방향 후보 · 지도 좌표 확정"]
    R --> P
    S --> F["RViz · 지도와 마커 좌표"]
    R --> F
```

- **탐색**은 새로 볼 수 있는 면과 지도 확장 보상을 이동 시간과 함께 비교합니다. 이미 살핀 벽의 반복 관측을
  줄이고, 상자의 가려진 면을 후보로 남깁니다.
- **마커 인식**은 같은 ID가 비슷한 방향에서 반복 판독될 때 접근을 시작합니다. 카메라 방향과 LiDAR로 측정한
  부착면을 연결해 지도 좌표를 추정하고, 정지한 상태에서 여러 표본으로 확정합니다.
- **결과 기록**은 최종 SLAM 지도와 마커 좌표를 저장하고, RGB·LiDAR·오도메트리와 경로를 ROS bag에 남깁니다.

## 설치와 실행

Ubuntu 24.04에 ROS 2 Jazzy를 설치한 뒤 저장소 루트에서 실행합니다. 처음 rosdep을 쓰는 PC에서는
`sudo rosdep init`을 한 번 실행합니다.

```bash
sudo apt install python3-colcon-common-extensions python3-rosdep
source /opt/ros/jazzy/setup.bash
rosdep update
rosdep install --from-paths . --ignore-src --rosdistro jazzy --skip-keys=ament_python -r -y
mkdir -p run
touch run/COLCON_IGNORE
colcon --log-base run/log build --base-paths . \
  --build-base run/build --install-base run/install --symlink-install
source run/install/setup.bash
```

| 실행할 작업 | 안내 |
|---|---|
| TurtleBot4 실기 | 유선 연결, 센서 확인, 새 SLAM 지도와 RViz 실행. [실기 가이드](docs/hardware.md) |
| 웹 대시보드 | 지도·경로·카메라·배터리와 마커 진행 상태 확인. [대시보드 가이드](dashboard/README.md) |
| Gazebo 실험 | 의자·책상·상자 배치 선택, 시드 지정, 결과 재현. [시뮬레이션 가이드](docs/simulation.md) |

## 결과 파일

실기 실행 폴더의 `latest.json`에서 `snapshot` 필드가 최종 결과가 있는 폴더를 가리킵니다.

| 파일 | 내용 |
|---|---|
| `snapshot_*/map.pgm`, `snapshot_*/map.yaml` | 점유 격자 지도, 해상도, 원점 |
| `snapshot_*/markers.csv` | 마커 ID와 `map` 좌표계의 `x, y` (m) |
| `events.jsonl`, `observations.jsonl` | 미션 상태 변화와 마커 관측 |
| `drive_bag/` | RGB와 센서·Nav2 기록 |

## 저장소 구성

| 경로 | 역할 |
|---|---|
| [`src/`](src/) | 탐색 계획, RGB·LiDAR 마커 인식, 미션 상태 관리, 지도 및 ROS bag 저장 |
| [`resources/`](resources/) | ROS launch, r32 실기 프리셋, RViz와 Gazebo 설정 |
| [`script/`](script/) | 실기 사전 점검, Gazebo 시험 실행, 주행 기록 리뷰 |
| [`dashboard/`](dashboard/) | 실기 주행과 시뮬레이션 실험을 확인하는 웹 보드 |
| [`docs/`](docs/) | 실행 가이드와 시연 이미지 |

ROS 환경과 빌드 오버레이를 불러온 뒤, 로봇과 분리된 로컬 도메인에서 테스트합니다.

```bash
ROS_DOMAIN_ID=86 OSP_TEST_ROS_DOMAIN_ID=86 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  python3 -m pytest -q src dashboard
```
