<h1 align="center">TurtleBot4 Marker SLAM</h1>

<p align="center">
  처음 보는 실내를 자율 탐색하며 지도를 만들고, ArUco 마커 세 개를 찾아 접근합니다.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ROS_2-Jazzy-22314E?logo=ros&logoColor=white" alt="ROS 2 Jazzy">
  <img src="https://img.shields.io/badge/Ubuntu-24.04-E95420?logo=ubuntu&logoColor=white" alt="Ubuntu 24.04">
  <img src="https://img.shields.io/badge/Robot-TurtleBot4-3A7D44" alt="TurtleBot4">
  <img src="https://img.shields.io/badge/Navigation-SLAM_Toolbox_%2B_Nav2-4A6FA5" alt="SLAM Toolbox와 Nav2">
  <img src="https://img.shields.io/badge/Vision-OpenCV_ArUco-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV ArUco">
</p>

<p align="center">
  <a href="#실기-시연">실기 시연</a> ·
  <a href="#동작-방식">동작 방식</a> ·
  <a href="#설치와-실행">설치와 실행</a> ·
  <a href="#저장소-구성">저장소 구성</a>
</p>

<p align="center">
  <a href="#실기-시연"><img src="docs/assets/demo.webp" width="860" alt="로봇 카메라 화면과 실시간으로 넓어지는 SLAM 지도를 나란히 재생한 시연 영상. 로봇이 마커 ID 2, 1, 3을 차례로 찾는다."></a>
</p>
<p align="center">
  <sub>실기 주행 전체를 6배속으로 재생한 화면입니다(마커를 찾는 구간은 2배속). 멈추거나 되돌려 보려면 아래 영상을 이용하세요. 사람 얼굴은 모자이크 처리했습니다.</sub>
</p>

## 실기 시연

https://github.com/user-attachments/assets/943d7568-8433-4f76-9014-6b46d45eb315

| 찾은 마커 | 걸린 시간 | 주행 거리 | 지도 해상도 |
|:---:|:---:|:---:|:---:|
| **3 / 3** | **4분 43초** | **47.4 m** | **5 cm** |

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

주행 거리는 오도메트리 기준이며, 좌표의 원점은 출발 위치입니다.

## 동작 방식

평소에는 탐색하며 지도를 넓히고, 마커가 보이면 탐색을 멈추고 그쪽으로 갑니다. 이 전환은 `mission` 노드가 결정합니다.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/system-dark.png">
  <img src="docs/assets/system-light.png" width="100%" alt="시스템 구성도. 오도메트리와 LiDAR로 지도를 만들고 카메라와 LiDAR로 마커를 인식한다. mission 노드는 후보 찾기, 목표 선택, 이동, 관측으로 이어지는 탐색을 반복하다가 같은 마커 ID가 두 번 읽히면 주행을 취소하고, 마커로 다가가 정지 후 측정해 좌표를 확정한다. 세 개를 모두 찾으면 저장하고 종료하며, 아니면 탐색으로 돌아간다. 이동 목표는 Nav2가 받아 로봇을 움직인다.">
</picture>

- **탐색**은 지도 경계와 아직 카메라로 보지 않은 벽·상자 면을 후보로 삼고, 새로 볼 수 있는 양을 이동 시간과 비교해
  목표를 고릅니다. 좁은 통로에서는 앞으로 계속 나아가는 길을 먼저 검토합니다.
- **마커 접근**은 같은 ID가 비슷한 방향에서 두 번 읽히면 시작합니다. 가던 목표를 취소하고 마커 쪽으로 조금씩 다가가며,
  도중에 마커를 놓치면 탐색으로 돌아갑니다.
- **좌표 확정**은 로봇이 멈춘 상태에서 합니다. 카메라로 잰 방향과 LiDAR로 잰 면이 만나는 점을 여러 번 구해 서로
  일치할 때 저장합니다.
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
