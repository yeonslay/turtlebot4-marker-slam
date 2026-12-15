# TurtleBot4 실기 가이드

[설치와 빌드](../README.md#설치와-실행)를 끝낸 ROS 2 Jazzy 노트북에서 실행합니다. 이 가이드의 명령은
저장소 루트 기준입니다.

## 연결과 센서 확인

1. TurtleBot4와 노트북을 LAN으로 연결합니다. 양쪽의 `ROS_DOMAIN_ID`와 `RMW_IMPLEMENTATION`을
   맞추고 노트북과 로봇의 시계를 동기화합니다.
2. 로봇을 독에서 내려 지정한 출발 위치에 놓습니다. 로봇이 정지한 상태에서 새 지도를 시작합니다.
3. `ros2 topic list -t`로 `/odom`, `/scan`, `/oakd/rgb/preview/image_raw`,
   `/oakd/rgb/preview/camera_info`를 확인합니다. SLAM·Nav2와 미션 노드는 이 토픽을 사용합니다.
4. OAK-D의 RGB 프리뷰를 400×400, 15 FPS로 설정하고 사전 점검을 실행합니다.

```bash
source /opt/ros/jazzy/setup.bash
source run/install/setup.bash
python3 script/enable_oakd_depth.py --rgb-fps 15 --rgb-preview-size 400
python3 script/preflight.py --config resources/mission_r32_hardware.yaml
```

마커의 검은 사각형 한 변을 알고 있다면 사전 점검에 `--marker-size 0.15`처럼 미터 단위로 추가해
검출 거리를 계산할 수 있습니다. 마커 뒤에 있는 벽이나 상자 면은 LiDAR 스캔 높이에서 감지되어야 합니다.

토픽 이름이 로봇마다 다르면 bringup 리매핑으로 기본 이름에 맞춥니다. 팀 실습 노트북의 유선 연결·시간 동기화
자동화 설정은 [대시보드 가이드](../dashboard/README.md)에 설명되어 있습니다.

## 미션 준비와 시작

같은 ROS 도메인에서 새 SLAM Toolbox 인스턴스와 Nav2가 하나씩 실행되도록 기존 미션을 종료한 뒤 launch를
시작합니다. `rviz:=true`는 지도와 확정한 마커의 ID를 RViz에 표시합니다.

```bash
ros2 launch osp_project mission.launch.py \
  config:="$PWD/resources/mission_r32_hardware.yaml" \
  output_directory:="$PWD/run/r32_hardware" \
  use_sim_time:=false bringup:=true rviz:=true
```

다른 터미널에서 같은 ROS 환경을 불러옵니다. `/osp/status`의 `state`가 `READY`이고
`readiness`가 `null`이면 정지한 출발 위치에서 시작합니다.

```bash
ros2 topic echo /osp/status std_msgs/msg/String --once --field data --full-length \
  --qos-durability transient_local
ros2 service call /osp/start std_srvs/srv/Trigger '{}'
```

[실기 프리셋](../resources/mission_r32_hardware.yaml)은 기본으로 마커 세 개의 확정·접근 완료 또는
600초에 미션을 끝냅니다. 운영자가 먼저 종료하려면 아래 명령을 실행하고, `FINISHED`와
`stop_confirmed: true`를 확인한 뒤 launch를 종료합니다.

```bash
ros2 service call /osp/stop std_srvs/srv/Trigger '{}'
ros2 topic echo /osp/status std_msgs/msg/String --once --field data --full-length \
  --qos-durability transient_local
```

## 대시보드

```bash
python3 dashboard/robot_board.py --enable-control
```

같은 노트북에서 [http://127.0.0.1:8766](http://127.0.0.1:8766)을 엽니다. SLAM 지도, 비용 지도,
카메라, 배터리, 마커 상태를 볼 수 있습니다. `--enable-control`은 실행 중인 미션의 시작·정지 서비스를
연결합니다. 읽기 전용으로 볼 때는 인자 없이 실행합니다.

## 결과 확인

`run/r32_hardware/<run_id>/latest.json`에서 최종 스냅샷을 찾습니다. 스냅샷의 `map.pgm`과
`map.yaml`을 함께 보관하고 `markers.csv`로 ID별 지도 좌표를 확인합니다.

미션이 종료되고 ROS bag 저장이 끝난 뒤 영상과 센서 타임라인을 내보낼 수 있습니다.

```bash
bag_dir="run/r32_hardware/<run_id>/drive_bag"
python3 script/review_drive.py "$bag_dir"
```

같은 실행 폴더 아래 `review/drive.mp4`와 `review/timeline.csv`가 생성됩니다.
