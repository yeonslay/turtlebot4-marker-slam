# 주행 보드

마커 미션의 상태, 지도·경로, RGB 카메라, 근접 LiDAR를 브라우저에서 약 1초마다 갱신합니다.
사용법은 저장소 [README의 주행 보드](../README.md#5-주행-보드-선택)를 봅니다.

```bash
source /opt/ros/jazzy/setup.bash
python3 dashboard/robot_board.py                    # 읽기 전용, http://127.0.0.1:8766
python3 dashboard/robot_board.py --enable-control   # 시작·정지 버튼 포함
python3 dashboard/robot_board.py --sim              # 시뮬레이션(/clock 기준)
```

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
