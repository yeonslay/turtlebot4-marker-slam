# 주행 보드

마커 미션의 상태, 지도와 Nav2 경로, 카메라, 근접 LiDAR를 브라우저로 1초마다 보여주는 웹 보드입니다.
사용법은 저장소 [README의 주행 보드](../README.md#5-주행-보드-선택)를 봅니다.

```bash
source /opt/ros/jazzy/setup.bash
python3 dashboard/robot_board.py                    # 읽기 전용, http://127.0.0.1:8766
python3 dashboard/robot_board.py --enable-control   # 시작·정지 버튼 포함
python3 dashboard/robot_board.py --sim              # 시뮬레이션(/clock 기준)
```

| 파일 | 내용 |
|---|---|
| `robot_board.py` | ROS 구독, 1초마다 그림 생성, HTTP 서버, 시작·정지 서비스 호출 |
| `board_core.py` | ROS 없이 도는 부분: 상태 문구, 마커·목표 요약, 요청 검사 |
| `board_render.py` | 지도와 근접 LiDAR 그림(OpenCV) |
| `web/` | 페이지(HTML, JS, CSS) |
| `test_board.py` | ROS 없이 도는 테스트(가짜 제어만 사용, 로봇을 움직이지 않음) |

구독: `/osp/status`, `/map`, `/plan`, `/scan`, `/oakd/rgb/preview/image_raw`, `/collision_monitor_state`, TF.
호출(`--enable-control`일 때만): `/osp/start`, `/osp/stop`.

팀원 저장소 [peter010905/simul](https://github.com/peter010905/simul)의 `dashboard/robot_board.py`를
이 프로젝트에 맞게 옮겼습니다.
