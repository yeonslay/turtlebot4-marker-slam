#!/usr/bin/env bash
set -e
trap 'echo "주행 준비 실패. 위 오류를 확인한 뒤 Enter를 누르세요."; read -r || true' ERR
export ROS_DOMAIN_ID=2 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="${XDG_RUNTIME_DIR}/tb4-fastdds-wired.xml"
test -r "$FASTRTPS_DEFAULT_PROFILES_FILE"
bash "$HOME/yeon_ros2/tb4_connect.sh" --sync
source /opt/ros/jazzy/setup.bash
# The operator could have started a mission from another terminal during sync.
status=$(timeout 8 ros2 topic echo /osp/status std_msgs/msg/String --field data --once --full-length)
python3 -c 'import json,sys; s=json.loads(sys.stdin.read().split("\n---")[0]); sys.exit(0 if s["state"] in ("READY","FINISHED") else "미션이 진행 중입니다.")' <<< "$status"
systemctl --user restart tb4-r32-wired.service
