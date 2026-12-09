#!/usr/bin/env bash
set -eo pipefail
trap 'result=$?; if (( result != 0 )); then echo "위 오류를 확인한 뒤 Enter를 누르세요."; read -r || true; fi; exit "$result"' EXIT
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=2 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/tb4-fastdds-wired.xml"
script_dir="$(dirname -- "${BASH_SOURCE[0]}")/../script"
connect_script="$script_dir/tb4_connect.sh"
mission_service=tb4-r32-wired.service

require_idle() {
    local state status
    state=$(systemctl --user show "$mission_service" -p ActiveState --value)
    case "$state" in
        inactive|failed) return 0 ;;
        active) ;;
        *) echo '미션 서비스가 전환 중입니다. 상태를 확인한 뒤 다시 시도하세요.' >&2; return 1 ;;
    esac
    if ! status=$(timeout 8 ros2 topic echo /osp/status std_msgs/msg/String --field data \
            --once --full-length --qos-durability transient_local); then
        echo '실행 중인 미션의 상태를 확인할 수 없습니다.' >&2
        return 1
    fi
    python3 -c 'import json,sys; state=json.loads(sys.stdin.read().split("\n---")[0])["state"]; sys.exit(0 if state in ("READY","FINISHED") else "미션 종료와 정지 확인 뒤에 다시 시도하세요.")' <<< "$status"
}

case "${1:-prepare}" in
    connect)
        result=0
        bash "$connect_script" --rgb || result=$?
        if (( result == 3 )); then
            read -r -p '센서 토픽이 없습니다. 독에서 내려온 로봇의 센서 서비스를 재시작할까요? [y/N] ' answer
            [[ "$answer" == [yY] ]] || exit "$result"
            require_idle
            ssh -t -o BatchMode=yes -o ConnectTimeout=6 ubuntu@192.168.185.3 'sudo systemctl restart turtlebot4.service'
            bash "$connect_script" --rgb
        elif (( result != 0 )); then
            exit "$result"
        fi
        ;;
    prepare)
        require_idle
        bash "$connect_script" --sync
        require_idle
        python3 "$script_dir/enable_oakd_depth.py" --rgb-fps 15 --rgb-preview-size 400
        require_idle
        systemctl --user restart "$mission_service"
        ;;
    *) echo 'Usage: prepare_wired.sh [connect|prepare]' >&2; exit 2 ;;
esac
