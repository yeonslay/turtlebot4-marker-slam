#!/usr/bin/env bash
set -eo pipefail

connection_check=connection
case ${1:-} in
    '') sync_clock=false ;;
    --sync) sync_clock=true ;;
    --rgb) sync_clock=false; connection_check=connection-rgb ;;
    -h|--help)
        printf 'Usage: %s [--sync|--rgb]\n' "${0##*/}"
        printf 'Restore the wired TurtleBot4 connection and verify /odom and /scan.\n'
        printf 'Use --sync before starting SLAM to run the course clock sync and check the 50 ms limit.\n'
        printf 'Use --rgb to also check the camera preview.\n'
        exit 0
        ;;
    *) printf 'Usage: %s [--sync|--rgb]\n' "${0##*/}" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    printf 'Usage: %s [--sync|--rgb]\n' "${0##*/}" >&2
    exit 2
fi

source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=2 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
unset ROS_LOCALHOST_ONLY ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS FASTDDS_DEFAULT_PROFILES_FILE ROS_DISCOVERY_SERVER
dds_profile_file="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/tb4-fastdds-wired.xml"
if [[ ! -r "$dds_profile_file" ]]; then
    cp "$HOME/yeon_ros2/tb4-fastdds-wired.xml" "$dds_profile_file"
fi
export FASTRTPS_DEFAULT_PROFILES_FILE="$dds_profile_file"

profile=tb4-wired
robot_address=192.168.185.3
robot="ubuntu@$robot_address"
ssh_options=(-o BatchMode=yes -o ConnectTimeout=6)
interface=$(nmcli -g connection.interface-name connection show "$profile")
if [[ -z "$interface" || ! -e "/sys/class/net/$interface" ]]; then
    profile_mac=$(nmcli --escape no -g 802-3-ethernet.mac-address connection show "$profile")
    interface=$(python3 - "$profile_mac" <<'PY'
from pathlib import Path
import sys
expected = sys.argv[1].lower()
matches = []
for interface in Path('/sys/class/net').iterdir():
    try:
        if interface.joinpath('address').read_text().strip().lower() == expected:
            matches.append(interface.name)
    except OSError:
        continue
if len(matches) != 1:
    raise SystemExit('TurtleBot4 USB-LAN adapter not found; check the hub and LAN cable.')
print(matches[0])
PY
)
fi

if [[ "$(nmcli -g GENERAL.CONNECTION device show "$interface")" != "$profile" ]]; then
    nmcli --wait 15 connection up "$profile" ifname "$interface"
fi

for address in "$robot_address" 239.255.0.1; do
    route=$(ip -4 route get "$address")
    if [[ " $route " != *" dev $interface "* || " $route " != *' src 192.168.185.5 '* ]]; then
        printf 'Unexpected route to %s:\n%s\n' "$address" "$route" >&2
        exit 1
    fi
done
ping -I "$interface" -c 2 -W 2 "$robot_address"

robot_route=$(ssh "${ssh_options[@]}" "$robot" 'ip -4 route show exact 224.0.0.0/4 dev eth0')
if [[ -z "$robot_route" ]]; then
    printf 'Enter the robot sudo password if prompted to restore its multicast route.\n'
    ssh -t "${ssh_options[@]}" "$robot" 'sudo /usr/sbin/ip -4 route replace 224.0.0.0/4 dev eth0'
fi
robot_route=$(ssh "${ssh_options[@]}" "$robot" 'ip -4 route get 239.255.0.1')
if [[ " $robot_route " != *' dev eth0 '* ]]; then
    printf 'Unexpected robot multicast route:\n%s\n' "$robot_route" >&2
    exit 1
fi

ros2 daemon stop

check_topics() {
    python3 - "$1" <<'PY'
import statistics
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan

verify_clock = sys.argv[1] == 'clock'
sample_count = 20 if verify_clock else 1
delays = {'/odom': [], '/scan': []}
camera_topic = '/oakd/rgb/preview/image_raw'
if sys.argv[1] == 'connection-rgb':
    delays[camera_topic] = []

rclpy.init()
node = rclpy.create_node('tb4_connection_check')


def record(topic, message):
    stamp = message.header.stamp
    delay_ns = time.time_ns() - (stamp.sec * 10**9 + stamp.nanosec)
    delays[topic].append(delay_ns / 10**6)


node.create_subscription(Odometry, '/odom', lambda msg: record('/odom', msg), qos_profile_sensor_data)
node.create_subscription(LaserScan, '/scan', lambda msg: record('/scan', msg), qos_profile_sensor_data)
if camera_topic in delays:
    node.create_subscription(Image, camera_topic, lambda msg: record(camera_topic, msg), qos_profile_sensor_data)

deadline = time.monotonic() + 45
try:
    while time.monotonic() < deadline and any(len(values) < sample_count for values in delays.values()):
        rclpy.spin_once(node, timeout_sec=0.25)
finally:
    node.destroy_node()
    rclpy.shutdown()

passed = True
for topic, values in delays.items():
    if len(values) < sample_count:
        print(f'{topic}: received {len(values)} of {sample_count} required messages', file=sys.stderr)
        passed = False
    elif verify_clock:
        median = statistics.median(values)
        print(f'{topic}: median timestamp delay {median:+.1f} ms ({len(values)} messages)')
        passed &= abs(median) <= 50
    else:
        print(f'{topic}: received')

if verify_clock and not passed:
    print('Clock verification did not pass the 50 ms limit on both topics.', file=sys.stderr)
raise SystemExit(0 if passed else 1)
PY
}

if [[ "$connection_check" == connection-rgb ]]; then
    echo 'Waiting for /odom, /scan and the RGB preview (up to 45 seconds)...'
else
    echo 'Waiting for /odom and /scan (up to 45 seconds)...'
fi
check_topics "$connection_check" || exit 3

if "$sync_clock"; then
    sync_status=0
    bash "$HOME/tb4_timesync.sh" || sync_status=$?
    if (( sync_status != 0 )); then
        printf 'Time sync script exited with status %d. Checking the current offsets.\n' "$sync_status" >&2
    fi
    check_topics clock
    exit "$sync_status"
fi
