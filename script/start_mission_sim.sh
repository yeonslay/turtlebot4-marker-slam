#!/usr/bin/env bash
set -eo pipefail
cd /work
source /opt/ros/jazzy/setup.bash
source run/install/setup.bash
exec ros2 launch osp_project mission.launch.py use_sim_time:=true rviz:=false \
  config:="${1:-/work/resources/mission.yaml}" output_directory:="${2:-/work/run/simulation_results}"
