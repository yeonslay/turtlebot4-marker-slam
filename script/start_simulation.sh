#!/usr/bin/env bash
set -eo pipefail
cd /work
ulimit -c 0
source /opt/ros/jazzy/setup.bash
source run/install/setup.bash
export __EGL_VENDOR_LIBRARY_FILENAMES=/work/resources/nvidia_egl.json
ros2 run osp_project generate_sim --config "${1:-resources/simulation.yaml}"
exec ros2 launch osp_project simulation.launch.py
