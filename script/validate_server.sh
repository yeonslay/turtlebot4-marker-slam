#!/usr/bin/env bash
set -eo pipefail
cd /work
source /opt/ros/jazzy/setup.bash
mkdir -p run
nvidia-smi --query-gpu=index,name,uuid --format=csv,noheader > run/gpu.txt
colcon --log-base run/log build --base-paths . --build-base run/build \
  --install-base run/install --symlink-install
source run/install/setup.bash
ROS_DOMAIN_ID=86 python3 -m pytest -q --basetemp=run/pytest_tmp | tee run/tests.txt
ros2 launch osp_project mission.launch.py --show-args > run/launch_args.txt
ros2 run osp_project generate_sim
