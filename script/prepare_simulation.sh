#!/usr/bin/env bash
set -eo pipefail
cd /work
source /opt/ros/jazzy/setup.bash
source run/install/setup.bash
# Let the dock contact sensors and Create3 state settle after spawning.
sleep 10
timeout 60 ros2 action send_goal /undock irobot_create_msgs/action/Undock '{}' \
  | tee run/simulation/undock.log
grep -q 'Goal finished with status: SUCCEEDED' run/simulation/undock.log
# The launch-only dock is below the LiDAR and can trap the robot on return.
# Remove this spawn fixture before the autonomous trial, leaving scene obstacles intact.
gz service -s /world/warehouse/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
  --timeout 5000 --req 'name: "standard_dock", type: MODEL' | tee run/simulation/remove_dock.log
grep -q 'data: true' run/simulation/remove_dock.log
python3 -c 'from osp_project.probe import main; main(validate_start=True)'
# mission.launch anchors SLAM after undocking. Simulated Create3 has no ResetPose service.
