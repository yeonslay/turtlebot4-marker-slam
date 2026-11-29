#!/usr/bin/env bash
# Run on the A6000 host, not inside Docker. One isolated GPU0 trial at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
label="${1:?trial label required}"
case "$label" in *[!a-z0-9_]*|'') exit 2;; esac
seed_args=()
if [ "$#" -gt 1 ]; then seed_args=(--seed "$2"); fi
trial=$(python3 src/experiments.py prepare "$label" "${seed_args[@]}")
label=${trial##*/}
wall_timeout=$(python3 -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["settings"]["wall_timeout"]))' "$trial/manifest.json")
trap 'docker stop osp-jazzy-gpu0 >/dev/null' EXIT
docker stop osp-jazzy-gpu0 >/dev/null
docker start osp-jazzy-gpu0 >/dev/null
docker inspect osp-jazzy-gpu0 --format '{{json .HostConfig.DeviceRequests}}' > "$trial/gpu_devices.json"
nvidia-smi --query-gpu=index,uuid,name,memory.used --format=csv > "$trial/gpu.csv"
docker exec -d osp-jazzy-gpu0 bash -c "bash script/start_simulation.sh '$trial/simulation.yaml' > '$trial/simulation.log' 2>&1"
docker exec osp-jazzy-gpu0 bash script/prepare_simulation.sh > "$trial/preparation.log" 2>&1
cp run/probe/probe.json "$trial/start_check.json"
cp run/probe/camera.png "$trial/start_camera.png"
cp run/simulation/scene.json "$trial/scene.json"
if [ "${CHECK_MARKER_VISIBILITY:-0}" = 1 ]; then
    docker exec osp-jazzy-gpu0 bash -c 'source /opt/ros/jazzy/setup.bash && source run/install/setup.bash && python3 -c "from osp_project.capture_environment import main; raise SystemExit(main(marker_views=True))"' > "$trial/marker_visibility.log" 2>&1
    cp -r run/marker_visibility "$trial/marker_visibility"
fi
if python3 -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["settings"].get("depth_relay",False))' "$trial/manifest.json"; then
    # Hardware presets read /oakd/stereo/*; the simulator publishes depth elsewhere.
    relay_args=$(python3 -c 'import json,sys; v=json.load(open(sys.argv[1]))["settings"]["depth_relay"]; print("--noise" if v=="noisy" else v if isinstance(v,str) and v.startswith("--") else "")' "$trial/manifest.json")
    docker exec -d osp-jazzy-gpu0 bash -c "source /opt/ros/jazzy/setup.bash && python3 script/sim_depth_relay.py $relay_args > '$trial/depth_relay.log' 2>&1"
fi
docker exec -d osp-jazzy-gpu0 bash -c "bash script/start_mission_sim.sh '/work/$trial/mission.yaml' '/work/$trial/mission_results' > '$trial/mission.log' 2>&1"
sleep 5
docker exec -d osp-jazzy-gpu0 bash -c "source /opt/ros/jazzy/setup.bash && source run/install/setup.bash && python3 src/evaluate_sim.py --output '$trial' --wall-timeout '$wall_timeout' > '$trial/evaluation.log' 2>&1"
sleep 5
started=false
if python3 -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["settings"].get("record_video",False))' "$trial/manifest.json"; then
    docker exec -d osp-jazzy-gpu0 bash -c "source /opt/ros/jazzy/setup.bash && source run/install/setup.bash && python3 src/capture_run_video.py '$trial/robot_camera_raw.mp4' --wall-timeout '$wall_timeout' > '$trial/video_recording.log' 2>&1"
    sleep 2
fi
# A timed-out call must reach the retry below instead of ending the script (set -e).
for attempt in {1..60}; do
    docker exec osp-jazzy-gpu0 bash -c 'source /opt/ros/jazzy/setup.bash && timeout 8 ros2 service call /osp/start std_srvs/srv/Trigger {}' > "$trial/start.log" 2>&1 || true
    if grep -q 'success=True' "$trial/start.log"; then started=true; break; fi
    sleep 3
done
if [ "$started" != true ]; then cat "$trial/start.log"; exit 1; fi
echo "Started $label"
deadline=$((SECONDS+wall_timeout))
while [ ! -f "$trial/simulation_evaluation.json" ] && [ "$SECONDS" -lt "$deadline" ]; do
    sleep 15
    python3 src/experiments.py progress "$label"
done
test -f "$trial/simulation_evaluation.json"
docker exec osp-jazzy-gpu0 bash -c 'source /opt/ros/jazzy/setup.bash && source run/install/setup.bash && python3 src/capture_environment.py' > "$trial/capture.log" 2>&1
cp -r run/captures "$trial/captures"
python3 src/experiments.py report
