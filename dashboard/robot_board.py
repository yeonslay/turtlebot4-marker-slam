"""Live web board for the marker mission: status, map with Nav2 plan, camera and LiDAR.

Read-only by default. With --enable-control the page also gets start/stop buttons
that call the mission's own /osp/start and /osp/stop services. Adapted from the
robot board in github.com/peter010905/simul (dashboard/).
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import re
from pathlib import Path
import secrets
import signal
import subprocess
import threading
import time

from board_core import (COLLISION_ACTIONS, goal_summary, map_cell, marker_summary, mission_display,
                        battery_summary, mission_control_step, scan_summary, status_digest, topic,
                        transform_point, valid_request)

HERE = Path(__file__).resolve().parent
STATIC = {'/': ('index.html', 'text/html; charset=utf-8'), '/index.html': ('index.html', 'text/html; charset=utf-8'),
          '/app.js': ('app.js', 'text/javascript; charset=utf-8'), '/style.css': ('style.css', 'text/css; charset=utf-8')}
IMAGES = {'/api/map.png': ('map_png', 'image/png'), '/api/camera.jpg': ('camera_jpeg', 'image/jpeg'),
          '/api/global_costmap.png': ('global_costmap_png', 'image/png'),
          '/api/local_costmap.png': ('local_costmap_png', 'image/png'),
          '/api/scan.png': ('scan_png', 'image/png')}
MAP_TOPICS = {'map': 'map', 'global_costmap': 'global_costmap/costmap',
              'local_costmap': 'local_costmap/costmap'}
WIRED_ACTIONS = {
    'connect': ('유선 복구', '유선 연결 및 센서 수신 확인 완료'),
    'prepare': ('주행 준비', '동기화 완료 · 새 SLAM과 주행 서비스 준비 중'),
}
CONTROL_PATHS = {f'/api/control/{name}' for name in ('start', 'stop', *WIRED_ACTIONS)}
PLANNING_FIELDS = ('frontier_candidates', 'surface_candidates', 'feasible_candidates',
                   'nav2_filtered_goal_cells', 'out_of_time_candidates', 'expected_new_surface_samples',
                   'rejection_reason')


def yaw_of(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))


def wired_route_ready():
    try:
        result = subprocess.run(['ip', '-j', '-4', 'route', 'get', '192.168.185.3'],
                                capture_output=True, text=True, timeout=.5, check=True)
        route = json.loads(result.stdout)[0]
        return (route.get('prefsrc') == '192.168.185.5'
                and (Path('/sys/class/net')/route['dev']/'carrier').read_text().strip() == '1')
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
        return False


def mission_service_state():
    try:
        result = subprocess.run(['systemctl', '--user', 'show', 'tb4-r32-wired.service', '-p', 'ActiveState', '--value'],
                                capture_output=True, text=True, timeout=.5, check=True)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def make_handler(monitor, control=None, refresh_connection=None):
    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, status, content, mime):
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def send_json(self, status, value):
            self.send_bytes(status, json.dumps(value).encode(), 'application/json; charset=utf-8')

        def do_POST(self):
            if self.path not in CONTROL_PATHS:
                self.send_json(404, {'error': 'Unknown control action'})
                return
            if control is None or not valid_request(self.headers, control.token):
                self.send_json(403, {'error': 'Control is disabled or the request is not from this board'})
                return
            if self.headers.get('Content-Length', '0') != '2' or self.rfile.read(2) != b'{}':
                self.send_json(400, {'error': 'Expected an empty JSON object'})
                return
            try:
                action = self.path.rsplit('/', 1)[-1]
                result = control.request(action)
            except RuntimeError as exc:
                self.send_json(409, {'error': str(exc)})
                return
            try:
                self.send_json(202, result)
            finally:
                if refresh_connection and action in WIRED_ACTIONS and result['last']['success']:
                    refresh_connection(result['last'])

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path in STATIC:
                name, mime = STATIC[path]
                self.send_bytes(200, (HERE/'web'/name).read_bytes(), mime)
            elif path == '/api/state':
                self.send_json(200, monitor.snapshot())
            elif path in IMAGES:
                attribute, mime = IMAGES[path]
                with monitor.lock:
                    content = getattr(monitor, attribute)
                if content is None:
                    self.send_error(503, 'ROS frame unavailable')
                else:
                    self.send_bytes(200, content, mime)
            else:
                self.send_error(404)

        def log_message(self, format, *values):
            return

    return Handler


class BoardControl:
    """Start/stop through the mission's Trigger services. The mission itself checks
    sensors, start pose and stillness before it accepts a start."""

    def __init__(self, node, namespace, prepare_script=None):
        self.node = node
        self.prepare_script = prepare_script
        from std_srvs.srv import Trigger
        self.Trigger = Trigger
        self.names = {action: topic(namespace, 'osp/' + action) for action in ('start', 'stop')}
        self.clients = {action: node.create_client(Trigger, name) for action, name in self.names.items()}
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.Lock()
        self.busy = None
        self.last = None

    def request(self, action):
        if action not in self.clients and not (action in WIRED_ACTIONS and self.prepare_script):
            raise RuntimeError('Unknown control action')
        with self.lock:
            if self.busy:
                raise RuntimeError('이전 요청을 처리하는 중입니다.')
            self.busy = action
        try:
            if action in WIRED_ACTIONS:
                if action == 'prepare':
                    with self.node.lock:
                        state = self.node.status.get('state')
                        age = time.time() - self.node.timestamps.get('mission_status', 0)
                    if state and state not in ('READY', 'FINISHED') and 0 <= age <= 5:
                        raise RuntimeError('미션 종료와 정지 확인 뒤에 준비할 수 있습니다.')
                label, success_message = WIRED_ACTIONS[action]
                try:
                    result = subprocess.run(['gnome-terminal', '--wait', f'--title=TurtleBot4 {label}',
                                             '--', 'bash', self.prepare_script, action])
                except OSError as exc:
                    raise RuntimeError(f'{label} 터미널을 열 수 없습니다. {exc}') from exc
                self.last = dict(action=action, success=result.returncode == 0, time=time.time(),
                                 message=success_message if result.returncode == 0
                                 else f'{label} 실패 · 터미널의 오류를 확인하세요.')
            else:
                self.call_service(action)
        finally:
            with self.lock:
                self.busy = None
                result = self.snapshot()
        return result

    def call_service(self, action):
        client = self.clients[action]
        if not client.wait_for_service(timeout_sec=2.):
            raise RuntimeError(f'{self.names[action]} 서비스가 없습니다. mission.launch.py가 실행 중인지 확인하세요.')
        future = client.call_async(self.Trigger.Request())
        deadline = time.monotonic()+5.
        while not future.done() and time.monotonic() < deadline:
            time.sleep(.02)
        if not future.done():
            raise RuntimeError(f'{self.names[action]} 응답이 5초 안에 오지 않았습니다.')
        response = future.result()
        self.last = {'action': action, 'success': bool(response.success), 'message': response.message,
                     'time': time.time()}

    def snapshot(self):
        return {'enabled': True, 'prepare_enabled': bool(self.prepare_script), 'token': self.token, 'busy': self.busy, 'last': self.last}


def poll_robot_battery(monitor, host, stopped):
    """Optional key-authenticated read when the robot's DDS battery bridge is stale."""
    script = (HERE/'battery_probe.py').read_text()
    while not stopped.is_set():
        try:
            result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=3', host,
                                     'source /etc/turtlebot4/setup.bash && exec /usr/bin/python3 -'],
                                    input=script, text=True, capture_output=True, timeout=20)
            value = json.loads(result.stdout.strip().splitlines()[-1])
            now = time.time()
            with monitor.lock:
                battery = value.get('battery')
                if battery:
                    percentage = battery['percentage']
                    battery.update(percentage=round(percentage*100) if math.isfinite(percentage)
                                   and 0 <= percentage <= 1 else None,
                                   voltage=battery['voltage'] if math.isfinite(battery['voltage']) else None,
                                   current=battery['current'] if math.isfinite(battery['current']) else None,
                                   source='SSH /_do_not_use/battery_state', received=now,
                                   stamp=now-battery.pop('age'))
                    monitor.batteries['ssh'] = battery
                dock = value.get('dock')
                if dock:
                    dock.update(received=now, stamp=now-dock.pop('age'))
                    monitor.docks['ssh'] = dock
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, IndexError) as exc:
            monitor.get_logger().warning(f'Battery SSH read unavailable: {exc}', throttle_duration_sec=30.)
        stopped.wait(2.)


def run(args, last_control=None):
    import cv2
    import numpy as np
    import rclpy
    from cv_bridge import CvBridge
    from nav2_msgs.msg import CollisionMonitorState
    from nav_msgs.msg import OccupancyGrid, Path as NavPath
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from rclpy.time import Time
    from sensor_msgs.msg import BatteryState, Image, LaserScan
    from irobot_create_msgs.msg import DockStatus
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener
    from board_render import render_map, render_scan

    class Monitor(Node):
        def __init__(self):
            super().__init__('osp_robot_board', parameter_overrides=[Parameter('use_sim_time', value=args.sim)])
            self.lock = threading.RLock()
            self.bridge = CvBridge()
            self.tf = Buffer(node=self)
            self.listener = TransformListener(self.tf, self)
            self.reset()
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
            base = args.namespace
            for name, source in MAP_TOPICS.items():
                self.create_subscription(OccupancyGrid, topic(base, source),
                                         lambda message, *, layer=name: self.on_map(message, layer), latched)
            self.create_subscription(LaserScan, topic(base, args.scan), self.on_scan, qos_profile_sensor_data)
            self.create_subscription(String, topic(base, 'osp/status'), self.on_status, latched)
            self.create_subscription(CollisionMonitorState, topic(base, 'collision_monitor_state'), self.on_collision, 10)
            self.create_subscription(Image, topic(base, args.rgb), self.on_camera, qos_profile_sensor_data)
            self.create_subscription(NavPath, topic(base, 'plan'), self.on_plan, 10)
            for source in ('battery_state', '_do_not_use/battery_state'):
                self.create_subscription(BatteryState, topic(base, source),
                    lambda message, source=source: self.on_battery(message, topic(base, source)), qos_profile_sensor_data)
            for source in ('dock_status', '_do_not_use/dock_status'):
                self.create_subscription(DockStatus, topic(base, source),
                    lambda message, source=source: self.on_dock(message, topic(base, source)), qos_profile_sensor_data)
            self.create_timer(1.0, self.render)

        def reset(self):
            self.grids = {}
            self.batteries, self.docks = {}, {}
            self.scan = self.collision = None
            self.status = {}
            self.plan, self.plan_count = [], 0
            self.trail = []
            self.confirmed = set()
            self.latest_confirmation = None
            self.timestamps = {}
            self.map_png = self.camera_jpeg = self.scan_png = None
            self.global_costmap_png = self.local_costmap_png = None
            self.map_layers = {name: {'topic': topic(args.namespace, source), 'ready': False}
                               for name, source in MAP_TOPICS.items()}
            self.robot_pose = self.pose_age_s = None
            self.cell = {'reason': 'map_or_pose_unavailable'}
            self.run_id = None

        def mark(self, name):
            self.timestamps[name] = time.time()

        def on_map(self, message, layer):
            with self.lock:
                if layer == 'map' and args.sim:
                    source = message.header.stamp.sec + message.header.stamp.nanosec/1e9
                    previous = getattr(self, 'last_map_source_s', None)
                    if previous is not None and source < previous-1:
                        self.reset()
                    self.last_map_source_s = source
                self.grids[layer] = message
                self.mark(layer)

        def on_scan(self, message):
            with self.lock:
                self.scan = message
                self.mark('scan')

        def on_battery(self, message, source):
            percentage = message.percentage
            with self.lock:
                self.batteries[source] = dict(source=source, received=time.time(),
                    stamp=message.header.stamp.sec+message.header.stamp.nanosec/1e9,
                    percentage=round(percentage*100) if math.isfinite(percentage) and 0 <= percentage <= 1 else None,
                    voltage=message.voltage if math.isfinite(message.voltage) else None,
                    current=message.current if math.isfinite(message.current) else None,
                    status=message.power_supply_status)

        def on_dock(self, message, source):
            with self.lock:
                self.docks[source] = dict(received=time.time(), docked=message.is_docked,
                    stamp=message.header.stamp.sec+message.header.stamp.nanosec/1e9)

        def on_status(self, message):
            try:
                parsed = json.loads(message.data)
            except ValueError:
                return
            if not isinstance(parsed, dict):
                return
            with self.lock:
                if parsed.get('run_id') != self.run_id:
                    # A new mission run: forget the previous trail and confirmations.
                    self.run_id = parsed.get('run_id')
                    self.trail, self.confirmed, self.latest_confirmation = [], set(), None
                self.status = parsed
                new = set(marker_summary(parsed)['confirmed']) - self.confirmed
                if new:
                    self.confirmed |= new
                    self.latest_confirmation = {'ids': sorted(new), 'time': time.time()}
                self.mark('mission_status')

        def on_collision(self, message):
            with self.lock:
                self.collision = {'action_type': int(message.action_type),
                                  'action': COLLISION_ACTIONS.get(message.action_type, 'unknown'),
                                  'polygon': message.polygon_name}
                self.mark('collision_monitor')

        def on_plan(self, message):
            if message.header.frame_id != args.map_frame:
                return
            with self.lock:
                self.plan = [(p.pose.position.x, p.pose.position.y) for p in message.poses]
                self.plan_count += 1
                self.mark('plan')

        def on_camera(self, message):
            if time.time() - self.timestamps.get('camera', 0) < .25:
                return
            try:
                frame = self.bridge.imgmsg_to_cv2(message, 'bgr8')
                if frame.shape[1] > 960:
                    frame = cv2.resize(frame, (960, round(frame.shape[0]*960/frame.shape[1])))
                ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
                if ok:
                    with self.lock:
                        self.camera_jpeg = jpg.tobytes()
                        self.mark('camera')
            except Exception as exc:
                self.get_logger().warning(f'Board camera unavailable: {exc}', throttle_duration_sec=10.)

        def lookup(self, target, source):
            stamped = self.tf.lookup_transform(target, source, Time())
            tr = stamped.transform
            stamp = stamped.header.stamp.sec + stamped.header.stamp.nanosec/1e9
            age = self.get_clock().now().nanoseconds/1e9 - stamp if stamp else 0.
            return (tr.translation.x, tr.translation.y, yaw_of(tr.rotation)), age

        def latest_pose(self, target, source):
            try:
                pose, age = self.lookup(target, source)
            except Exception:
                return None, None
            if not -.5 <= age <= 3:
                pose = None
            return pose, age

        def render_layer(self, layer, grid, pose, plan, trail, markers, goal):
            info, frame = grid.info, grid.header.frame_id
            if not frame or info.width <= 0 or info.height <= 0 or not math.isfinite(info.resolution) or info.resolution <= 0:
                return
            if len(grid.data) != info.width*info.height:
                return
            aligned = True
            if frame != args.map_frame:
                pose, _ = self.latest_pose(frame, args.base_frame)
                transform, _ = self.latest_pose(frame, args.map_frame)
                aligned = transform is not None
                if aligned:
                    plan = [transform_point(point, transform) for point in plan]
                    trail = [transform_point(point, transform) for point in trail]
                    projected = []
                    for marker in markers:
                        x, y = transform_point((marker['x'], marker['y']), transform)
                        projected.append(dict(marker, x=x, y=y))
                    markers = projected
                    if goal is not None and goal.get('x') is not None:
                        x, y = transform_point((goal['x'], goal['y']), transform)
                        yaw = goal.get('yaw')
                        goal = dict(goal, x=x, y=y, yaw=None if yaw is None else yaw+transform[2])
                else:
                    plan = trail = markers = ()
                    goal = None
            origin = (info.origin.position.x, info.origin.position.y, yaw_of(info.origin.orientation))
            cells = np.asarray(grid.data, dtype=np.int16).reshape(info.height, info.width)
            costmap = layer != 'map'
            image = render_map(cells, info.resolution, origin, plan, pose, trail, markers, goal, costmap=costmap)
            ok, png = cv2.imencode('.png', image)
            if ok:
                cell = map_cell(cells, info.resolution, origin, pose, costmap=costmap)
                with self.lock:
                    setattr(self, layer+'_png', png.tobytes())
                    self.map_layers[layer] = {
                        'topic': topic(args.namespace, MAP_TOPICS[layer]), 'ready': True,
                        'frame_id': frame, 'resolution': info.resolution, 'aligned': aligned,
                        'pose_available': pose is not None, 'robot_cell': cell,
                        'width_m': info.width*info.resolution, 'height_m': info.height*info.resolution}
                    if layer == 'map':
                        self.cell = cell
                    self.mark(layer+'_image')

        def render(self):
            with self.lock:
                grids, scan, plan, status = dict(self.grids), self.scan, list(self.plan), self.status
            if scan is not None:
                try:
                    laser, _ = self.lookup(args.base_frame, scan.header.frame_id)
                    image = render_scan(scan.ranges, scan.angle_min, scan.angle_increment, scan.range_min,
                                        scan.range_max, laser)
                    ok, png = cv2.imencode('.png', image)
                    if ok:
                        with self.lock:
                            self.scan_png = png.tobytes()
                            self.mark('scan_image')
                except Exception as exc:
                    self.get_logger().warning(f'Board LiDAR view unavailable: {exc}', throttle_duration_sec=10.)
            pose, age = self.latest_pose(args.map_frame, args.base_frame)
            with self.lock:
                self.pose_age_s, self.robot_pose = age, pose
                if pose is not None and (not self.trail or math.dist(self.trail[-1], pose[:2]) > .05):
                    self.trail.append(pose[:2])
                    self.trail = self.trail[-5000:]
                trail = list(self.trail)
            markers = marker_summary(status)['points']
            goal = goal_summary(status, pose)
            for layer, grid in grids.items():
                self.render_layer(layer, grid, pose, plan, trail, markers, goal)

        def snapshot(self):
            with self.lock:
                status, ages = dict(self.status), dict(self.timestamps)
                pose, scan = self.robot_pose, scan_summary(self.scan)
                snapshot = {
                    'battery': battery_summary(self.batteries, self.docks, time.time()),
                    'collision_monitor': self.collision, 'robot_cell': self.cell, 'robot_pose': pose,
                    'pose_age_s': self.pose_age_s, 'plan_count': self.plan_count,
                    'map_layers': dict(self.map_layers),
                    'latest_confirmation': self.latest_confirmation,
                    'camera_ready': self.camera_jpeg is not None, 'map_ready': self.map_png is not None,
                    'scan_ready': self.scan_png is not None}
            now = time.time()
            planning = status.get('planning') or {}
            snapshot.update({
                'server_time': now, 'mode': 'simulation' if args.sim else 'hardware',
                'namespace': args.namespace, 'ros_domain_id': os.environ.get('ROS_DOMAIN_ID', '0'),
                'status': status_digest(status), 'mission_display': mission_display(status),
                'markers': {k: v for k, v in marker_summary(status).items() if k != 'points'},
                'goal': goal_summary(status, pose), 'scan': scan,
                'planning': {key: planning[key] for key in PLANNING_FIELDS if key in planning},
                'ages_s': {name: round(now-stamp, 1) for name, stamp in ages.items()}})
            snapshot['control'] = control.snapshot() if control else {'enabled': False}
            if control:
                wired = wired_route_ready() if control.prepare_script else None
                age = snapshot['ages_s'].get('mission_status', math.inf)
                service = mission_service_state() if control.prepare_script and not 0 <= age <= 3 else None
                action, guide = mission_control_step(snapshot, wired=wired, service_state=service,
                                                     last=snapshot['control']['last'])
                snapshot['control']['next_step'] = {'action': action, 'guide': guide}
            return snapshot

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    monitor = Monitor()
    battery_stopped = threading.Event()
    if args.battery_ssh:
        threading.Thread(target=poll_robot_battery, args=(monitor,args.battery_ssh,battery_stopped), daemon=True).start()
    control = BoardControl(monitor, args.namespace, args.prepare_script) if args.enable_control else None
    if control:
        control.last = last_control
    worker = threading.Thread(target=rclpy.spin, args=(monitor,), daemon=True)
    worker.start()

    next_control = None

    def refresh_connection(last):
        nonlocal next_control
        # Fast DDS chooses the wired interface when the participant starts.
        next_control = last
        server.shutdown()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(monitor, control, refresh_connection))
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown, daemon=True).start())
    print(f'{"Simulation" if args.sim else "Robot"} board: http://{args.host}:{args.port}  '
          f'ROS_DOMAIN_ID={os.environ.get("ROS_DOMAIN_ID", "0")}  control={"on" if control else "off"}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        battery_stopped.set()
        server.server_close()
        rclpy.try_shutdown()
        worker.join(timeout=2)
        monitor.destroy_node()
    return next_control


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1', help='0.0.0.0 only on a trusted LAN')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--domain', type=int, help='ROS_DOMAIN_ID (default: the current environment)')
    parser.add_argument('--namespace', default='')
    parser.add_argument('--scan', default='scan')
    parser.add_argument('--rgb', default='oakd/rgb/preview/image_raw')
    parser.add_argument('--map-frame', default='map')
    parser.add_argument('--base-frame', default='base_link')
    parser.add_argument('--sim', action='store_true', help='Use the simulator /clock for TF freshness')
    parser.add_argument('--enable-control', action='store_true',
                        help='Show start/stop buttons that call /osp/start and /osp/stop')
    parser.add_argument('--battery-ssh', help='Optional user@robot IPv4/hostname for key-authenticated battery reads')
    parser.add_argument('--prepare-script', type=Path, help='Local hardware preparation script')
    args = parser.parse_args()
    if args.battery_ssh and (args.sim or not re.fullmatch(r'[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+', args.battery_ssh)):
        parser.error('--battery-ssh expects user@host in hardware mode')
    if args.prepare_script and (not args.enable_control or args.sim or args.host != '127.0.0.1'
                                or not args.prepare_script.is_file()):
        parser.error('--prepare-script requires a local file and loopback hardware control')
    if args.domain is not None:
        if not 0 <= args.domain <= 232:
            parser.error('Domain must be 0..232')
        os.environ['ROS_DOMAIN_ID'] = str(args.domain)
    if not 1024 <= args.port <= 65535:
        parser.error('Port must be 1024..65535')
    last_control = run(args)
    while last_control is not None:
        last_control = run(args, last_control)


if __name__ == '__main__':
    main()
