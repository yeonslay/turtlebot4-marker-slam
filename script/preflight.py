"""Pre-run check of the assumptions that hold in simulation but may not on the robot.

Run with the robot stationary at the start pose, in the same ROS domain:

    python3 script/preflight.py --config resources/mission_r32_hardware.yaml --marker-size 0.15

It only listens. FAIL lines are conditions under which the mission refuses to
start, stops moving, or silently discards data; WARN lines degrade behaviour.
Exit status is 1 when any FAIL is reported.
"""
import argparse
import math
import time

import numpy as np
import rclpy
import yaml
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from irobot_create_msgs.msg import HazardDetection, HazardDetectionVector
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image, LaserScan, PointCloud2

from osp_project.core import MARKER_MIN_EDGE_PX, marker_detection_range

HAZARDS = {HazardDetection.BUMP: 'bump', HazardDetection.CLIFF: 'cliff',
           HazardDetection.STALL: 'stall', HazardDetection.WHEEL_DROP: 'wheel_drop'}
BEARING_MIN_EDGE_PX = 8


class Preflight:
    def __init__(self, node, config, marker_size):
        self.node, self.marker_size = node, marker_size
        self.mission = config.get('mission', {}).get('ros__parameters', {})
        self.perception = config.get('perception', {}).get('ros__parameters', {})
        self.depth = config.get('depth_obstacles', {}).get('ros__parameters', {})
        self.base = self.mission.get('base_frame', 'base_link')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, node)
        self.ages, self.first = {}, {}
        self.twists, self.hazards, self.cloud_points, self.markers = [], set(), [], {}
        self.results = []
        self.topics = {
            'scan': (LaserScan, self.mission.get('scan_topic', '/scan'), qos_profile_sensor_data),
            'odom': (Odometry, self.mission.get('odom_topic', '/odom'), qos_profile_sensor_data),
            'rgb': (Image, self.perception.get('rgb_topic', '/oakd/rgb/preview/image_raw'), qos_profile_sensor_data),
            'camera_info': (CameraInfo, self.perception.get('camera_info_topic', '/oakd/rgb/preview/camera_info'),
                            qos_profile_sensor_data),
        }
        if self.mission.get('hazard_topic'):
            self.topics['hazard'] = (HazardDetectionVector, self.mission['hazard_topic'], qos_profile_sensor_data)
        if self.mission.get('depth_obstacle_topic'):
            self.topics['depth_image'] = (Image, self.depth.get('image_topic', '/oakd/stereo/image_raw'),
                                          QoSProfile(depth=2))
            self.topics['depth_cloud'] = (PointCloud2, self.mission['depth_obstacle_topic'], qos_profile_sensor_data)
        for name, (msg_type, topic, qos) in self.topics.items():
            node.create_subscription(msg_type, topic, self.receive(name), qos)

    def receive(self, name):
        def callback(message):
            stamp = Time.from_msg(message.header.stamp)
            self.ages.setdefault(name, []).append((self.node.get_clock().now()-stamp).nanoseconds/1e9)
            self.first.setdefault(name, message)
            if name == 'odom':
                twist = message.twist.twist
                self.twists.append((math.hypot(twist.linear.x, twist.linear.y), abs(twist.angular.z)))
            elif name == 'hazard':
                self.hazards.update(HAZARDS[d.type] for d in message.detections if d.type in HAZARDS)
            elif name == 'depth_cloud':
                self.cloud_points.append(message.width*message.height)
            elif name == 'rgb':
                self.detect(message)
        return callback

    def detect(self, message):
        try:
            import cv2
            from cv_bridge import CvBridge
            from osp_project.perception import has_white_margin
        except ImportError:
            return
        image = CvBridge().imgmsg_to_cv2(message, 'bgr8')
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        if hasattr(cv2.aruco, 'ArucoDetector'):
            corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters()).detectMarkers(image)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(image, dictionary)
        for marker_id, polygon in zip([] if ids is None else ids.flatten(), corners):
            points = polygon.reshape(4, 2)
            edge = float(np.min(np.linalg.norm(points-np.roll(points, 1, axis=0), axis=1)))
            best = self.markers.get(int(marker_id), (0., False))
            self.markers[int(marker_id)] = (max(best[0], edge), best[1] or bool(has_white_margin(image, polygon)))

    def report(self, level, text):
        self.results.append(level)
        print(f'[{level:4}] {text}')

    def summarize(self, seconds):
        timeout = self.mission.get('sensor_timeout', 2.0)
        future = self.mission.get('max_sensor_future_offset', 0.0)
        limits = {'rgb': self.perception.get('max_sensor_age', .5)}
        optional = {'depth_cloud': 'published by mission.launch.py; start the launch, then rerun this check',
                    'hazard': 'hazard monitoring would be silently absent'}
        for name, (_, topic, _) in self.topics.items():
            ages = self.ages.get(name)
            if not ages:
                if name == 'depth_image':
                    self.report('FAIL', f'{topic}: no messages. Run script/enable_oakd_depth.py; '
                                        'without depth the mission stays not-ready.')
                elif name in optional:
                    self.report('WARN', f'{topic}: no messages ({optional[name]}).')
                else:
                    self.report('FAIL', f'{topic}: no messages in {seconds:g} s.')
                continue
            median, worst, rate = float(np.median(ages)), float(np.max(ages)), len(ages)/seconds
            limit = limits.get(name, timeout)
            text = f'{topic}: {rate:.1f} Hz, stamp age median {median*1000:.0f} ms, max {worst*1000:.0f} ms'
            if median < -future:
                self.report('FAIL', f'{text}. Stamps are in the future beyond max_sensor_future_offset={future:g} s: '
                                    'messages are discarded. Synchronize the robot and PC clocks (chrony).')
            elif median >= limit:
                self.report('FAIL', f'{text}. Exceeds the {limit:g} s limit: messages are discarded as stale. '
                                    'Check clock sync and network latency.')
            elif worst >= limit or median >= .5*limit:
                self.report('WARN', f'{text}. Close to the {limit:g} s limit; expect dropouts '
                                    f'(health_grace={self.mission.get("health_grace", 0.0):g} s covers short ones).')
            else:
                self.report('PASS', text)
        self.check_odometry()
        self.check_scan()
        self.check_camera()
        self.check_transforms()
        if self.hazards:
            self.report('FAIL', f'Active hazards: {sorted(self.hazards)}. The mission will not start, and ends '
                                'immediately if one occurs while driving.')
        elif 'hazard' in self.ages:
            self.report('PASS', 'No bump/cliff/stall/wheel-drop hazard active.')
        if self.cloud_points:
            median = float(np.median(self.cloud_points))
            level = 'WARN' if median > 0 else 'PASS'
            self.report(level, f'Depth obstacle cloud: median {median:.0f} points, max {max(self.cloud_points)}. '
                               'Facing open floor this should be near 0; residual points are treated as '
                               'obstacles from 0.05 m height and slow or stop the robot.')

    def check_odometry(self):
        if not self.twists:
            return
        linear, angular = np.max(self.twists, axis=0)
        text = f'Stationary odometry twist: max linear {linear:.4f} m/s, angular {angular:.4f} rad/s'
        if linear > .02 or angular > .03:
            self.report('FAIL', f'{text}. Above the 0.02 m/s / 0.03 rad/s stationary thresholds: the origin '
                                'anchor, mission start, marker fusion and stop confirmation will not trigger. '
                                'Keep the robot still, or the thresholds are too tight for this odometry.')
        else:
            self.report('PASS', text)

    def check_scan(self):
        scan = self.first.get('scan')
        if scan is None:
            return
        ranges = np.asarray(scan.ranges)
        valid = np.isfinite(ranges) & (ranges >= scan.range_min) & (ranges <= scan.range_max)
        unusable = int(np.count_nonzero(~((np.isfinite(ranges) & (ranges >= scan.range_min)) | np.isposinf(ranges))))
        sweep = abs(scan.angle_increment)*max(0, len(ranges)-1)
        text = f'Scan: {len(ranges)} beams, {int(valid.sum())} valid, sweep {sweep:.2f} rad'
        if valid.sum() < 4:
            self.report('FAIL', f'{text}. Fewer than 4 valid beams: scans are rejected.')
        elif unusable or sweep < 6.0:
            self.report('WARN', f'{text}, {unusable} beams below range_min or NaN. The near-robot free-space '
                                'fill is disabled, which can leave no reachable goal right after start.')
        else:
            self.report('PASS', text)

    def check_camera(self):
        info, image = self.first.get('camera_info'), self.first.get('rgb')
        if info is None or image is None:
            return
        fx = info.k[0]
        text = f'Camera: {info.width}x{info.height}, fx {fx:.1f} px, distortion {info.distortion_model or "none"}'
        if (info.width, info.height) != (image.width, image.height) or info.header.frame_id != image.header.frame_id:
            self.report('FAIL', f'{text}. camera_info does not match the image size or frame: every frame is dropped.')
        elif fx <= 0 or (not self.perception.get('rgb_rectified', False) and info.distortion_model not in
                         ('plumb_bob', 'rational_polynomial', 'equidistant')):
            self.report('FAIL', f'{text}. Unsupported calibration: marker bearings cannot be computed.')
        else:
            self.report('PASS', text)
        configured = self.mission.get('camera_observation_range', 2.2)
        size = self.marker_size or self.mission.get('marker_size', 0.)
        if size and fx > 0:
            metric = marker_detection_range(fx, size)
            bearing = marker_detection_range(fx, size, BEARING_MIN_EDGE_PX)
            text = (f'A {size:.3f} m marker spans {MARKER_MIN_EDGE_PX} px (metric fix) up to {metric:.2f} m and '
                    f'{BEARING_MIN_EDGE_PX} px (bearing only) up to {bearing:.2f} m, facing the camera')
            if .9*metric >= configured:
                self.report('PASS', f'{text}; covers camera_observation_range={configured:g} m.')
            elif self.mission.get('marker_size', 0.) > 0:
                self.report('WARN', f'{text}. Below camera_observation_range={configured:g} m; marker_size is set, '
                                    f'so the mission caps its range to {.9*metric:.2f} m.')
            else:
                self.report('FAIL', f'{text}. Below camera_observation_range={configured:g} m: faces would be '
                                    f'marked as observed from where the marker cannot be decoded. Set '
                                    f'mission.marker_size: {size:g} in the config.')
            if .9*metric < 1.0:
                self.report('FAIL', 'Metric detection range is below 1.0 m: no usable viewpoints exist. '
                                    'Use a larger marker or a higher-resolution image topic.')
        else:
            self.report('WARN', 'Marker size unknown: pass --marker-size (black square edge, metres) to check '
                                'that markers are decodable at the configured observation range.')
        for marker_id, (edge, margin) in sorted(self.markers.items()):
            level = 'PASS' if margin else 'WARN'
            self.report(level, f'Marker {marker_id} in view: shortest edge {edge:.0f} px, '
                               f'{"accepted for a metric fix" if margin else "NOT accepted (too small, or no white margin around the black border)"}.')

    def check_transforms(self):
        for name in ('rgb', 'scan'):
            message = self.first.get(name)
            if message is None:
                continue
            frame = message.header.frame_id
            if frame and self.buffer.can_transform(self.base, frame, Time()):
                self.report('PASS', f'TF {self.base} <- {frame}')
            else:
                self.report('FAIL', f'TF {self.base} <- {frame or "(empty frame_id)"} unavailable: '
                                    'marker localization cannot run.')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default='resources/mission_r32_hardware.yaml')
    parser.add_argument('--marker-size', type=float, default=0., help='edge of the printed black square in metres')
    parser.add_argument('--seconds', type=float, default=8.)
    parser.add_argument('--sim-time', action='store_true', help='simulation only')
    args = parser.parse_args()
    with open(args.config, encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    rclpy.init()
    node = rclpy.create_node('osp_preflight', parameter_overrides=[Parameter('use_sim_time', value=args.sim_time)])
    check = Preflight(node, config, args.marker_size)
    deadline = time.monotonic()+args.seconds
    try:
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
        check.summarize(args.seconds)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    failures = check.results.count('FAIL')
    print(f'{failures} FAIL, {check.results.count("WARN")} WARN, {check.results.count("PASS")} PASS')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
