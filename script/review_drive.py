"""Export a hardware drive bag to an annotated video and a sensor timeline."""

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import rosbag2_py
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


RGB = '/oakd/rgb/preview/image_raw'
DEPTH = '/oakd/stereo/image_raw'
TOPICS = [RGB, '/osp/status', '/odom', '/scan', '/cmd_vel', '/cmd_vel_nav',
          '/cmd_vel_smoothed', '/collision_monitor_state', '/wheel_status', '/hazard_detection',
          DEPTH, '/osp/depth_obstacles', '/plan']


def values(topic, msg):
    if topic == '/osp/status':
        state = json.loads(msg.data)
        return {key: state.get(key) for key in
                ('state', 'reason', 'goal', 'last_navigation_result', 'stop_confirmed')}
    if topic == '/odom':
        p, q, t = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z))
        return dict(x_m=p.x, y_m=p.y, yaw_rad=yaw, linear_m_s=t.linear.x, angular_rad_s=t.angular.z)
    if topic == '/scan':
        valid = [r for r in msg.ranges if math.isfinite(r) and msg.range_min <= r <= msg.range_max]
        return dict(nearest_scan_m=min(valid, default=None), valid_returns=len(valid))
    if topic.startswith('/cmd_vel'):
        return dict(linear_m_s=msg.twist.linear.x, angular_rad_s=msg.twist.angular.z)
    if topic == '/wheel_status':
        return dict(left_pwm=msg.pwm_left, right_pwm=msg.pwm_right, wheels_enabled=msg.wheels_enabled)
    if topic == '/hazard_detection':
        return dict(hazards=[dict(type=d.type, frame=d.header.frame_id) for d in msg.detections])
    if topic == '/collision_monitor_state':
        return dict(action=msg.action_type, polygon=msg.polygon_name)
    if topic == '/osp/depth_obstacles':
        return dict(point_count=msg.width * msg.height)
    if topic == '/plan':
        return dict(pose_count=len(msg.poses))
    return dict(width=msg.width, height=msg.height)


def review(bag, output):
    output.mkdir(parents=True, exist_ok=True)
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id='mcap'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types() if t.name in TOPICS}
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(types)))
    bridge = CvBridge()
    video = None
    previous_frame = None
    last_index = -1
    first_stamp = None
    fps = 8.0
    latest = {}
    try:
        with (output / 'timeline.csv').open('w', newline='', encoding='utf-8') as stream:
            csv_writer = csv.writer(stream)
            csv_writer.writerow(['elapsed_s', 'received_ns', 'source_stamp_ns', 'topic', 'values_json'])
            while reader.has_next():
                topic, data, received = reader.read_next()
                if first_stamp is None:
                    first_stamp = received
                elapsed = (received - first_stamp) / 1e9
                msg = deserialize_message(data, types[topic])
                sample = values(topic, msg)
                if topic == DEPTH and msg.encoding in ('16UC1', '32FC1'):
                    depth = bridge.imgmsg_to_cv2(msg, 'passthrough')
                    scale = .001 if msg.encoding == '16UC1' else 1.
                    valid = depth[np.isfinite(depth) & (depth > 0)]
                    sample['valid_pixels'] = int(valid.size)
                    sample['nearest_optical_depth_m'] = float(valid.min() * scale) if valid.size else None
                header = getattr(msg, 'header', None)
                source = '' if header is None else header.stamp.sec * 10**9 + header.stamp.nanosec
                csv_writer.writerow([f'{elapsed:.6f}', received, source, topic, json.dumps(sample)])
                latest[topic] = sample
                if topic != RGB:
                    continue
                image = bridge.imgmsg_to_cv2(msg, 'bgr8')
                image = cv2.resize(image, (640, round(640 * image.shape[0] / image.shape[1])))
                speed = latest.get('/odom', {}).get('linear_m_s')
                distance = latest.get('/scan', {}).get('nearest_scan_m')
                label = f'{elapsed:.2f}s  {latest.get("/osp/status", {}).get("state", "--")}'
                if speed is not None:
                    label += f'  v={speed:.2f}m/s'
                if distance is not None:
                    label += f'  nearest lidar={distance:.2f}m'
                cv2.putText(image, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3)
                cv2.putText(image, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
                if video is None:
                    video = cv2.VideoWriter(str(output / 'drive.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                            fps, (image.shape[1], image.shape[0]))
                    if not video.isOpened():
                        raise RuntimeError('Could not open the MP4 encoder')
                frame_index = max(0, round(elapsed * fps))
                if frame_index <= last_index:
                    continue
                for _ in range(last_index + 1, frame_index):
                    video.write(image if previous_frame is None else previous_frame)
                video.write(image)
                previous_frame, last_index = image, frame_index
    finally:
        if video is not None:
            video.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    review(args.bag, args.output or args.bag.parent / 'review')
