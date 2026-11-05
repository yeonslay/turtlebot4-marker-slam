"""Record the robot's existing Gazebo camera during one timed mission."""
import argparse
import json
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String


class RunVideo(Node):
    fps = 5

    def __init__(self, output, topic):
        super().__init__('osp_run_video')
        self.output = output
        self.bridge = CvBridge()
        self.image = self.status = self.writer = None
        self.done = False
        self.frames = 0
        self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/osp/status', self.on_status, qos)
        self.create_timer(1 / self.fps, self.record)

    def on_image(self, image):
        self.image = image

    def on_status(self, message):
        self.status = json.loads(message.data)
        self.done = self.status['state'] == 'FINISHED'

    def record(self):
        if self.image is None or self.status is None or self.status['state'] == 'READY':
            return
        frame = self.bridge.imgmsg_to_cv2(self.image, 'bgr8').copy()
        if self.writer is None:
            height, width = frame.shape[:2]
            self.writer = cv2.VideoWriter(str(self.output), cv2.VideoWriter_fourcc(*'mp4v'),
                                         self.fps, (width, height))
            if not self.writer.isOpened():
                raise RuntimeError(f'Could not open video output {self.output}')
        elapsed = self.status['elapsed']
        ids = ' '.join(str(tag['id']) for tag in self.status['targets'] if tag['confirmed'])
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 28), (15, 15, 15), -1)
        cv2.putText(frame, f'{elapsed:5.1f}s  {self.status["state"]}  IDs {ids or "-"}',
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        self.writer.write(frame)
        self.frames += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--topic', default='/oakd/rgb/preview/image_raw')
    parser.add_argument('--wall-timeout',type=float,default=780.)
    args = parser.parse_args()
    rclpy.init(args=[])
    node = RunVideo(args.output, args.topic)
    deadline = time.monotonic() + args.wall_timeout
    try:
        while rclpy.ok() and not node.done and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.2)
    finally:
        if node.writer is not None:
            node.writer.release()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    print(f'Recorded {node.frames} frames', flush=True)
    return 0 if node.done and node.frames else 1


if __name__ == '__main__':
    raise SystemExit(main())
