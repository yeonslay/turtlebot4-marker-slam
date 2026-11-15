"""Convert rectified stereo depth into a sparse obstacle cloud for Nav2."""

import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from tf2_ros import Buffer, TransformListener

from osp_project.core import rotation


def project_depth(depth, projection, scale, stride, min_depth, max_depth):
    fx, fy, cx, cy = projection[0], projection[5], projection[2], projection[6]
    if not np.isfinite([fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        return np.empty((0, 3), dtype='<f4')
    z = depth[::stride, ::stride].astype(np.float32) * scale
    rows, cols = np.nonzero(np.isfinite(z) & (z >= min_depth) & (z <= max_depth))
    z = z[rows, cols]
    return np.column_stack(((cols * stride - cx) * z / fx,
                            (rows * stride - cy) * z / fy, z)).astype('<f4')


def floor_points(base_points):
    """Find a broad, nearly horizontal surface near the base's ground plane."""
    x, y, z = base_points.T
    window = (x > .35) & (x < 1.6) & (z >= 0.) & (z <= .11)
    support = base_points[window]
    if len(support) < 160:
        return np.zeros(len(base_points), dtype=bool)
    counts, edges = np.histogram(support[:, 2], bins=np.linspace(0., .11, 12))
    peak = edges[np.argmax(counts)] + .005
    support = support[np.abs(support[:, 2] - peak) < .014]
    if len(support) < 160:
        return np.zeros(len(base_points), dtype=bool)
    support = support[::max(1, len(support) // 500)]
    if (np.ptp(support[:, 0]) < .25 or np.ptp(support[:, 1]) < .25
            or len(np.unique(np.floor(support[:, :2] / .10), axis=0)) < 9):
        return np.zeros(len(base_points), dtype=bool)
    plane = np.linalg.lstsq(np.column_stack((support[:, :2], np.ones(len(support)))),
                            support[:, 2], rcond=None)[0]
    if np.hypot(*plane[:2]) > .10:
        return np.zeros(len(base_points), dtype=bool)
    ground = plane[0] * x + plane[1] * y + plane[2]
    return (z >= 0.) & (z <= .11) & (np.abs(z - ground) < .016)


class DepthObstacles(Node):
    def __init__(self):
        super().__init__('depth_obstacles')
        self.image_topic = self.declare_parameter('image_topic', '/oakd/stereo/image_raw').value
        info_topic = self.declare_parameter('camera_info_topic', '/oakd/stereo/camera_info').value
        cloud_topic = self.declare_parameter('cloud_topic', '/osp/depth_obstacles').value
        self.stride = self.declare_parameter('pixel_stride', 3).value
        self.max_hz = self.declare_parameter('max_hz', 8.0).value
        self.min_depth = self.declare_parameter('min_depth', 0.2).value
        self.max_depth = self.declare_parameter('max_depth', 3.0).value
        self.filter_floor = self.declare_parameter('filter_floor', False).value
        if self.filter_floor:
            self.buffer = Buffer()
            self.listener = TransformListener(self.buffer, self)
        if self.stride < 1 or not (0 < self.min_depth < self.max_depth and self.max_hz > 0):
            raise ValueError('Depth obstacle sampling requires a positive stride, rate and depth range')
        self.bridge = CvBridge()
        self.info = None
        self.last_frame = -np.inf
        self.fields = [PointField(name=axis, offset=i * 4, datatype=PointField.FLOAT32, count=1)
                       for i, axis in enumerate('xyz')]
        self.publisher = self.create_publisher(PointCloud2, cloud_topic, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, info_topic, self.on_info, qos_profile_sensor_data)
        # Depth frames span many UDP fragments on the wired connection.
        self.create_subscription(Image, self.image_topic, self.on_depth, QoSProfile(depth=2))

    def on_info(self, info):
        self.info = info

    def on_depth(self, image):
        now = time.monotonic()
        if now - self.last_frame < 1 / self.max_hz:
            return
        info = self.info
        if info is None or not image.header.frame_id or info.header.frame_id != image.header.frame_id:
            return
        if (info.width, info.height) != (image.width, image.height):
            return
        scale = {'16UC1': 0.001, '32FC1': 1.0}.get(image.encoding)
        if scale is None:
            return
        self.last_frame = now
        points = project_depth(self.bridge.imgmsg_to_cv2(image, 'passthrough'), info.p,
                               scale, self.stride, self.min_depth, self.max_depth)
        if self.filter_floor and len(points):
            stamp = Time.from_msg(image.header.stamp)
            frame = image.header.frame_id
            if not self.buffer.can_transform('base_link', frame, stamp):
                return
            transform = self.buffer.lookup_transform('base_link', frame, stamp).transform
            q, t = transform.rotation, transform.translation
            base_points = points @ rotation([q.x, q.y, q.z, q.w]).T + [t.x, t.y, t.z]
            points = points[~floor_points(base_points)]
        # Publish empty clouds too. Consumers treat this stream as a heartbeat:
        # the collision monitor stops the robot and the mission aborts when it
        # goes silent, which must not happen merely because nothing is nearby.
        self.publisher.publish(PointCloud2(
            header=image.header, height=1, width=len(points), fields=self.fields,
            is_bigendian=False, point_step=12, row_step=12 * len(points),
            data=points.tobytes(), is_dense=True))


def main(args=None):
    rclpy.init(args=args)
    node = DepthObstacles()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
