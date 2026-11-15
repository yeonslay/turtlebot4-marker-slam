"""Record time-aligned hardware evidence using ROS bag serialization."""

import time

import rosbag2_py
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.serialization import serialize_message
from rosidl_runtime_py.utilities import get_message
from tf2_msgs.msg import TFMessage


# Sampling limits apply to the recorder only. Sensor consumers receive full streams.
STREAMS = {
    '/oakd/rgb/preview/image_raw': ('sensor_msgs/msg/Image', 8),
    '/oakd/rgb/preview/camera_info': ('sensor_msgs/msg/CameraInfo', 2),
    '/oakd/stereo/image_raw': ('sensor_msgs/msg/Image', 4),
    '/oakd/stereo/camera_info': ('sensor_msgs/msg/CameraInfo', 2),
    '/osp/depth_obstacles': ('sensor_msgs/msg/PointCloud2', 4),
    '/scan': ('sensor_msgs/msg/LaserScan', 0),
    '/odom': ('nav_msgs/msg/Odometry', 0),
    '/imu': ('sensor_msgs/msg/Imu', 20),
    '/wheel_status': ('irobot_create_msgs/msg/WheelStatus', 0),
    '/hazard_detection': ('irobot_create_msgs/msg/HazardDetectionVector', 0),
    '/cmd_vel_nav': ('geometry_msgs/msg/TwistStamped', 0),
    '/cmd_vel_smoothed': ('geometry_msgs/msg/TwistStamped', 0),
    '/cmd_vel': ('geometry_msgs/msg/TwistStamped', 0),
    '/collision_monitor_state': ('nav2_msgs/msg/CollisionMonitorState', 0),
    '/plan': ('nav_msgs/msg/Path', 0),
    '/map': ('nav_msgs/msg/OccupancyGrid', 0),
    '/global_costmap/costmap': ('nav_msgs/msg/OccupancyGrid', 0),
    '/local_costmap/costmap': ('nav_msgs/msg/OccupancyGrid', 0),
    '/tf': ('tf2_msgs/msg/TFMessage', 0),
}
LATCHED = {'/map', '/global_costmap/costmap', '/local_costmap/costmap'}
REQUIRED = {'/oakd/rgb/preview/image_raw', '/scan', '/odom'}
DEPTH_REQUIRED = {'/oakd/stereo/image_raw', '/osp/depth_obstacles'}


class DriveEvidence:
    def __init__(self, node, require_depth=True):
        self.node = node
        # Depth is recorded whenever it is published, but it only gates the
        # start when the mission actually navigates with the depth layer.
        self.required = REQUIRED | DEPTH_REQUIRED if require_depth else REQUIRED
        self.writer = None
        self.failed = False
        self.last_sample = {}
        self.last_received = {}
        self.static_transforms = {}
        self.latest_maps = {}
        latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(TFMessage, '/tf_static', self.on_static_tf, latched)
        for topic, (msg_type, _) in STREAMS.items():
            # Reliable raw stereo frames can be fragmented across the wired connection.
            qos = latched if topic in LATCHED else (
                QoSProfile(depth=2) if topic == '/oakd/stereo/image_raw' else qos_profile_sensor_data)
            node.create_subscription(get_message(msg_type), topic, self.callback(topic), qos, raw=True)

    def on_static_tf(self, message):
        for transform in message.transforms:
            self.static_transforms[transform.child_frame_id] = transform
        self.write('/tf_static', serialize_message(message))

    def callback(self, topic):
        max_hz = STREAMS[topic][1]

        def receive(data):
            now = time.monotonic()
            if topic in self.required:
                self.last_received[topic] = now
            if topic in LATCHED:
                self.latest_maps[topic] = data
            if self.writer is None:
                return
            if max_hz and now - self.last_sample.get(topic, -float('inf')) < 1 / max_hz:
                return
            self.last_sample[topic] = now
            self.write(topic, data)

        return receive

    def ready(self):
        now = time.monotonic()
        return not self.failed and all(now - self.last_received.get(topic, -float('inf')) < 2.
                                       for topic in self.required)

    def write(self, topic, data):
        if self.writer is None:
            return
        try:
            self.writer.write(topic, data, self.node.get_clock().now().nanoseconds)
        except (RuntimeError, OSError) as error:
            self.fail(error)

    def fail(self, error):
        self.failed = True
        self.node.get_logger().error(f'Drive evidence recording failed: {error}')
        self.close()

    def on_status(self, directory, message, state):
        if self.writer is None and not self.failed and state != 'FINISHED':
            try:
                self.writer = rosbag2_py.SequentialWriter()
                self.writer.open(
                    rosbag2_py.StorageOptions(uri=str(directory / 'drive_bag'), storage_id='mcap',
                                              max_bagfile_size=256 * 1024 * 1024),
                    rosbag2_py.ConverterOptions('cdr', 'cdr'))
                types = {topic: msg_type for topic, (msg_type, _) in STREAMS.items()}
                types.update({'/tf_static': 'tf2_msgs/msg/TFMessage', '/osp/status': 'std_msgs/msg/String'})
                for topic, msg_type in types.items():
                    self.writer.create_topic(rosbag2_py.TopicMetadata(
                        id=0, name=topic, type=msg_type, serialization_format='cdr'))
            except (RuntimeError, OSError) as error:
                self.fail(error)
                return
            for topic, data in self.latest_maps.items():
                self.write(topic, data)
            if self.static_transforms:
                static_tf = TFMessage(transforms=list(self.static_transforms.values()))
                self.write('/tf_static', serialize_message(static_tf))
        self.write('/osp/status', serialize_message(message))
        if state == 'FINISHED':
            self.close()

    def close(self):
        if self.writer is None:
            return
        writer, self.writer = self.writer, None
        try:
            writer.close()
        except (RuntimeError, OSError) as error:
            self.failed = True
            self.node.get_logger().error(f'Could not close drive evidence: {error}')
