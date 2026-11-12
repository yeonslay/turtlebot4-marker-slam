"""Anchor fresh SLAM to the stationary start pose without resetting robot odometry."""
import math
import time

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener, StaticTransformBroadcaster


class OriginAnchor(Node):
    def __init__(self):
        super().__init__('origin_anchor')
        self.max_sensor_future_offset = self.declare_parameter('max_sensor_future_offset',0.0).value
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer,self)
        self.broadcaster = StaticTransformBroadcaster(self)
        self.stationary_since = None
        self.last_odom = -math.inf
        self.anchored = False
        self.create_subscription(Odometry,'/odom',self.on_odom,qos_profile_sensor_data)
        self.create_timer(.1,self.tick)

    def on_odom(self,msg):
        self.last_odom = time.monotonic()
        speed = math.hypot(msg.twist.twist.linear.x,msg.twist.twist.linear.y)
        if speed > .02 or abs(msg.twist.twist.angular.z) > .03:
            self.stationary_since = None
        elif self.stationary_since is None:
            self.stationary_since = time.monotonic()

    def tick(self):
        if self.anchored or self.stationary_since is None:
            return
        if time.monotonic()-self.stationary_since < 1 or time.monotonic()-self.last_odom > 1:
            return
        if not self.buffer.can_transform('odom','base_link',Time()):
            return
        initial = self.buffer.lookup_transform('odom','base_link',Time())
        age = (self.get_clock().now()-Time.from_msg(initial.header.stamp)).nanoseconds/1e9
        if not -self.max_sensor_future_offset <= age < 1:
            return
        p,q = initial.transform.translation,initial.transform.rotation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        c,s = math.cos(yaw),math.sin(yaw)
        anchored = TransformStamped()
        anchored.header.stamp = self.get_clock().now().to_msg()
        anchored.header.frame_id = 'mission_odom'
        anchored.child_frame_id = 'odom'
        anchored.transform.translation.x = -c*p.x-s*p.y
        anchored.transform.translation.y = s*p.x-c*p.y
        anchored.transform.rotation.z = math.sin(-yaw/2)
        anchored.transform.rotation.w = math.cos(-yaw/2)
        self.broadcaster.sendTransform(anchored)
        self.anchored = True
        self.get_logger().info('Start anchored: map -> mission_odom -> odom -> base_link')


def main(args=None):
    rclpy.init(args=args)
    node = OriginAnchor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
