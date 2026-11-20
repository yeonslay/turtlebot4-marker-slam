"""Remove SLAM obstacle traces from the navigation map using fresh LiDAR rays."""

import math
from collections import deque

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from osp_project.core import Grid


MAP_TOPIC = '/osp/navigation_map'
SCAN_MAX_AGE = .5
MAP_MAX_AGE = 3.
MAX_CLEAR_RANGE = 3.


def yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


def scan_clear_cells(grid, occupied, scan, sensor_pose):
    """A mapped cell is free only if adjacent measured rays pass beyond it."""
    evidence = np.zeros(grid.cells.shape, dtype=bool)
    ranges = np.asarray(scan.ranges)
    increment = scan.angle_increment
    if len(ranges) < 2 or not math.isfinite(increment) or increment == 0:
        return evidence
    if not math.isfinite(scan.angle_min) or not 0 <= scan.range_min < scan.range_max:
        return evidence

    sx, sy, heading = sensor_pose
    rows, cols = occupied
    x, y = grid.world(rows, cols)
    dx, dy = x - sx, y - sy
    distance = np.hypot(dx, dy)
    # Leave room for the full cell and minor scan/map registration differences.
    margin = .08 + grid.resolution / math.sqrt(2)
    nearby = (distance > scan.range_min) & (distance + margin <= MAX_CLEAR_RANGE)
    rows, cols = rows[nearby], cols[nearby]
    angles = np.arctan2(dy[nearby], dx[nearby]) - heading - scan.angle_min
    indices = np.mod(np.sign(increment) * angles, 2*np.pi) / abs(increment)
    left = indices.astype(np.intp)
    in_sweep = left + 1 < len(ranges)
    left = left[in_sweep]
    far_edge = distance[nearby][in_sweep] + margin

    valid = np.isfinite(ranges) & (ranges > scan.range_min) & (ranges < scan.range_max)
    clear = (valid[left] & valid[left + 1] & (ranges[left] > far_edge)
             & (ranges[left + 1] > far_edge))
    evidence[rows[in_sweep][clear], cols[in_sweep][clear]] = True

    # A fresh hit vetoes clearing in its own cell and immediate neighbours.
    hit_indices = np.flatnonzero(valid & (ranges <= MAX_CLEAR_RANGE + margin))
    hit_angles = scan.angle_min + hit_indices*increment + heading
    hit_rows, hit_cols = grid._fractional_indices(
        sx + ranges[hit_indices]*np.cos(hit_angles),
        sy + ranges[hit_indices]*np.sin(hit_angles))
    hit_rows = np.floor(hit_rows).astype(np.intp)
    hit_cols = np.floor(hit_cols).astype(np.intp)
    height, width = evidence.shape
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr, cc = hit_rows + dr, hit_cols + dc
            inside = (rr >= 0) & (rr < height) & (cc >= 0) & (cc < width)
            evidence[rr[inside], cc[inside]] = False
    return evidence


class NavigationMap(Node):
    def __init__(self):
        super().__init__('navigation_map')
        raw_topic = self.declare_parameter('source_map_topic', '/map').value
        scan_topic = self.declare_parameter('scan_topic', '/scan').value
        self.future_offset = self.declare_parameter('max_sensor_future_offset', .0).value
        self.map_msg = self.grid = self.occupied = None
        self.pending_scan = None
        self.last_scan_time = None
        self.last_map_time = None
        self.history = deque(maxlen=3)
        self.last_clear = None
        self.map_dirty = False
        transient = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(OccupancyGrid, MAP_TOPIC, transient)
        self.create_subscription(OccupancyGrid, raw_topic, self.on_map, transient)
        self.create_subscription(LaserScan, scan_topic, self.on_scan, qos_profile_sensor_data)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.create_timer(.1, self.update)

    def on_map(self, msg):
        info = msg.info
        if (not msg.header.frame_id or info.resolution <= 0
                or not info.width or not info.height or len(msg.data) != info.width*info.height):
            return
        origin = info.origin
        if (self.map_msg is None or self.map_msg.header.frame_id != msg.header.frame_id
                or (self.map_msg.info.resolution, self.map_msg.info.origin) != (info.resolution, origin)
                or self.grid.cells.shape != (info.height, info.width)):
            self.history.clear()
            self.last_clear = None
        self.map_msg = msg
        cells = np.asarray(msg.data,dtype=np.int8).reshape(info.height,info.width)
        occupied = cells >= 65
        for evidence in self.history:
            evidence &= occupied
        self.grid = Grid(cells, info.resolution, (origin.position.x, origin.position.y, yaw(origin.orientation)))
        self.occupied = np.nonzero(occupied)
        self.last_map_time = self.get_clock().now()
        self.map_dirty = True

    def on_scan(self, scan):
        self.pending_scan = scan

    def update(self):
        if self.grid is None:
            return
        now = self.get_clock().now()
        if (self.last_scan_time is not None
                and not -self.future_offset <= (now-self.last_scan_time).nanoseconds/1e9 <= SCAN_MAX_AGE):
            self.last_scan_time = None
            self.history.clear()
        map_fresh = 0 <= (now-self.last_map_time).nanoseconds/1e9 <= MAP_MAX_AGE
        if not map_fresh:
            self.history.clear()
        elif self.pending_scan is not None:
            self.process_scan(now)

        clear = np.logical_and.reduce(self.history) if len(self.history) == 3 else None
        if clear is not None and not clear.any():
            clear = None
        if not self.map_dirty and np.array_equal(clear, self.last_clear):
            return
        self.last_clear = clear
        self.map_dirty = False
        if clear is None:
            self.publisher.publish(self.map_msg)
        else:
            cells = self.grid.cells.copy()
            cells[clear] = 0
            self.publisher.publish(OccupancyGrid(
                header=self.map_msg.header, info=self.map_msg.info, data=cells.ravel()))

    def process_scan(self, now):
        scan = self.pending_scan
        stamp = Time.from_msg(scan.header.stamp)
        age = (now-stamp).nanoseconds/1e9
        if (not -self.future_offset <= age <= SCAN_MAX_AGE
                or (self.last_scan_time is not None and stamp <= self.last_scan_time)):
            self.pending_scan = None
            return
        try:
            tf = self.buffer.lookup_transform(self.map_msg.header.frame_id, scan.header.frame_id, stamp)
        except TransformException:
            return  # Retry until the transform arrives or this scan expires.
        p, q = tf.transform.translation, tf.transform.rotation
        self.history.append(scan_clear_cells(self.grid, self.occupied, scan, (p.x, p.y, yaw(q))))
        self.last_scan_time = stamp
        self.pending_scan = None


def main():
    rclpy.init()
    node = NavigationMap()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
