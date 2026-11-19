"""Bounded ROS diagnostics; outputs stay under run/ and never command motion."""
import json
import math
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from nav_msgs.msg import OccupancyGrid, Odometry
from std_msgs.msg import String
from rclpy.qos import QoSProfile, DurabilityPolicy
from scipy import ndimage
from tf2_ros import Buffer, TransformListener
from rclpy.time import Time
from osp_project.mission import grid_from_msg
from osp_project.sim_world import target_hidden


class Probe(Node):
    def __init__(self):
        super().__init__('osp_probe')
        self.output = Path('run/probe')
        self.output.mkdir(parents=True,exist_ok=True)
        self.data = {}
        self.grid = None
        self.seen_ids = set()
        self.camera_frames = 0
        self.bridge = CvBridge()
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer,self)
        self.create_subscription(Image,'/oakd/rgb/preview/image_raw',self.image,qos_profile_sensor_data)
        self.create_subscription(CameraInfo,'/oakd/rgb/preview/camera_info',self.info,qos_profile_sensor_data)
        self.create_subscription(LaserScan,'/scan',self.scan,qos_profile_sensor_data)
        self.create_subscription(String,'/osp/status',self.status,10)
        self.create_subscription(String,'/osp/observations',self.observations,10)
        self.create_subscription(OccupancyGrid,'/map',self.map,
                                 QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Odometry,'/sim_ground_truth_pose',self.truth,qos_profile_sensor_data)

    def truth(self,msg):
        p,q = msg.pose.pose.position,msg.pose.pose.orientation
        self.data['simulator_pose'] = dict(x=p.x,y=p.y,yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))

    def map(self,msg):
        self.grid = grid_from_msg(msg)

    def image(self,msg):
        pixels = self.bridge.imgmsg_to_cv2(msg,'bgr8')
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        if hasattr(cv2.aruco,'ArucoDetector'):
            _,ids,_ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(pixels)
        else:
            _,ids,_ = cv2.aruco.detectMarkers(pixels,dictionary)
        self.camera_frames += 1
        if ids is not None:
            self.seen_ids.update(int(i) for i in ids.flatten())
        self.data['image'] = dict(frame=msg.header.frame_id,width=msg.width,height=msg.height,
                                  ids=[] if ids is None else ids.flatten().tolist())
        cv2.imwrite(str(self.output/'camera.png'),pixels)

    def info(self,msg):
        fx,cx = msg.k[0],msg.k[2]
        fov = math.degrees(math.atan2(cx,fx)+math.atan2(msg.width-cx,fx)) if fx>0 else None
        self.data['camera_info'] = dict(frame=msg.header.frame_id,width=msg.width,height=msg.height,
                                        fx=fx,cx=cx,horizontal_fov_deg=fov)

    def scan(self,msg):
        finite = np.array(msg.ranges)
        finite = finite[np.isfinite(finite)]
        self.data['scan'] = dict(frame=msg.header.frame_id,valid=len(finite),
                                 minimum=float(finite.min()) if len(finite) else None)

    def status(self,msg):
        self.data['status'] = json.loads(msg.data)

    def observations(self,msg):
        self.data['observations'] = json.loads(msg.data)


def main(validate_start=False):
    rclpy.init()
    node = Probe()
    deadline = time.monotonic()+8
    while time.monotonic() < deadline:
        rclpy.spin_once(node,timeout_sec=.1)
    node.data.update(camera_frames=node.camera_frames,seen_ids=sorted(node.seen_ids))
    valid = True
    if validate_start:
        scene = json.loads(Path('run/simulation/scene.json').read_text())
        if 'robot_start_expected' in scene:
            expected,actual = scene['robot_start_expected'],node.data.get('simulator_pose')
            valid = actual is not None and node.camera_frames >= 10
            check = dict(seed=scene['seed'],passed=False)
            if actual is not None:
                error = math.hypot(actual['x']-expected['x'],actual['y']-expected['y'])
                angle_error = abs(math.atan2(math.sin(actual['yaw']-expected['yaw']),math.cos(actual['yaw']-expected['yaw'])))
                box_names = {body['name'] for body in scene['obstacles']}
                box_targets = [t for t in scene['targets'] if t.get('attached_to') in box_names]
                margin = min(((actual['x']-t['x'])*math.cos(t['yaw'])+(actual['y']-t['y'])*math.sin(t['yaw'])
                              for t in box_targets),default=None)
                hidden = all(target_hidden(scene,actual,t) for t in scene['targets'])
                visible = node.seen_ids & {t['id'] for t in scene['targets']}
                valid = valid and error < .15 and angle_error < .15 and hidden and not visible
                check.update(position_error_m=error,heading_error_rad=angle_error,
                             minimum_backside_margin_m=margin,all_targets_hidden_geometry=hidden,visible_target_ids=sorted(visible))
            check['passed'] = bool(valid)
            node.data['start_check'] = check
    for frame in ('odom','base_link'):
        if node.buffer.can_transform('map',frame,Time()):
            tf = node.buffer.lookup_transform('map',frame,Time()).transform
            node.data['map_from_'+frame] = dict(translation=[tf.translation.x,tf.translation.y,tf.translation.z],
                quaternion=[tf.rotation.x,tf.rotation.y,tf.rotation.z,tf.rotation.w])
    if node.grid is not None and 'map_from_base_link' in node.data:
        position = node.data['map_from_base_link']['translation'][:2]
        _,distances = node.grid.reachable(position,.30)
        row,col = node.grid.index(*position)
        free = (node.grid.cells >= 0) & (node.grid.cells <= 25)
        clearance = ndimage.distance_transform_edt(np.pad(free,1))[1:-1,1:-1]*node.grid.resolution
        node.data['planner'] = dict(reachable_cells=int(np.isfinite(distances).sum()),
            robot_cell=int(node.grid.cells[row,col]) if node.grid.inside(row,col) else None,
            clearance_m=float(clearance[row,col]) if node.grid.inside(row,col) else None)
    text = json.dumps(node.data,indent=2)
    (node.output/'probe.json').write_text(text)
    if validate_start and 'start_check' in node.data:
        archive = Path('run/simulation')/f"seed_{node.data['start_check']['seed']}"
        archive.mkdir(parents=True,exist_ok=True)
        (archive/'start_check.json').write_text(text)
        if node.camera_frames:
            (archive/'start_camera.png').write_bytes((node.output/'camera.png').read_bytes())
    print(text)
    node.destroy_node()
    rclpy.shutdown()
    if not valid:
        raise RuntimeError('Randomized simulation start check failed; inspect run/probe/probe.json')
    return node.data


if __name__ == '__main__':
    main()
