"""Capture real Gazebo RGB renders from two stationary overview cameras."""
from functools import partial
from pathlib import Path
import json
import math
import subprocess
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from osp_project.sim_world import scene_bounds


class Capture(Node):
    def __init__(self,output,names=('overview','top')):
        super().__init__('osp_environment_capture')
        self.output = output
        self.bridge = CvBridge()
        self.saved = set()
        self.subs = [self.create_subscription(Image,f'/osp_capture/{name}/image',
                     partial(self.image,name),qos_profile_sensor_data)
                     for name in names]

    def image(self,name,msg):
        if name in self.saved:
            return
        pixels = self.bridge.imgmsg_to_cv2(msg,'bgr8')
        cv2.imwrite(str(self.output/f'{name}.png'),pixels)
        self.saved.add(name)


def main(marker_views=False):
    output = Path('run/marker_visibility' if marker_views else 'run/captures').resolve()
    output.mkdir(parents=True,exist_ok=True)
    scene = json.loads(Path('run/simulation/scene.json').read_text())
    xmin,xmax,ymin,ymax = scene_bounds(scene)
    width,length = xmax-xmin,ymax-ymin
    px,py,pz = -.9*width,-.75*length,1.15*max(width,length)
    pitch,yaw = math.atan2(pz,math.hypot(px,py)),math.atan2(-py,-px)
    top_width,top_height = (1200,1600) if length > width else (1600,1200)
    altitude = scene.get('wall_height',1.2)+1.10*max(width,length*top_width/top_height)/(2*math.tan(.9/2))
    cameras = [('overview',f'{px} {py} {pz} 0 {pitch} {yaw}',1.0,1600,1200),
               ('top',f'0 {(ymin+ymax)/2} {altitude} 0 {math.pi/2} {math.pi/2}',.9,top_width,top_height)]
    if scene.get('appearance')=='demo_room':
        cameras.append(('interior','-8.6 -4.7 1.45 0 .07 .40',1.2,1600,900))
    if marker_views:
        cameras = []
        for target in scene['targets']:
            angle = target['yaw']
            x,y = target['x']-math.cos(angle),target['y']-math.sin(angle)
            cameras.append((f"marker_{target['id']}",f"{x} {y} {target.get('z',.35)} 0 0 {angle}",1.2,640,480))
    for name,pose,fov,image_width,image_height in cameras:
        xml = f'''<sdf version="1.9"><model name="osp_capture_{name}">
        <static>true</static><pose>{pose}</pose><link name="camera_link">
        <sensor name="camera" type="camera"><always_on>true</always_on>
        <update_rate>2</update_rate><topic>/osp_capture/{name}/image</topic>
        <camera><horizontal_fov>{fov}</horizontal_fov>
        <image><width>{image_width}</width><height>{image_height}</height><format>R8G8B8</format></image>
        <clip><near>0.1</near><far>100</far></clip></camera>
        </sensor></link></model></sdf>'''
        path = output/f'{name}.sdf'
        path.write_text(xml)
        subprocess.run(['gz','service','-s','/world/warehouse/create',
                        '--reqtype','gz.msgs.EntityFactory','--reptype','gz.msgs.Boolean',
                        '--timeout','5000','--req',f'sdf_filename: "{path}"'],check=True)
    rclpy.init()
    node = Capture(output,[camera[0] for camera in cameras])
    log = (output/'bridge.log').open('w')
    bridge = subprocess.Popen(['ros2','run','ros_gz_bridge','parameter_bridge',
        *[f'/osp_capture/{camera[0]}/image@sensor_msgs/msg/Image[gz.msgs.Image' for camera in cameras]],
        stdout=log,stderr=subprocess.STDOUT)
    deadline = time.monotonic()+30
    while len(node.saved) < len(cameras) and time.monotonic() < deadline:
        rclpy.spin_once(node,timeout_sec=.2)
    saved = sorted(node.saved)
    bridge.terminate()
    bridge.wait(timeout=10)
    log.close()
    # These diagnostic cameras should not consume rendering time during a trial.
    for name,*_ in cameras:
        subprocess.run(['gz','service','-s','/world/warehouse/remove',
                        '--reqtype','gz.msgs.Entity','--reptype','gz.msgs.Boolean',
                        '--timeout','5000','--req',f'name: "osp_capture_{name}", type: MODEL'],check=True)
    node.destroy_node()
    rclpy.shutdown()
    print('Captured:',saved)
    if marker_views:
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        detections = {}
        for target in scene['targets']:
            frame = cv2.imread(str(output/f"marker_{target['id']}.png"))
            if frame is None:
                return 1
            if hasattr(cv2.aruco,'ArucoDetector'):
                _,ids,_ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(frame)
            else:
                _,ids,_ = cv2.aruco.detectMarkers(frame,dictionary)
            detections[str(target['id'])] = [] if ids is None else ids.flatten().tolist()
        (output/'detection_check.json').write_text(json.dumps(detections,indent=2))
        print('Marker visibility:',detections)
        return 0 if all(t['id'] in detections[str(t['id'])] for t in scene['targets']) else 1
    return 0 if len(saved) == len(cameras) else 1


if __name__ == '__main__':
    raise SystemExit(main())
