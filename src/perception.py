"""Synchronized ArUco detection and size-independent metric localization."""
import json
import time

import cv2
import message_filters
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from osp_project.core import (MARKER_MIN_EDGE_PX, depth_point, lidar_intersection, marker_edge_metres,
                              rotation, transform)


def tf_parts(tf):
    t, q = tf.transform.translation, tf.transform.rotation
    return [t.x,t.y,t.z], [q.x,q.y,q.z,q.w]


def shortest_edge(polygon):
    polygon = np.asarray(polygon,dtype=np.float32).reshape(4,2)
    return np.min(np.linalg.norm(polygon-np.roll(polygon,1,axis=0),axis=1))


def margin_grade(image,polygon,min_edge,*,narrow=False,partial=False):
    """Return 4 for a complete rim or 3 for three clear sides when enabled."""
    polygon = np.asarray(polygon,dtype=np.float32).reshape(4,2)
    if shortest_edge(polygon) < min_edge:
        return 0
    # ORIGINAL has seven cells including its black border. Sample half a cell
    # outside it; this rejects rectangular scene edges without banning any ID.
    mapping = cv2.getPerspectiveTransform(polygon,np.float32([[8,8],[64,8],[64,64],[8,64]]))
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    patch = cv2.warpPerspective(gray,mapping,(72,72),borderValue=0)
    low,high = np.quantile(patch[8:64,8:64],[.1,.9])
    if high-low < 40:
        return 0
    threshold = (low+high)/2
    if narrow:
        # The decoded outline can fall on either side of a narrow paper rim.
        # Search across it, staying within half the black border cell on the inside.
        edges = ((patch[4:13,14:59],patch[0,14:59]),(patch[60:69,14:59],patch[-1,14:59]),
                 (patch[14:59,4:13].T,patch[14:59,0]),(patch[14:59,60:69].T,patch[14:59,-1]))
        coverage = []
        for strip,backing in edges:
            peak = strip.max(axis=0)
            # A subpixel rim blends with its backing; it must still make a
            # distinct local peak relative to both the black marker and backing.
            bright = (peak > threshold) | ((peak > low+.30*(high-low)) & (peak > backing+.15*(high-low)))
            coverage.append(np.mean(bright))
        if min(coverage) >= .8:
            return 4
        return 3 if sum(fraction >= .9 for fraction in coverage) >= 3 else 0
    strips = [patch[3:6,8:64],patch[66:69,8:64],patch[8:64,3:6],patch[8:64,66:69]]
    coverage = [np.mean(strip > threshold) for strip in strips]
    if min(coverage) >= .8:
        return 4
    return 3 if partial and sum(fraction >= .9 for fraction in coverage) >= 3 else 0


def has_white_margin(image,polygon,min_edge=MARKER_MIN_EDGE_PX,*,narrow=False):
    return margin_grade(image,polygon,min_edge,narrow=narrow) == 4


def thin_marker_detector(dictionary):
    # OpenCV 4.6 can merge the paper outline with the black marker outline
    # before decoding. Keep close contours distinct for the weak-only retry.
    if hasattr(cv2.aruco,'ArucoDetector'):
        params = cv2.aruco.DetectorParameters()
        params.minMarkerDistanceRate = .01
        return cv2.aruco.ArucoDetector(dictionary,params).detectMarkers
    params = cv2.aruco.DetectorParameters_create()
    params.minMarkerDistanceRate = .01
    return lambda frame: cv2.aruco.detectMarkers(frame,dictionary,parameters=params)


def recover_thin_candidates(image,rejected,detect,known_ids):
    # Limit the cost in clutter: retry the three largest rejected quads, each
    # as a small crop. Coordinates and size gates always refer to the source.
    boxes = [cv2.boundingRect(p) for p in rejected if shortest_edge(p) >= 16]
    for x,y,w,h in sorted(boxes,key=lambda box:box[2]*box[3],reverse=True)[:3]:
        pad = max(6,round(.2*max(w,h)))
        left,top = max(0,x-pad),max(0,y-pad)
        crop = image[top:y+h+pad,left:x+w+pad]
        height,width = crop.shape[:2]
        scale = min(1.,160/max(height,width))
        if scale < 1:
            crop = cv2.resize(crop,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        corners,ids,_ = detect(crop)
        if ids is None:
            continue
        for value,p in zip(ids.flatten(),corners):
            marker_id = int(value)
            if marker_id in known_ids:
                continue
            polygon = p*np.float32([width/crop.shape[1],height/crop.shape[0]])+np.float32([left,top])
            yield marker_id,polygon


def read_marker_candidates(image, detect, retry_upscaled, *, weak_candidates=None, thin_detect=None,
                           tracking_candidates=None):
    """Read strict bearings and positions; collect thin-margin candidates separately."""
    def decode(frame, scale):
        corners,ids,rejected = detect(frame)
        decoded = [] if ids is None else [(int(i),p/scale) for i,p in zip(ids.flatten(),corners)]
        return decoded,rejected

    decoded,rejected = decode(image,1)
    bearings = dict(decoded)
    # Preserve the position pipeline's original decision to retry at 2x.
    qualified = [(i, p) for i, p in decoded if has_white_margin(image, p, min_edge=8)]
    if retry_upscaled and not qualified:
        enlarged = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        decoded,_ = decode(enlarged,2)
        for i, p in decoded:
            bearings.setdefault(i, p)
        qualified = [(i, p) for i, p in decoded if has_white_margin(image, p, min_edge=8)]
        bearings.update(qualified)
    strict_bearings = []
    qualified_ids = {i for i,_ in qualified}
    known_ids = qualified_ids.copy()
    if weak_candidates is not None:
        known_ids.update(i for i,_ in weak_candidates)
    three_sided = {}

    def collect_weak(marker_id,polygon):
        grade = margin_grade(image,polygon,16,narrow=True)
        if grade == 4:
            known_ids.add(marker_id)
            weak_candidates.append((marker_id,polygon))
        elif grade == 3:
            # A later crop of the same ID may still supply a full, measurable rim.
            three_sided.setdefault(marker_id,polygon)

    for marker_id,polygon in bearings.items():
        grade = margin_grade(image,polygon,8,partial=tracking_candidates is not None)
        if grade == 4:
            strict_bearings.append((marker_id,polygon))
            known_ids.add(marker_id)
        else:
            if grade == 3 and shortest_edge(polygon) >= 10:
                tracking_candidates.append((marker_id,polygon))
            if weak_candidates is not None and marker_id not in known_ids:
                collect_weak(marker_id,polygon)
    if weak_candidates is not None:
        if thin_detect is not None:
            for marker_id,polygon in recover_thin_candidates(image,rejected,thin_detect,known_ids):
                collect_weak(marker_id,polygon)
        weak_candidates.extend((i,p) for i,p in three_sided.items() if i not in known_ids)
    return strict_bearings, [(i,p) for i,p in qualified if has_white_margin(image,p)]


class Perception(Node):
    def __init__(self):
        super().__init__('perception')
        defaults = dict(rgb_topic='/oakd/rgb/preview/image_raw',
                        camera_info_topic='/oakd/rgb/preview/camera_info',
                        depth_topic='/oakd/stereo/image_raw', scan_topic='/scan',
                        localization_mode='lidar', rgb_rectified=False, retry_upscaled=False,
                        depth_alignment_verified=False,
                        base_frame='base_link', map_frame='map',
                        sync_slop=.08, max_sensor_age=.5, max_sensor_future_offset=0.0, max_processing_hz=8.0,
                        min_depth=.25, max_depth=5.0,
                        # Largest printed marker side in metres; 0 disables the check.
                        max_marker_size=.45,track_partial_margin=False)
        for key,value in defaults.items():
            self.declare_parameter(key,value)
        self.cfg = {key:self.get_parameter(key).value for key in defaults}
        if self.cfg['localization_mode'] not in ('depth','lidar'):
            raise ValueError('localization_mode must be depth or lidar')
        if self.cfg['localization_mode'] == 'depth' and not self.cfg['depth_alignment_verified']:
            raise ValueError('Verify RGB-aligned depth and set depth_alignment_verified=true first')
        self.bridge = CvBridge()
        self.buffer = Buffer(cache_time=Duration(seconds=30))
        self.listener = TransformListener(self.buffer,self)
        self.info = None
        self.last_processed = 0.0
        self.pending_pair = None
        if self.cfg['max_sensor_future_offset'] > 0:
            self.create_timer(.02,self.retry_pair)
        self.publisher = self.create_publisher(String,'/osp/observations',10)
        self.create_subscription(CameraInfo,self.cfg['camera_info_topic'],self.on_info,qos_profile_sensor_data)
        self.rgb = message_filters.Subscriber(self,Image,self.cfg['rgb_topic'],qos_profile=qos_profile_sensor_data)
        if self.cfg['localization_mode'] == 'depth':
            self.ranger = message_filters.Subscriber(self,Image,self.cfg['depth_topic'],qos_profile=qos_profile_sensor_data)
        else:
            self.ranger = message_filters.Subscriber(self,LaserScan,self.cfg['scan_topic'],qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb,self.ranger],queue_size=15,slop=self.cfg['sync_slop'])
        self.sync.registerCallback(self.on_pair)
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        self.detector = (cv2.aruco.ArucoDetector(self.dictionary,cv2.aruco.DetectorParameters())
                         if hasattr(cv2.aruco,'ArucoDetector') else None)
        self.thin_detector = thin_marker_detector(self.dictionary)
        self.get_logger().info('ArUco ORIGINAL ready; no learned model. Waiting for synchronized sensors.')

    def on_info(self,msg):
        self.info = msg

    def lookup(self,target,source,stamp):
        when = Time.from_msg(stamp)
        if not source or not self.buffer.can_transform(target,source,when):
            return None
        return tf_parts(self.buffer.lookup_transform(target,source,when))

    def retry_pair(self):
        if self.pending_pair is not None:
            rgb,ranger = self.pending_pair
            self.pending_pair = None
            self.on_pair(rgb,ranger)

    def camera_ray(self,polygon,k):
        center = np.mean(polygon.reshape(4,2),axis=0).astype(float).reshape(1,1,2)
        if self.cfg['rgb_rectified']:
            return np.linalg.solve(k,[*center.flatten(),1.0])
        if self.info.distortion_model in ('plumb_bob','rational_polynomial'):
            xy = cv2.undistortPoints(center,k,np.array(self.info.d))
        elif self.info.distortion_model == 'equidistant':
            xy = cv2.fisheye.undistortPoints(center,k,np.array(self.info.d))
        else:
            return None
        return np.array([*xy.flatten(),1.0])

    def on_pair(self,rgb,ranger):
        now = time.monotonic()
        if self.pending_pair is not None or now-self.last_processed < 1/self.cfg['max_processing_hz']:
            return
        stamp = Time.from_msg(rgb.header.stamp)
        age = (self.get_clock().now()-stamp).nanoseconds/1e9
        future_offset = self.cfg['max_sensor_future_offset']
        if not -future_offset <= age <= self.cfg['max_sensor_age'] or self.info is None:
            return
        base_to_map = self.lookup(self.cfg['map_frame'],self.cfg['base_frame'],rgb.header.stamp)
        if base_to_map is None:
            # TF can arrive after the image. Retry this pair until its age limit.
            if future_offset > 0:
                self.pending_pair = rgb,ranger
            return
        self.last_processed = now
        if (self.info.width,self.info.height) != (rgb.width,rgb.height):
            return
        if self.info.header.frame_id != rgb.header.frame_id:
            return
        k = np.array(self.info.k).reshape(3,3)
        if k[0,0] <= 0 or k[1,1] <= 0:
            return
        if self.cfg['rgb_rectified']:
            k = np.array(self.info.p).reshape(3,4)[:,:3]
            if k[0,0] <= 0 or k[1,1] <= 0:
                return
        image = self.bridge.imgmsg_to_cv2(rgb,'bgr8')
        detect = (self.detector.detectMarkers if self.detector is not None
                  else lambda frame: cv2.aruco.detectMarkers(frame, self.dictionary))
        weak_candidates,tracking_candidates = [],[]
        rgb_candidates,metric_candidates = read_marker_candidates(
            image,detect,self.cfg.get('retry_upscaled',False),weak_candidates=weak_candidates,
            thin_detect=self.thin_detector,
            tracking_candidates=tracking_candidates if self.cfg['track_partial_margin'] else None)
        sensor_to_base = self.lookup(self.cfg['base_frame'],rgb.header.frame_id,rgb.header.stamp)
        if sensor_to_base is None:
            return
        bearings,weak_bearings,tracking_bearings = [],[],[]
        for candidates,output in ((rgb_candidates,bearings),(weak_candidates,weak_bearings),
                                  (tracking_candidates,tracking_bearings)):
            for marker_id,polygon in candidates:
                ray = self.camera_ray(polygon,k)
                if ray is not None:
                    ray = rotation(base_to_map[1]) @ rotation(sensor_to_base[1]) @ ray
                    bearing = dict(id=marker_id,yaw=float(np.arctan2(ray[1],ray[0])))
                    if output is bearings:
                        corners = polygon.reshape(4,2)
                        edges = np.linalg.norm(corners-np.roll(corners,1,axis=0),axis=1)
                        bearing['edge_ratio'] = float(edges.min()/edges.max())
                    output.append(bearing)
        depths, points = None,None
        if self.cfg['localization_mode'] == 'depth':
            if (ranger.width,ranger.height) != (rgb.width,rgb.height):
                return
            if ranger.header.frame_id != rgb.header.frame_id or ranger.encoding not in ('16UC1','32FC1'):
                return
            # This path deliberately accepts only rectified RGB + aligned depth.
            if not self.cfg['rgb_rectified']:
                return
            depths = self.bridge.imgmsg_to_cv2(ranger,'passthrough')
        else:
            laser_to_base = self.lookup(self.cfg['base_frame'],ranger.header.frame_id,ranger.header.stamp)
            if laser_to_base is None:
                return
            ranges = np.asarray(ranger.ranges)
            angles = ranger.angle_min + np.arange(len(ranges))*ranger.angle_increment
            good = np.isfinite(ranges) & (ranges >= ranger.range_min) & (ranges <= ranger.range_max)
            if np.count_nonzero(good) < 4:
                return
            # Preserve invalid beam positions as NaN, preventing fits across scan gaps.
            points = np.column_stack((ranges*np.cos(angles),ranges*np.sin(angles),np.zeros(len(ranges))))
            points[~good] = np.nan
            points = transform(points,*laser_to_base)
        detections,weak_detections = [],[]
        oversized = set()
        range_candidates = list(metric_candidates)
        weak_ids = {i for i,_ in weak_candidates}
        if points is not None:
            range_candidates.extend(weak_candidates)
        for marker_id,polygon in range_candidates:
            polygon = polygon.reshape(4,2).astype(float)
            if depths is not None:
                scale = .001 if ranger.encoding == '16UC1' else 1.0
                p = depth_point(depths,polygon,k,scale,self.cfg['min_depth'],self.cfg['max_depth'])
                point = None if p is None else transform(p,*sensor_to_base)
                depth = None if p is None else float(p[2])
            else:
                ray = self.camera_ray(polygon,k)
                if ray is None:
                    continue
                along_axis = 1/np.linalg.norm(ray)
                ray = rotation(sensor_to_base[1]) @ ray
                point = lidar_intersection(sensor_to_base[0],ray,points)
                depth = (None if point is None else
                         float(np.linalg.norm(np.asarray(point)-sensor_to_base[0])*along_axis))
            if point is None or not np.all(np.isfinite(point)):
                continue
            # A dark box face on a light wall decodes as a marker from far away.
            # Its range gives its real size, which no printed marker reaches.
            size = marker_edge_metres(polygon,depth,k[0,0])
            if 0 < self.cfg['max_marker_size'] < size:
                oversized.add(int(marker_id))
                continue
            mapped = transform(point,*base_to_map)
            detection = dict(id=int(marker_id),point=mapped.tolist(),size=size)
            if marker_id in weak_ids:
                if has_white_margin(image,polygon,min_edge=24,narrow=True):
                    weak_detections.append(detection)
            else:
                detections.append(detection)
        seen = [i for i, _ in metric_candidates if i not in oversized]
        bearings = [b for b in bearings if b['id'] not in oversized]
        weak_bearings = [b for b in weak_bearings if b['id'] not in oversized]
        payload = dict(stamp=stamp.nanoseconds/1e9,frame=self.cfg['map_frame'],
                       robot=base_to_map[0],ids=seen,
                       detections=detections,bearings=bearings,weak_bearings=weak_bearings,
                       weak_detections=weak_detections,mode=self.cfg['localization_mode'],
                       tracking_bearings=[b for b in tracking_bearings if b['id'] not in oversized],
                       range_stamp_ns=Time.from_msg(ranger.header.stamp).nanoseconds,
                       fx=float(k[0,0]),oversized=sorted(oversized))
        heading = rotation(base_to_map[1])[:,0]
        payload['robot_yaw'] = float(np.arctan2(heading[1],heading[0]))
        self.publisher.publish(String(data=json.dumps(payload,allow_nan=False)))


def main(args=None):
    rclpy.init(args=args)
    node = Perception()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
