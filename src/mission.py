"""Single owner of Nav2 goals; asynchronous actions keep deadlines responsive."""
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from irobot_create_msgs.msg import AudioNote, AudioNoteVector, HazardDetection, HazardDetectionVector
from nav2_msgs.action import NavigateToPose, Spin
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan, PointCloud2
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener

from osp_project.core import (Grid, TargetRegistry, plan_mission_goal, rotation,
                              camera_surface_evidence, connected_nav_cells, observed_surface_mask,
                              marker_detection_range, nav_start_problem)


def yaw(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))


def grid_from_msg(msg):
    p = msg.info.origin
    return Grid(np.array(msg.data,dtype=np.int16).reshape(msg.info.height,msg.info.width),
                msg.info.resolution,(p.position.x,p.position.y,yaw(p.orientation)))


class Mission(Node):
    def __init__(self):
        super().__init__('mission')
        defaults = dict(map_frame='map',base_frame='base_link',odom_frame='odom',
                        map_topic='/map',scan_topic='/scan',odom_topic='/odom',
                        cmd_vel_topic='/cmd_vel',stamped_cmd_vel=True,marker_audio_topic='',
                        duration=600.0,time_limit_enabled=True,target_count=3,finish_on_all_approached=True,clearance=.30,
                        mission_time_source='steady',
                        health_grace=0.0,marker_size=0.0,
                        navigation_retry_limit=0,navigation_retry_delay=.75,navigation_retry_wait=5.0,
                        sensor_timeout=2.0,recorder_timeout=2.0,max_sensor_future_offset=0.0,map_timeout=15.0,goal_timeout=50.0,
                        confirmation_hits=5,observation_dwell=2.0,
                        target_association_radius=.35,
                        blocked_ttl=60.0,visited_ttl=120.0,
                        mapping_weight=.4,mapping_gain_cap=4.0,local_goal_radius=6.0,surface_standoff=1.5,
                        camera_observation_range=2.2,
                        record_transit_views=False,rgb_candidate_approach=False,frontier_first=False,
                        grounded_surface_coverage=False,rgb_reacquire_view=False,rgb_keep_view=False,rgb_edge_step=False,
                        rgb_position_recheck=False,rgb_approach_guard=False,
                        complete_nearby_object=False,simple_exploration=False,corridor_forward=False,
                        grouped_surface_scoring=False,
                        face_revisit_scheduler=False,face_revisit_age=90.,face_revisit_quota=3,
                        face_revisit_cost_aware=False,face_revisit_bounded=False,
                        object_face_commitment=False,
                        region_sweep=False,region_size=4.,region_object_priority=False,region_refresh_faces=False,region_face_budget=False,
                        global_object_revisit=False,
                        opportunistic_box_range=0.,frontier_min_gain=.5,retire_stale_frontiers=False,
                        translation_stall_timeout=0.,
                        approach_attempt_limit=3,
                        object_completion_range=0.,
                        confirmed_box_discount=1.,
                        nearby_box_inspection=False,
                        compact_surface_weight=1.0,
                        separate_final_yaw=False,
                        near_goal_recovery=True,stop_on_no_route=False,no_route_wait=0.0,
                        rear_goal_align_angle=0.0,rear_goal_stuck_time=2.0,
                        nav_goal_position_tolerance=0.0,settled_arrival_radius=0.0,
                        require_nav2_lifecycle=False,
                        frontier_block_radius=.65,
                        detour_costmap_topic='',detour_limit=0,detour_side='either',stationary_look_limit=0,
                        depth_obstacle_topic='',hazard_topic='',
                        stationary_goal_timeout=0.0,
                        viewpoint_routing=False,
                        route_commitment=0,
                        paired_box_views=False,
                        box_view_interval=0,
                        avoid_box_backtracking=False,
                        start_origin_tolerance=.30,start_heading_tolerance=.25)
        for key,value in defaults.items():
            self.declare_parameter(key,value)
        self.cfg = {key:self.get_parameter(key).value for key in defaults}
        if self.cfg['mission_time_source'] not in ('steady','ros'):
            raise ValueError('mission_time_source must be steady or ros')
        if self.cfg['duration'] <= 0 or self.cfg['target_count'] < 1:
            raise ValueError('duration and target_count must be positive')
        if self.cfg['health_grace'] < 0 or self.cfg['marker_size'] < 0:
            raise ValueError('health_grace and marker_size must be non-negative')
        if (self.cfg['navigation_retry_limit'] < 0 or self.cfg['navigation_retry_delay'] < 0
                or self.cfg['navigation_retry_wait'] <= self.cfg['navigation_retry_delay']):
            raise ValueError('Navigation retries require a non-negative limit/delay and wait > delay')
        if self.cfg['face_revisit_age']<=0 or self.cfg['face_revisit_quota']<1:
            raise ValueError('Face revisit age and quota must be positive')
        if self.cfg['region_size']<=0:
            raise ValueError('region_size must be positive')
        if (self.cfg['face_revisit_scheduler'] or self.cfg['object_face_commitment'] or self.cfg['region_sweep']) and not self.cfg['grounded_surface_coverage']:
            raise ValueError('Face revisit requires grounded camera surface evidence')
        if self.cfg['face_revisit_scheduler'] and self.cfg['object_face_commitment']:
            raise ValueError('Evaluate face aging and object commitment separately before combining them')
        if self.cfg['region_sweep'] and (self.cfg['face_revisit_scheduler'] or self.cfg['object_face_commitment']):
            raise ValueError('Region sweep replaces lower-level scheduling overrides')
        if self.cfg['box_view_interval'] < 0:
            raise ValueError('box_view_interval must be non-negative')
        if self.cfg['stationary_goal_timeout'] < 0:
            raise ValueError('stationary_goal_timeout must be non-negative')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer,self)
        self.nav = ActionClient(self,NavigateToPose,'/navigate_to_pose')
        self.spin_action = ActionClient(self,Spin,'/spin')
        if self.cfg['require_nav2_lifecycle']:
            self.nav_lifecycle = self.create_client(Trigger,'/lifecycle_manager_navigation/is_active')
            self.nav_lifecycle_future = None
            self.last_nav_active = -math.inf
            self.create_timer(.5,self.poll_nav_lifecycle)
        latched = QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.status_pub = self.create_publisher(String,'/osp/status',latched)
        velocity_type = TwistStamped if self.cfg['stamped_cmd_vel'] else Twist
        self.stop_pub = self.create_publisher(velocity_type,self.cfg['cmd_vel_topic'],10)
        self.marker_audio_pub = None
        self.sounded_markers = set()
        if self.cfg['marker_audio_topic'] and not self.get_parameter('use_sim_time').value:
            self.marker_audio_pub = self.create_publisher(AudioNoteVector,self.cfg['marker_audio_topic'],10)
        self.create_subscription(OccupancyGrid,self.cfg['map_topic'],self.on_map,latched)
        self.detour_costmap = None
        self.detour_costmap_time = -math.inf
        self.detour_attempts = 0
        self.detour_reference_yaw = None
        self.odom_position = None
        self.look_anchor = None
        self.stationary_looks = 0
        if self.cfg['detour_costmap_topic']:
            self.create_subscription(OccupancyGrid,self.cfg['detour_costmap_topic'],self.on_detour_costmap,latched)
        self.create_subscription(Odometry,self.cfg['odom_topic'],self.on_odom,qos_profile_sensor_data)
        self.create_subscription(LaserScan,self.cfg['scan_topic'],self.on_scan,qos_profile_sensor_data)
        if self.cfg['depth_obstacle_topic']:
            self.create_subscription(PointCloud2,self.cfg['depth_obstacle_topic'],self.on_depth_obstacles,qos_profile_sensor_data)
        if self.cfg['hazard_topic']:
            self.create_subscription(HazardDetectionVector,self.cfg['hazard_topic'],self.on_hazards,qos_profile_sensor_data)
        self.create_subscription(String,'/osp/observations',self.on_observations,10)
        self.create_subscription(String,'/osp/recorder_ready',self.on_recorder,10)
        self.create_service(Trigger,'/osp/start',self.start)
        self.create_service(Trigger,'/osp/stop',self.stop)
        self.state,self.reason = 'READY','waiting_for_start'
        self.grid = None
        self.last_map = self.last_scan = self.last_odom = self.last_camera = self.last_recorder = -math.inf
        self.last_depth_obstacles = -math.inf
        self.hardware_hazard = None
        self.health_problem,self.health_problem_since,self.health_pauses = None,None,0
        self.observation_range = self.cfg['camera_observation_range']
        self.observation_standoff = self.cfg['surface_standoff']
        self.marker_range_limit = None
        self.speed,self.angular_speed = math.inf,math.inf
        self.stable_since = None
        self.started = None
        self.ended = None
        self.registry = TargetRegistry(min_hits=self.cfg['confirmation_hits'],
                                       association_radius=self.cfg['target_association_radius'])
        self.visited,self.blocked = [],[]
        self.approach_views = []
        self.inspected = []
        self.attempted_box_backs = []
        self.transit_views = []
        self.surface_observations = np.empty((0,4))
        self.surface_attempts = []
        self.face_revisit_state = None
        self.face_revisit_progress_score = 0
        self.face_revisit_progress_time = 0.
        self.object_commitment_state = None
        self.region_sweep_state = None
        self.plan_sequence = 0
        self.map_revision = 0
        self.coverage_frames = []
        self.last_coverage_stamp = -math.inf
        self.rgb_candidates = {}
        self.rgb_tracking_history = []
        self.rgb_tracking_refreshes = 0
        self.rgb_position_history = {}
        self.rgb_recheck_times = {}
        self.rgb_position_rechecks = 0
        self.rgb_recheck = None
        self.rgb_recheck_scans = set()
        self.rgb_recheck_seconds = 0.
        self.weak_bearing_history = {}
        self.weak_look_times = {}
        self.weak_look_id,self.weak_registry = None,None
        self.observe_from_stamp = None
        self.rgb_active = None
        self.rgb_paused = None
        self.rgb_resumptions = 0
        self.rgb_steps = 0
        self.rgb_until = 0.
        self.rgb_approaches = 0
        self.rgb_activation_evidence = None
        self.approach_attempts = {}
        self.deferred_targets = set()
        self.rgb_reacquired = False
        self.rgb_reacquisitions = 0
        self.rgb_end_reason = None
        self.last_frontier_check = 0.
        self.retired_frontiers = 0
        self.progress_anchor = None
        self.progress_since = 0.
        self.translation_stalls = 0
        self.near_goal_since = None
        self.near_goal_recoveries = 0
        self.stationary_goal_cancellations = 0
        self.scan_free_polygon = None
        self.plan_diagnostic = {}
        self.last_navigation_result = None
        self.navigation_retry_count = self.navigation_retries = 0
        self.navigation_goals_given_up = 0
        self.navigation_retry_reason = None
        self.route_tail = []
        self.goal = None
        self.goal_handle = None
        self.pending = False
        self.cancel_requested = False
        self.action_started = 0.0
        self.action_timeout = self.cfg['goal_timeout']
        self.action_kind = ''
        self.cancel_next = 'EXPLORE'
        self.observe_until = 0.0
        self.candidate_cooldown = {}
        self.rgb_candidate_cooldown = {}
        self.rgb_candidate_activations = 0
        self.stopped_since = None
        self.run_id = None
        self.last_select = 0.0
        self.no_route_since = None
        self.planner = ThreadPoolExecutor(max_workers=1)
        self.plan_future = None
        self.create_timer(.1,self.tick)
        self.create_timer(.5,self.publish_status)

    def on_map(self,msg):
        if msg.header.frame_id == self.cfg['map_frame'] and msg.info.resolution > 0:
            self.grid = grid_from_msg(msg)
            self.map_revision = getattr(self,'map_revision',0)+1
            self.last_map = time.monotonic()

    def on_detour_costmap(self,msg):
        if msg.header.frame_id == self.cfg['map_frame'] and msg.info.resolution > 0:
            self.detour_costmap = grid_from_msg(msg)
            self.detour_costmap_time = time.monotonic()

    def stamp_fresh(self,stamp):
        age = (self.get_clock().now()-Time.from_msg(stamp)).nanoseconds/1e9
        return -self.cfg['max_sensor_future_offset'] <= age < self.cfg['sensor_timeout']

    def on_scan(self,msg):
        ranges = np.asarray(msg.ranges)
        if self.stamp_fresh(msg.header.stamp) and np.count_nonzero(
                np.isfinite(ranges) & (ranges >= msg.range_min) & (ranges <= msg.range_max)) >= 4:
            self.last_scan = time.monotonic()
            usable = (np.isfinite(ranges) & (ranges >= msg.range_min)) | np.isposinf(ranges)
            full_sweep = abs(msg.angle_increment)*max(0,len(ranges)-1) >= 6.0
            if full_sweep and np.all(usable) and self.buffer.can_transform(
                    self.cfg['map_frame'],msg.header.frame_id,Time.from_msg(msg.header.stamp)):
                tf = self.buffer.lookup_transform(self.cfg['map_frame'],msg.header.frame_id,
                                                 Time.from_msg(msg.header.stamp)).transform
                radii = np.maximum(0,np.minimum(ranges,min(.9,msg.range_max))-.08)
                angles = msg.angle_min+np.arange(len(ranges))*msg.angle_increment
                points = np.column_stack((radii*np.cos(angles),radii*np.sin(angles),np.zeros(len(ranges))))
                q,t = tf.rotation,tf.translation
                points = points @ rotation([q.x,q.y,q.z,q.w]).T+[t.x,t.y,t.z]
                self.scan_free_polygon = (points[:,:2],time.monotonic())

    def on_odom(self,msg):
        if self.stamp_fresh(msg.header.stamp):
            self.last_odom = time.monotonic()
            if self.cfg['stationary_look_limit']:
                p = msg.pose.pose.position
                self.odom_position = np.array([p.x,p.y])
                if self.look_anchor is not None and np.linalg.norm(self.odom_position-self.look_anchor) >= .20:
                    self.look_anchor = None
                    self.stationary_looks = 0
            self.speed = math.hypot(msg.twist.twist.linear.x,msg.twist.twist.linear.y)
            self.angular_speed = abs(msg.twist.twist.angular.z)
            if self.speed > .03 or self.angular_speed > .05:
                self.stable_since = None
            elif self.stable_since is None:
                self.stable_since = time.monotonic()

    def on_recorder(self,msg):
        if msg.data == 'ready':
            self.last_recorder = time.monotonic()
        elif msg.data == 'failed':
            self.last_recorder = -math.inf

    def on_depth_obstacles(self,msg):
        # An empty cloud is a valid "nothing nearby" sample, not a dead sensor.
        if msg.header.frame_id and self.stamp_fresh(msg.header.stamp) and self.buffer.can_transform(
                self.cfg['base_frame'],msg.header.frame_id,Time.from_msg(msg.header.stamp)):
            self.last_depth_obstacles = time.monotonic()

    def on_hazards(self,msg):
        if not self.stamp_fresh(msg.header.stamp):
            return
        hazards = {HazardDetection.BUMP:'bumper_contact', HazardDetection.CLIFF:'cliff_detected',
                   HazardDetection.STALL:'wheel_stall', HazardDetection.WHEEL_DROP:'wheel_drop'}
        self.hardware_hazard = next((hazards[d.type] for d in msg.detections if d.type in hazards),None)
        if self.hardware_hazard and self.started is not None:
            self.finish(self.hardware_hazard)

    def on_observations(self,msg):
        data = json.loads(msg.data)
        age = self.get_clock().now().nanoseconds/1e9-data['stamp']
        if data['frame'] != self.cfg['map_frame'] or not -self.cfg['max_sensor_future_offset'] <= age < self.cfg['sensor_timeout']:
            return
        self.last_camera = time.monotonic()
        self.update_observation_limits(data.get('fx'))
        if self.started is None or self.state in ('FINISHING','FINISHED'):
            return
        now = time.monotonic()
        # RGB and range still have to agree after the robot settles.
        if self.stable_since is not None and now-self.stable_since >= .5:
            for detection in data['detections']:
                if self.rgb_recheck is not None and detection['id'] == self.rgb_recheck[0]:
                    scan = data.get('range_stamp_ns')
                    if (data['stamp'] < self.rgb_recheck[2] or age > .5
                            or now-self.last_odom > .5 or type(scan) is not int
                            or scan in self.rgb_recheck_scans):
                        continue
                    self.rgb_recheck_scans.add(scan)
                self.registry.add(detection['id'],detection['point'],data['stamp'],data['robot'])
            if data.get('weak_detections') and age <= .5 and time.monotonic()-self.last_odom <= .5:
                self.measure_weak_recheck(data)
        confirmed = {r['id'] for r in self.registry.records() if r['confirmed']}
        if self.marker_audio_pub is not None:
            self.announce_markers(confirmed)
        rgb_approach = self.cfg.get('rgb_candidate_approach',False)
        guarded = rgb_approach and self.cfg.get('rgb_approach_guard',False)
        if (guarded or self.cfg.get('rgb_position_recheck',False)) and age <= .5:
            self.remember_rgb_positions(data,confirmed)
        if rgb_approach:
            for bearing in data.get('bearings',[]):
                marker_id,angle = bearing['id'],bearing['yaw']
                if marker_id in confirmed or not math.isfinite(angle) or (guarded and age > .5):
                    continue
                old = self.rgb_candidates.get(marker_id)
                if old is not None and data['stamp']<=old.get('stamp',-math.inf):
                    continue
                consistent = (old is not None and 0 < data['stamp']-old['stamp'] <= 3.5
                              and abs(math.atan2(math.sin(angle-old['yaw']),math.cos(angle-old['yaw']))) < .2)
                hits = old.get('hits',1)+1 if consistent else 1
                candidate = dict(yaw=angle,time=now,stamp=data['stamp'],hits=hits,
                    view=(*data['robot'][:2],data.get('robot_yaw',angle)))
                self.rgb_candidates[marker_id] = candidate
                evidence = self.rgb_motion_evidence(bearing,candidate,old) if guarded else None
                resuming = (getattr(self,'rgb_paused',None)==marker_id and self.rgb_steps<8
                            and self.motion_time()<self.rgb_until and old is not None and old.get('hits',0)>=2)
                ready = evidence is not None if guarded else resuming or hits>=2
                if (self.rgb_active is None and self.state in ('NAVIGATE','SCAN','EXPLORE','OBSERVE')
                        and ready and (resuming or now-self.rgb_candidate_cooldown.get(marker_id,-math.inf)>30)):
                    self.rgb_active,self.rgb_paused = marker_id,None
                    self.rgb_tracking_history = []
                    self.rgb_end_reason = None
                    self.rgb_activation_evidence = evidence
                    if resuming:
                        self.rgb_resumptions += 1
                    else:
                        self.rgb_steps,self.rgb_until = 0,self.motion_time()+35.
                        self.rgb_reacquired = False
                        self.rgb_candidate_cooldown[marker_id] = now
                    self.rgb_candidate_activations = getattr(self,'rgb_candidate_activations',0)+1
                    self.cancel_next,self.state = 'OBSERVE','CANCELING'
                    if self.pending or self.goal_handle is not None:
                        self.cancel_action()
                    else:
                        self.state,self.observe_until = 'OBSERVE',now
                    break
            if data.get('tracking_bearings') and age <= .5:
                self.refresh_rgb_tracking(data,now)
        novel = [i for i in data['ids'] if i not in confirmed
                 and (not self.cfg.get('rgb_candidate_approach',False) or self.rgb_candidates.get(i,{}).get('hits',0)>=2) and
                 time.monotonic()-self.candidate_cooldown.get(i,-math.inf) > 15]
        if self.cfg.get('grounded_surface_coverage',False):
            self.record_camera_coverage(data,age,novel)
        # Credit processed camera frames during slow, straight travel. Keep metric
        # marker fusion stationary and do not credit a view while stopping for an ID.
        if (self.cfg.get('record_transit_views',False) and self.state == 'NAVIGATE'
                and not novel and age<=.25 and time.monotonic()-self.last_odom<=.5
                and .03<self.speed<=.26 and self.angular_speed<.10):
            pose = (*data['robot'][:2],data['robot_yaw'])
            if not self.transit_views or np.linalg.norm(np.asarray(pose[:2])-self.transit_views[-1][:2])>=.4:
                self.transit_views.append(pose)
        if (novel and not guarded and self.state in ('NAVIGATE','SCAN')
                and getattr(self,'rgb_active',None) is None):
            for i in novel:
                self.candidate_cooldown[i] = time.monotonic()
            self.cancel_next = 'OBSERVE'
            self.state = 'CANCELING'
            self.cancel_action()
        if (self.cfg.get('rgb_candidate_approach',False) and data.get('weak_bearings') and age <= .5
                and not any(b['id'] not in confirmed for b in data.get('bearings',[]))):
            self.check_weak_bearings(data,confirmed)

    def announce_markers(self,confirmed):
        new_ids = confirmed - self.sounded_markers
        if not new_ids:
            return
        notes = [AudioNote(frequency=660), AudioNote(frequency=880)]
        notes[0].max_runtime.nanosec = 120_000_000
        notes[1].max_runtime.nanosec = 160_000_000
        sound = AudioNoteVector(append=True,notes=notes*len(new_ids))
        sound.header.stamp = self.get_clock().now().to_msg()
        self.marker_audio_pub.publish(sound)
        self.sounded_markers.update(new_ids)

    def rgb_motion_evidence(self,bearing,candidate,previous):
        """Require sustained RGB or repeatable lidar before interrupting motion."""
        stamp,angle = candidate['stamp'],candidate['yaw']
        history = (previous or {}).get('motion_history',[])
        if history and round(stamp-history[-1][0],6) > .9:
            history = []
        history = [(t,y,ratio) for t,y,ratio in history
                   if 0 < stamp-t <= 3.5 and abs(math.remainder(angle-y,2*math.pi)) < .2]
        ratio = bearing.get('edge_ratio',0.)
        history.append((stamp,angle,ratio))
        candidate['motion_history'] = history
        positions = self.rgb_position_history.get(bearing['id'],[])
        if (len(history) >= 2 and positions and positions[-1][0] == stamp
                and self.rgb_positions_agree(positions)):
            return 'lidar_positions'
        usable_views = [t for t,_,shape in history if shape >= .30]
        if ratio >= .30 and len(usable_views) >= 3 and round(stamp-usable_views[0],6) >= .30:
            return 'rgb_bearings'
        return None

    def refresh_rgb_tracking(self,data,now):
        """Keep a live track briefly when a decoded marker loses one edge."""
        candidate = self.rgb_candidates.get(self.rgb_active)
        if candidate is None or now-candidate['time'] >= 6.:
            return
        stamp = data['stamp']
        for bearing in data['tracking_bearings']:
            if bearing['id'] != self.rgb_active or not math.isfinite(bearing['yaw']):
                continue
            angle = bearing['yaw']
            if (stamp <= candidate['stamp'] or abs(math.remainder(angle-candidate['yaw'],2*math.pi)) > .15
                    or (self.rgb_tracking_history and stamp <= self.rgb_tracking_history[-1][0])):
                continue
            self.rgb_tracking_history = [(t,yaw) for t,yaw in self.rgb_tracking_history
                                         if 0 < stamp-t <= 1.]
            self.rgb_tracking_history.append((stamp,angle))
            if sum(abs(math.remainder(angle-yaw,2*math.pi)) <= .15
                   for _,yaw in self.rgb_tracking_history) >= 3:
                candidate['tracking_time'] = now
                self.rgb_tracking_refreshes += 1
            break

    def remember_rgb_positions(self,data,confirmed):
        scan = data.get('range_stamp_ns')
        if data.get('mode') != 'lidar' or type(scan) is not int:
            return
        stamp = data['stamp']
        for detection in data['detections']:
            marker = detection['id']
            if marker in confirmed:
                continue
            point = detection['point'][:2]
            if len(point) != 2 or not all(map(math.isfinite,point)):
                continue
            recent = self.rgb_position_history.get(marker,[])
            if recent and (stamp <= recent[-1][0] or any(s == scan for _,s,_ in recent)):
                continue
            self.rgb_position_history[marker] = [(t,s,p) for t,s,p in recent
                                                  if stamp-t <= 1.]+[(stamp,scan,point)]

    def begin_rgb_recheck(self,marker,now):
        """Use one short stationary view when an active marker cannot be approached."""
        if (not self.cfg.get('rgb_position_recheck',False) or self.state != 'OBSERVE' or self.pending
                or self.goal_handle is not None or now-self.last_odom > .5
                or now-self.rgb_recheck_times.get(marker,-math.inf) < 30.):
            return False
        recent = self.rgb_position_history.get(marker,[])
        if not self.rgb_positions_agree(recent):
            return False
        stamp,_,_ = recent[-1]
        clock = self.get_clock().now().nanoseconds/1e9
        if not -self.cfg['max_sensor_future_offset'] <= clock-stamp <= .5:
            return False
        self.rgb_recheck_times[marker] = now
        self.rgb_recheck = marker,now,clock
        self.rgb_position_rechecks += 1
        self.rgb_recheck_scans.clear()
        self.zero_velocity()
        return True

    def rgb_positions_agree(self,recent):
        if len(recent) < 2:
            return False
        stamp,_,point = recent[-1]
        return any(.30 <= round(stamp-t,6) <= 1. and math.dist(point,p) <= .20
                   for t,_,p in recent[:-1])

    def end_rgb_recheck(self,now):
        if self.rgb_recheck is not None:
            self.rgb_recheck_seconds += min(3.,now-self.rgb_recheck[1])
            self.rgb_recheck = None

    def check_weak_bearings(self,data,confirmed):
        """Three independent bearings may interrupt exploration for one stationary look."""
        if (self.rgb_active is not None or self.state not in ('EXPLORE','NAVIGATE','OBSERVE','SCAN')
                or (self.goal and self.goal[3] in ('approach','rgb_approach','rgb_reacquire','weak_look')
                    and self.state != 'EXPLORE') or not self.look_allowed()):
            return
        stamp = data['stamp']
        if stamp-max(self.weak_look_times.values(),default=-math.inf) < 15.:
            return
        for bearing in data['weak_bearings']:
            marker_id,angle = bearing['id'],bearing['yaw']
            if (marker_id in confirmed or not math.isfinite(angle)
                    or stamp-self.weak_look_times.get(marker_id,-math.inf) < 30.):
                continue
            first,last,yaw,hits = self.weak_bearing_history.get(marker_id,(stamp,-math.inf,angle,0))
            if stamp <= last:
                continue
            if stamp-first > 1. or abs(math.remainder(angle-yaw,2*math.pi)) > .15:
                first,yaw,hits = stamp,angle,0
            self.weak_bearing_history[marker_id] = (first,stamp,yaw,hits+1)
            if hits+1 < 3:
                continue
            self.weak_look_times[marker_id] = stamp
            self.weak_look_id = marker_id
            self.weak_registry = TargetRegistry(self.registry.min_hits,self.registry.gate,self.registry.max_spread,
                                               self.registry.window,self.registry.association_radius)
            self.goal = (*data['robot'][:2],angle,'weak_look')
            self.observe_from_stamp = None
            if self.pending or self.goal_handle is not None:
                self.state,self.cancel_next = 'CANCELING','VERIFY_BEARING'
                self.cancel_action()
            else:
                self.state = 'VERIFY_BEARING'
            return

    def weak_observation_target(self):
        if self.goal and self.goal[3] == 'weak_look':
            return self.weak_look_id
        if self.goal and self.goal[3] == 'approach':
            marker_id = self.plan_diagnostic.get('approach_target')
            track = self.registry.tracks.get(marker_id)
            if marker_id in self.weak_look_times and track is not None and track.confirmed:
                return marker_id
        return None

    def measure_weak_recheck(self,data):
        """Stage thin-margin positions privately until the normal registry confirms them."""
        if (self.state != 'OBSERVE' or self.observe_from_stamp is None or self.rgb_active is not None
                or not 0 <= data['stamp']-self.observe_from_stamp <= 3.):
            return
        marker_id = self.weak_observation_target()
        bearing = next((b for b in data.get('weak_bearings',[]) if b['id']==marker_id),None)
        if bearing is None:
            return
        offset = bearing['yaw']-data['robot_yaw']
        if not math.isfinite(offset) or abs(math.remainder(offset,2*math.pi)) > .15:
            return
        for detection in data['weak_detections']:
            if detection['id'] != marker_id:
                continue
            current = self.registry.tracks.get(marker_id)
            registry = self.registry if current is not None and current.confirmed else self.weak_registry
            if registry.add(marker_id,detection['point'],data['stamp'],data['robot']):
                track = registry.tracks[marker_id]
                if registry is not self.registry and track.confirmed:
                    self.registry.tracks[marker_id] = track
            return

    def observe_arrival(self):
        self.state = 'OBSERVE'
        self.observe_until = time.monotonic()+self.cfg['observation_dwell']
        self.observe_from_stamp = (self.get_clock().now().nanoseconds*1e-9
                                   if self.weak_observation_target() is not None else None)

    def update_observation_limits(self,fx):
        """Never credit a face from farther than the real camera can decode the marker.

        The configured ranges were tuned on simulated markers and intrinsics.
        With marker_size set, cap them by the distance at which the printed
        marker still spans the pixels perception requires for a metric fix.
        """
        size = self.cfg.get('marker_size',0.)
        if not size or not fx or fx <= 0:
            return
        limit = .9*marker_detection_range(fx,size)
        if limit == getattr(self,'marker_range_limit',None):
            return
        self.marker_range_limit = limit
        self.observation_range = min(self.cfg['camera_observation_range'],limit)
        self.observation_standoff = min(self.cfg['surface_standoff'],.8*self.observation_range)
        if limit < self.cfg['camera_observation_range']:
            self.get_logger().warn(
                f'Marker of {size:.3f} m is measurable only within {limit:.2f} m with this camera: '
                f'observation range {self.observation_range:.2f} m, standoff {self.observation_standoff:.2f} m.')
        if self.observation_range < 1.0:
            self.get_logger().error(
                'Marker detection range is below 1.0 m; exploration cannot produce usable viewpoints. '
                'Use a larger marker or a higher-resolution image topic.')

    def view_range(self):
        value = getattr(self,'observation_range',None)
        return self.cfg.get('camera_observation_range',2.2) if value is None else value

    def record_camera_coverage(self,data,age,novel):
        # No completed-action or hypothetical full-circle observation credit.
        # Three distinct fresh frames must agree before a mapped face is retired.
        stamp = data['stamp']
        stationary = self.speed<=.03 and self.angular_speed<=.7
        moving = (self.cfg.get('record_transit_views',False) and self.state=='NAVIGATE'
                  and .03<self.speed<=.26 and self.angular_speed<.1)
        if (self.grid is None or novel or age>.25 or time.monotonic()-self.last_odom>.5
                or not (stationary or moving)):
            self.coverage_frames = []
            return
        if stamp-self.last_coverage_stamp<.15:
            return
        self.last_coverage_stamp = stamp
        pose = (*data['robot'][:2],data['robot_yaw'])
        self.coverage_frames = [(s,p) for s,p in self.coverage_frames if stamp-s<=.8][-2:]+[(stamp,pose)]
        if len(self.coverage_frames)<3:
            return
        seen = camera_surface_evidence(self.grid,[p for _,p in self.coverage_frames],
                                       self.view_range()*(.8 if moving else 1.),
                                       oblique_walls=moving and self.cfg.get('corridor_forward',False),
                                       extra_surfaces=self.plan_diagnostic.get('selected_wall_returns',()))
        new = seen[~observed_surface_mask(seen,self.surface_observations)]
        if len(new):
            self.surface_observations = np.concatenate((self.surface_observations,new))

    def robot_pose(self):
        if not self.buffer.can_transform(self.cfg['map_frame'],self.cfg['base_frame'],Time()):
            return None
        tf = self.buffer.lookup_transform(self.cfg['map_frame'],self.cfg['base_frame'],Time())
        if not self.stamp_fresh(tf.header.stamp):
            return None
        p = tf.transform.translation
        return np.array([p.x,p.y,yaw(tf.transform.rotation)])

    def nav2_can_reach(self,start,goal):
        costmap = self.detour_costmap
        if costmap is None:
            return not self.cfg['detour_costmap_topic']
        cell = costmap.index(*goal[:2])
        return costmap.inside(*cell) and bool(connected_nav_cells(costmap,start)[cell])

    def look_allowed(self):
        limit = self.cfg.get('stationary_look_limit',0)
        return not limit or (self.odom_position is not None and self.stationary_looks < limit)

    def end_rgb_approach(self,reason):
        self.rgb_paused = self.rgb_active if reason in ('stale','stale_after_reacquire') else None
        self.rgb_end_reason,self.rgb_active = reason,None

    def approach_rgb_candidate(self,now):
        """Take bounded Nav2 steps on known free space; a bearing is not a map point."""
        marker_id = self.rgb_active
        candidate = self.rgb_candidates.get(marker_id)
        confirmed = any(r['id']==marker_id and r['confirmed'] for r in self.registry.records())
        reason = ('confirmed' if confirmed else 'missing' if candidate is None else
                  'budget' if self.motion_time()>self.rgb_until else 'step_limit' if self.rgb_steps>=8 else None)
        if reason:
            self.end_rgb_approach(reason)
            return False
        pose = self.robot_pose()
        if pose is None:
            self.end_rgb_approach('pose_unavailable')
            return False
        strong_age = now-candidate['time']
        tracking_time = candidate.get('tracking_time',candidate['time'])
        tracked = now-tracking_time <= 3. and strong_age < 6.
        if strong_age > 3. and not tracked:
            # Return to the actual camera viewpoint once, never to an invented
            # marker position. Revalidate against the latest occupancy map.
            view = candidate.get('view')
            if (self.cfg.get('rgb_reacquire_view',False) and view is not None
                    and not getattr(self,'rgb_reacquired',False)):
                safe,distances = self.grid.reachable(pose[:2],self.cfg['clearance'])
                r,c = self.grid.index(*view[:2])
                if (self.grid.inside(r,c) and safe[r,c] and distances[r,c]<=2.0
                        and self.grid.line_clear(pose[:2],view[:2],allow_unknown=False)
                        and self.nav2_can_reach(pose,view)):
                    self.rgb_reacquired = True
                    self.rgb_reacquisitions = getattr(self,'rgb_reacquisitions',0)+1
                    self.navigate((*view,'rgb_reacquire'))
                    return True
            self.end_rgb_approach('stale_after_reacquire' if getattr(self,'rgb_reacquired',False) else 'stale')
            return False
        angle = candidate['yaw']
        error = math.atan2(math.sin(angle-pose[2]),math.cos(angle-pose[2]))
        keep_view = self.cfg.get('rgb_keep_view',False)
        if (keep_view or 'tracking_time' in candidate) and strong_age > .75:
            # Wait for a new decoded frame before a tracking step. Existing
            # stale/budget checks bound this wait; never chase an old bearing.
            self.observe_until = now+.25
            return True
        edge_step = keep_view and self.cfg.get('rgb_edge_step',False)
        if edge_step and abs(error)>=math.pi/2:
            self.end_rgb_approach('bearing_behind_robot')
            return False
        # A fresh decoded ID already proves visibility, including the image edge.
        # Do not lose it by forcing a centering spin before the first short step.
        if not edge_step and abs(error)>(.55 if keep_view else .18):
            if not self.look_allowed():
                self.end_rgb_approach('stationary_look_limit')
                return False
            heading = pose[2]+max(-.15,min(.15,error)) if keep_view else angle
            self.navigate((*pose[:2],heading,'look'))
            return True
        safe,distances = self.grid.reachable(pose[:2],self.cfg['clearance'])
        direction = np.array([math.cos(angle),math.sin(angle)])
        # Keep the first single-frame step short. A refreshed bearing permits
        # longer steps on the same collision-checked strip of known free space.
        for distance in ((.4,.25) if self.rgb_steps==0 else (.65,.4,.25)):
            point = pose[:2]+distance*direction
            r,c = self.grid.index(*point)
            if (self.grid.inside(r,c) and safe[r,c] and np.isfinite(distances[r,c])
                    and self.grid.line_clear(pose[:2],point,allow_unknown=False)
                    and self.nav2_can_reach(pose,point)):
                self.rgb_steps += 1
                self.rgb_approaches += 1
                # Preserve the camera heading while translating toward a visible
                # marker, so a full centering spin does not lose a tiny ID.
                goal = (*point,float(pose[2]) if keep_view else angle,'rgb_approach')
                if edge_step:
                    # Also bypass navigate()'s generic >0.7-rad pre-alignment.
                    # Nav2 still owns collision-checked differential-drive motion.
                    self.navigate(goal,align=False)
                else:
                    self.navigate(goal)
                return True
        if self.begin_rgb_recheck(marker_id,now):
            return True
        self.end_rgb_approach('no_safe_step')
        return False

    def poll_nav_lifecycle(self):
        if self.nav_lifecycle_future is not None:
            if not self.nav_lifecycle_future.done():
                return
            result = self.nav_lifecycle_future.result()
            self.last_nav_active = time.monotonic() if result is not None and result.success else -math.inf
            self.nav_lifecycle_future = None
        if self.nav_lifecycle.service_is_ready():
            self.nav_lifecycle_future = self.nav_lifecycle.call_async(Trigger.Request())

    def health(self):
        now = time.monotonic()
        if self.hardware_hazard:
            return self.hardware_hazard
        if self.grid is None or now-self.last_map > self.cfg['map_timeout']:
            return 'map_missing_or_stale'
        for name,last in [('scan',self.last_scan),('odom',self.last_odom),
                          ('camera_localization',self.last_camera)]:
            if now-last > self.cfg['sensor_timeout']:
                return name+'_missing_or_stale'
        if now-self.last_recorder > self.cfg['recorder_timeout']:
            return 'recorder_missing_or_stale'
        if self.cfg['depth_obstacle_topic'] and now-self.last_depth_obstacles > self.cfg['sensor_timeout']:
            return 'depth_obstacles_missing_or_stale'
        if self.robot_pose() is None:
            return 'tf_missing_or_stale'
        if self.cfg['require_nav2_lifecycle'] and now-self.last_nav_active > 2.:
            return 'nav2_actions_not_ready'
        if self.cfg['detour_costmap_topic'] and now-self.detour_costmap_time > 3.:
            return 'nav2_costmap_missing_or_stale'
        if self.cfg['detour_costmap_topic']:
            problem = nav_start_problem(self.detour_costmap, self.robot_pose())
            if problem:
                return problem
        if not self.nav.server_is_ready() or not self.spin_action.server_is_ready():
            return 'nav2_actions_not_ready'
        return None

    def start_problem(self):
        problem = self.health()
        if problem:
            return problem
        pose = self.robot_pose()
        if pose is None:
            return 'tf_missing_or_stale'
        if np.linalg.norm(pose[:2]) > self.cfg['start_origin_tolerance'] or abs(pose[2]) > self.cfg['start_heading_tolerance']:
            return 'start_pose_not_at_origin'
        if self.speed > .02 or self.angular_speed > .03:
            return 'robot_not_stationary'
        return None

    def start(self,request,response):
        if self.state != 'READY':
            response.message = 'Already started. Relaunch for a new independent trial.'
            return response
        problem = self.start_problem()
        if problem:
            messages = {
                'start_pose_not_at_origin': 'Start pose is not map origin. Restart fresh SLAM at the designated start pose.',
                'robot_not_stationary': 'Robot must be stationary before start.',
            }
            response.message = messages.get(problem,problem)
            return response
        self.started = time.monotonic()
        self.started_ros = self.get_clock().now().nanoseconds*1e-9
        self.ended_ros = None
        self.run_id = time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns())[-6:]
        self.state,self.reason = 'EXPLORE','running'
        self.publish_status()
        response.success = True
        response.message = (f"Started {self.cfg['duration']:g}-second autonomous mission."
                            if self.cfg.get('time_limit_enabled',True)
                            else 'Started autonomous mission without a time limit.')
        return response

    def stop(self,request,response):
        if self.started is not None:
            self.finish('operator_stop')
        response.success,response.message = True,'Stop requested; waiting for action cancellation and stationary odometry.'
        return response

    def send_action(self,client,goal,kind):
        if self.pending or self.goal_handle is not None:
            return
        self.pending,self.cancel_requested = True,False
        self.observe_from_stamp = None
        self.action_started,self.action_kind = time.monotonic(),kind
        self.near_goal_since = None
        self.settled_since = None
        self.action_timeout = self.cfg['goal_timeout']
        if kind == 'navigate':
            self.progress_anchor = self.robot_pose()[:2].copy()
            self.progress_yaw = float(self.robot_pose()[2])
            self.progress_since = self.motion_time()
            self.turn_since = self.progress_since
            distance = np.linalg.norm(np.asarray(self.goal[:2])-self.robot_pose()[:2])
            self.action_timeout = max(self.action_timeout,20.+distance/.10)
        future = client.send_goal_async(goal)
        future.add_done_callback(self.accepted)

    def accepted(self,future):
        self.pending = False
        handle = future.result()
        if not handle.accepted:
            if self.cfg.get('require_nav2_lifecycle',False) and self.state in ('NAVIGATE','SCAN'):
                outcome = self.queue_navigation_retry('goal_rejected')
                if outcome == 'exhausted':
                    self.give_up_goal()
                if outcome is not None:
                    return
                self.state = 'EXPLORE'
                self.last_select = time.monotonic()
                return
            self.action_done(False)
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(self.result)
        if self.state in ('CANCELING','FINISHING','FINISHED'):
            self.cancel_action()

    def result(self,future):
        result = future.result()
        success = result.status == GoalStatus.STATUS_SUCCEEDED
        self.goal_handle,self.cancel_requested = None,False
        self.action_done(success,getattr(result.result,'error_code',0),getattr(result.result,'error_msg',''))

    def queue_navigation_retry(self,reason):
        """Resend the current goal after a transient failure.

        Returns 'retry' when the goal will be resent, 'exhausted' when its
        retry budget is spent (the caller then gives up only this goal and
        keeps exploring), and None when retries do not apply."""
        limit = self.cfg.get('navigation_retry_limit',0)
        if not limit or self.goal is None or self.action_kind != 'navigate':
            return None
        if self.navigation_retry_count >= limit:
            self.navigation_goals_given_up = getattr(self,'navigation_goals_given_up',0)+1
            self.navigation_retry_reason = 'exhausted:'+reason
            return 'exhausted'
        self.navigation_retry_count += 1
        self.navigation_retries += 1
        self.navigation_retry_reason = reason
        now = time.monotonic()
        self.navigation_retry_at = now+self.cfg['navigation_retry_delay']
        self.navigation_retry_deadline = now+self.cfg['navigation_retry_wait']
        self.state = 'NAV_WAIT'
        self.zero_velocity()
        return 'retry'

    def give_up_goal(self):
        """Drop only the current goal: remember it as blocked and choose another."""
        if self.goal is not None:
            self.blocked.append((self.goal[:2],time.monotonic()))
        self.state = 'EXPLORE'
        self.last_select = time.monotonic()

    def action_done(self,success,error_code=None,error_msg=''):
        if self.state in ('FINISHING','FINISHED'):
            return
        if self.state == 'CANCELING':
            if self.cancel_next == 'FACE_GOAL':
                self.face_goal()
                return
            if self.cancel_next == 'ALIGN':
                self.turn_to_goal()
                return
            self.state = self.cancel_next
            starting_rgb = self.state=='OBSERVE' and getattr(self,'rgb_active',None) is not None
            self.observe_until = time.monotonic()+(0. if starting_rgb else self.cfg['observation_dwell'])
            return
        # Nav2 uses 102/202 for controller/planner TF failures. Older servers
        # sometimes return UNKNOWN/NONE on an aborted action. Retry those once
        # the same goal is reachable again, with a fixed per-goal retry budget.
        if error_code is not None and self.action_kind == 'navigate':
            self.last_navigation_result = dict(nav2_succeeded=bool(success),error_code=int(error_code),
                                               error_msg=error_msg,accepted=bool(success))
        transient = error_code in (0,100,102,200,202) or any(
            word in error_msg.lower() for word in ('transform','extrapolat'))
        # Once the budget is spent, fall through to the ordinary failure
        # handling below: the goal is marked blocked and another is chosen.
        if not success and transient and self.queue_navigation_retry('nav2_error_'+str(error_code)) == 'retry':
            return
        tolerance = self.cfg.get('nav_goal_position_tolerance',0.0)
        if self.action_kind == 'navigate' and self.goal is not None and tolerance > 0:
            pose = self.robot_pose()
            error = None if pose is None else float(np.linalg.norm(np.asarray(self.goal[:2])-pose[:2]))
            self.last_navigation_result = dict(nav2_succeeded=bool(success),position_error_m=error)
            if error_code is not None:
                self.last_navigation_result.update(error_code=int(error_code),error_msg=error_msg)
            # Nav2 checked the same tolerance a moment earlier; a pose update of a
            # centimetre between its verdict and this one must not void the arrival.
            tolerance = max(tolerance,self.cfg.get('settled_arrival_radius',0.))
            success = success and error is not None and error <= tolerance
            self.last_navigation_result['accepted'] = bool(success)
        if not success and self.action_kind == 'align' and self.cfg['stop_on_no_route'] and self.goal is not None:
            # This preset used to drive off without the turn; a refused turn
            # falls back to exactly that instead of writing the goal off.
            self.navigate(self.goal,align=False)
        elif not success:
            if self.goal is not None and self.goal[3]!='weak_look':
                self.blocked.append((self.goal[:2],time.monotonic()))
            self.state = 'EXPLORE'
            self.last_select = time.monotonic()
        elif self.action_kind == 'align':
            self.navigate(self.goal,align=False)
        elif self.action_kind == 'navigate':
            self.record_arrival()
            if self.cfg['separate_final_yaw']:
                self.face_goal()
            else:
                self.observe_arrival()
        elif self.action_kind == 'look':
            self.observe_arrival()
        else:
            pose = self.robot_pose()
            if pose is not None:
                self.visited.append((pose[:2],time.monotonic()))
                if not self.cfg.get('grounded_surface_coverage',False):
                    self.inspected.append((float(pose[0]),float(pose[1]),None))
            self.state = 'OBSERVE'
            self.observe_until = time.monotonic()+self.cfg['observation_dwell']

    def record_arrival(self):
        """Bookkeeping for a reached goal, by Nav2's verdict or a settled arrival."""
        if self.goal[3] != 'detour':
            self.detour_attempts = 0
            self.detour_reference_yaw = None
        if self.goal[3] in ('frontier','detour'):
            pose = self.robot_pose()
            if pose is not None:
                self.visited.append((pose[:2],time.monotonic()))

    def cancel_action(self):
        if self.goal_handle is not None and not self.cancel_requested:
            self.cancel_requested = True
            self.goal_handle.cancel_goal_async()

    def begin_spin(self):
        self.state = 'SCAN'
        goal = Spin.Goal()
        goal.target_yaw = 2*math.pi
        goal.time_allowance.sec = 40
        self.send_action(self.spin_action,goal,'spin')

    def navigate(self,goal,align=True,retry=False):
        pose = self.robot_pose()
        if pose is None:
            # Called from action callbacks as well, where health() has not run.
            self.state,self.last_select = 'EXPLORE',time.monotonic()
            return
        if not retry:
            self.navigation_retry_count = 0
            self.navigation_retry_reason = None
        self.goal,self.state = goal,'NAVIGATE'
        if goal[3] == 'look':
            self.face_goal()
            return
        heading = math.atan2(goal[1]-pose[1],goal[0]-pose[0])-pose[2]
        heading = math.atan2(math.sin(heading),math.cos(heading))
        if align and not self.cfg['stop_on_no_route'] and np.linalg.norm(np.asarray(goal[:2])-pose[:2]) > .3 and abs(heading) > .7:
            self.state = 'SCAN'
            rotation_goal = Spin.Goal()
            rotation_goal.target_yaw = heading
            rotation_goal.time_allowance.sec = 40
            self.send_action(self.spin_action,rotation_goal,'align')
            return
        msg = NavigateToPose.Goal()
        msg.pose = PoseStamped()
        msg.pose.header.frame_id = self.cfg['map_frame']
        msg.pose.header.stamp = self.get_clock().now().to_msg()
        msg.pose.pose.position.x,msg.pose.pose.position.y = float(goal[0]),float(goal[1])
        # MPPI owns translation. A collision-checked Spin owns the final camera yaw.
        travel_yaw = math.atan2(goal[1]-pose[1],goal[0]-pose[0]) if self.cfg['separate_final_yaw'] else goal[2]
        msg.pose.pose.orientation.z = math.sin(travel_yaw/2)
        msg.pose.pose.orientation.w = math.cos(travel_yaw/2)
        self.send_action(self.nav,msg,'navigate')

    def turn_to_goal(self):
        """Turn in place toward the goal, then drive to it without another turn."""
        pose = self.robot_pose()
        if pose is None or self.goal is None:
            self.state,self.last_select = 'EXPLORE',time.monotonic()
            return
        heading = math.atan2(self.goal[1]-pose[1],self.goal[0]-pose[0])-pose[2]
        self.state = 'SCAN'
        rotation_goal = Spin.Goal()
        rotation_goal.target_yaw = math.atan2(math.sin(heading),math.cos(heading))
        rotation_goal.time_allowance.sec = 40
        self.send_action(self.spin_action,rotation_goal,'align')

    def face_goal(self):
        pose = self.robot_pose()
        delta = 0. if pose is None else math.atan2(math.sin(self.goal[2]-pose[2]),math.cos(self.goal[2]-pose[2]))
        if abs(delta)<.1 or not self.look_allowed():
            self.observe_arrival()
        else:
            if self.cfg.get('stationary_look_limit',0):
                if self.look_anchor is None:
                    self.look_anchor = self.odom_position.copy()
                self.stationary_looks += 1
            self.state = 'SCAN'
            rotation_goal = Spin.Goal()
            rotation_goal.target_yaw = delta
            rotation_goal.time_allowance.sec = 40
            self.send_action(self.spin_action,rotation_goal,'look')

    def zero_velocity(self):
        if self.cfg['stamped_cmd_vel']:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = self.cfg['base_frame']
        else:
            msg = Twist()
        self.stop_pub.publish(msg)

    def finish(self,reason):
        if self.state in ('FINISHING','FINISHED'):
            return
        self.state,self.reason = 'FINISHING',reason
        self.ended = time.monotonic()
        self.end_rgb_recheck(self.ended)
        self.ended_ros = self.get_clock().now().nanoseconds*1e-9
        self.cancel_action()
        self.zero_velocity()
        self.publish_status()

    def tick(self):
        now = time.monotonic()
        if self.started is None:
            return
        if self.state in ('FINISHING','FINISHED'):
            self.cancel_action()
            self.zero_velocity()
            stationary = now-self.last_odom < self.cfg['sensor_timeout'] and self.speed < .02 and self.angular_speed < .03
            if self.pending or self.goal_handle is not None or not stationary:
                self.stopped_since = None
            elif self.stopped_since is None:
                self.stopped_since = now
            elif now-self.stopped_since > 1.0:
                self.state = 'FINISHED'
            return
        if self.mission_remaining() <= 0:
            self.finish('time_limit')
            return
        problem = self.health()
        if problem:
            # A real robot loses a sensor stream for a moment far more often than
            # the simulator does. Hold still for a bounded grace period instead of
            # ending the whole trial; hazards and a zero grace still stop at once.
            grace = self.cfg.get('health_grace',0.)
            since = getattr(self,'health_problem_since',None)
            if getattr(self,'hardware_hazard',None) or grace <= 0 or (since is not None and now-since >= grace):
                self.finish(problem)
                return
            if since is None:
                self.health_problem_since = now
                self.health_pauses = getattr(self,'health_pauses',0)+1
            self.health_problem = problem
            if self.pending or self.goal_handle is not None:
                if self.state != 'CANCELING':
                    outcome = self.queue_navigation_retry('sensor:'+problem)
                    if outcome == 'exhausted':
                        self.give_up_goal()
                    self.state,self.cancel_next = 'CANCELING','NAV_WAIT' if outcome == 'retry' else 'EXPLORE'
                self.cancel_action()
            self.zero_velocity()
            return
        if getattr(self,'health_problem_since',None) is not None:
            self.health_problem_since,self.health_problem = None,None
            self.last_select = now
            if self.state == 'NAV_WAIT':
                self.navigation_retry_at = now+self.cfg['navigation_retry_delay']
                self.navigation_retry_deadline = now+self.cfg['navigation_retry_wait']
        records = self.registry.records()
        if getattr(self,'rgb_active',None) is not None and self.state in ('NAVIGATE','SCAN'):
            candidate = self.rgb_candidates.get(self.rgb_active)
            recalling = (self.cfg.get('rgb_reacquire_view',False) and self.goal is not None
                         and self.goal[3]=='rgb_reacquire')
            # Give the bounded recovery action time to finish. No translation
            # toward an old bearing is allowed: OBSERVE must obtain fresh RGB.
            stale = (candidate is not None and not recalling and
                     (now-candidate.get('tracking_time',candidate['time']) > 3.
                      or now-candidate['time'] >= 6.))
            budget_expired = self.motion_time()>self.rgb_until
            if candidate is None or stale or budget_expired:
                if not (stale and self.cfg.get('rgb_reacquire_view',False) and not budget_expired):
                    self.end_rgb_approach('budget' if budget_expired else 'stale' if stale else 'missing')
                self.state,self.cancel_next = 'CANCELING','OBSERVE'
                self.cancel_action()
                return
        approached = sum(record['confirmed'] and record['approached'] for record in records)
        if self.cfg['finish_on_all_approached'] and approached>=self.cfg['target_count']:
            self.finish('targets_complete')
            return
        if self.state == 'VERIFY_BEARING':
            stamp = self.get_clock().now().nanoseconds*1e-9
            if stamp-self.weak_look_times[self.weak_look_id] > 1.5 or self.robot_pose() is None:
                self.state,self.last_select = 'EXPLORE',now
            else:
                self.face_goal()
            return
        if self.state == 'NAV_WAIT':
            self.zero_velocity()
            if now < self.navigation_retry_at or self.pending or self.goal_handle is not None:
                return
            pose = self.robot_pose()
            if pose is not None and self.nav2_can_reach(pose,self.goal):
                self.navigate(self.goal,align=False,retry=True)
            elif now >= self.navigation_retry_deadline:
                self.navigation_goals_given_up = getattr(self,'navigation_goals_given_up',0)+1
                self.navigation_retry_reason = 'goal_blocked'
                self.give_up_goal()
            return
        stationary_timeout = self.cfg['stationary_goal_timeout']
        navigating = self.state=='NAVIGATE' and self.goal_handle is not None and self.action_kind=='navigate'
        radius = self.cfg.get('settled_arrival_radius',0.)
        if navigating and radius>0:
            # The controller often parks a few centimetres outside Nav2's goal
            # tolerance, turns to the goal heading and then stands there until a
            # watchdog throws the goal away. Parked, aligned and this close is an
            # arrival: take the view instead of waiting for a verdict that never comes.
            pose = self.robot_pose()
            turn = abs(math.atan2(math.sin(self.goal[2]-pose[2]),math.cos(self.goal[2]-pose[2])))
            parked = (np.linalg.norm(np.asarray(self.goal[:2])-pose[:2])<=radius and turn<=.25
                      and self.speed<.03 and self.angular_speed<.05)
            if not parked:
                self.settled_since = None
            elif getattr(self,'settled_since',None) is None:
                self.settled_since = self.motion_time()
            elif self.motion_time()-self.settled_since>=2.:
                self.settled_since = None
                self.settled_arrivals = getattr(self,'settled_arrivals',0)+1
                # Same bookkeeping as a Nav2 success, or the frontier is chosen again.
                self.record_arrival()
                self.state,self.cancel_next = 'CANCELING','OBSERVE'
                self.cancel_action()
                return
        rear = self.cfg.get('rear_goal_align_angle',0.)
        if navigating and rear>0 and getattr(self,'rear_turned_goal',None)!=self.goal:
            # For a goal nearly straight behind, a forward-only controller weighs a
            # left and a right turn the same and can stand still until the stall
            # verdict. Only when it actually stands still, turn in place toward the
            # goal and drive on; once per goal, so a refused turn cannot loop.
            pose = self.robot_pose()
            bearing = math.atan2(self.goal[1]-pose[1],self.goal[0]-pose[0])-pose[2]
            stuck = (abs(math.atan2(math.sin(bearing),math.cos(bearing)))>rear
                     and np.linalg.norm(np.asarray(self.goal[:2])-pose[:2])>.3
                     and self.speed<.03 and self.angular_speed<.05)
            if not stuck:
                self.rear_stuck_since = None
            elif getattr(self,'rear_stuck_since',None) is None:
                self.rear_stuck_since = self.motion_time()
            elif self.motion_time()-self.rear_stuck_since>=self.cfg.get('rear_goal_stuck_time',2.):
                self.rear_stuck_since = None
                self.rear_turned_goal = self.goal
                self.rear_turns = getattr(self,'rear_turns',0)+1
                self.state,self.cancel_next = 'CANCELING','ALIGN'
                self.cancel_action()
                return
        if navigating and self.cfg.get('translation_stall_timeout',0.)>0:
            pose = self.robot_pose()
            position = pose[:2]
            # Without the pre-alignment Spin (stop_on_no_route) Nav2 turns toward
            # the path inside this action. A turn in progress postpones the stall
            # verdict, but only up to twice the timeout: spinning with no forward
            # progress is still a stall.
            timeout = self.cfg['translation_stall_timeout']
            moved = self.motion_time()
            heading = getattr(self,'progress_yaw',None)
            if heading is None or abs(math.atan2(math.sin(pose[2]-heading),math.cos(pose[2]-heading)))>.35:
                self.progress_yaw = float(pose[2])
                self.turn_since = moved if heading is not None else getattr(self,'turn_since',self.progress_since)
            if self.progress_anchor is None or np.linalg.norm(position-self.progress_anchor)>.12:
                self.progress_anchor,self.progress_since = position.copy(),moved
            idle = moved-self.progress_since
            if idle>2*timeout or (idle>timeout and moved-getattr(self,'turn_since',self.progress_since)>timeout):
                self.translation_stalls += 1
                self.blocked.append((self.goal[:2],now))
                self.state,self.cancel_next = 'CANCELING','EXPLORE'
                self.cancel_action()
                return
        if (navigating and self.cfg.get('retire_stale_frontiers',False) and self.goal[3]=='frontier'
                and now-getattr(self,'last_frontier_check',0.)>3.0):
            self.last_frontier_check = now
            from osp_project.core import mapping_gain
            from scipy import ndimage
            gain = mapping_gain(self.grid,self.goal[:2],ndimage.binary_dilation(self.grid.cells>=65))
            if gain<self.cfg['frontier_min_gain']:
                self.retired_frontiers += 1
                self.state,self.cancel_next = 'CANCELING','EXPLORE'
                self.cancel_action()
                return
        if navigating and (self.cfg['near_goal_recovery'] or stationary_timeout):
            pose = self.robot_pose()
            close = np.linalg.norm(np.asarray(self.goal[:2])-pose[:2]) <= .4
            stationary = self.speed<.03 and self.angular_speed<.05
            if self.cfg['near_goal_recovery'] and close and stationary:
                if self.near_goal_since is None:
                    self.near_goal_since = now
                elif now-self.near_goal_since >= 2.:
                    self.near_goal_recoveries += 1
                    self.state,self.cancel_next = 'CANCELING','FACE_GOAL'
                    self.cancel_action()
                    return
            else:
                self.near_goal_since = None
            if stationary_timeout and not close and stationary and self.stable_since is not None:
                if now-max(self.action_started,self.stable_since) >= stationary_timeout:
                    self.stationary_goal_cancellations += 1
                    self.blocked.append((self.goal[:2],now))
                    self.state,self.cancel_next = 'CANCELING','EXPLORE'
                    self.cancel_action()
                    return
        # Fixed-duration evaluation can continue mapping after the last approach.
        if (self.pending or self.goal_handle is not None) and now-self.action_started > self.action_timeout:
            if self.pending:
                self.finish('action_acceptance_timeout')
                return
            if self.state != 'CANCELING':
                if self.goal is not None and self.goal[3]!='weak_look':
                    self.blocked.append((self.goal[:2],now))
                self.state,self.cancel_next = 'CANCELING','EXPLORE'
                self.cancel_action()
            elif now-self.action_started > self.action_timeout+5:
                self.finish('action_cancel_timeout')
            return
        if self.state == 'CANCELING':
            self.zero_velocity()
            return
        if self.state == 'OBSERVE':
            if self.rgb_recheck is not None:
                marker,started,_ = self.rgb_recheck
                if now-started < 3. and not any(r['id']==marker and r['confirmed'] for r in records):
                    self.zero_velocity()
                    return
                self.end_rgb_recheck(now)
            if self.observe_from_stamp is not None and self.rgb_active is None:
                if self.get_clock().now().nanoseconds*1e-9-self.observe_from_stamp < 3.:
                    target = self.weak_observation_target()
                    complete = 'approached' if self.goal[3]=='approach' else 'confirmed'
                    if not any(r['id']==target and r[complete] for r in records):
                        return
            if now >= self.observe_until:
                if getattr(self,'rgb_active',None) is not None and self.approach_rgb_candidate(now):
                    return
                pose = self.robot_pose()
                if pose is not None and self.stable_since is not None and now-self.stable_since >= .5:
                    self.inspected.append(tuple(float(x) for x in pose))
                    if self.goal is not None and self.goal[3]=='approach':
                        # Reached-but-occluded views need small viewpoint changes;
                        # navigation failures retain the wider collision block.
                        self.approach_views.append((pose[:2].copy(),now))
                    if not self.visited or np.linalg.norm(pose[:2]-self.visited[-1][0]) > .2:
                        self.visited.append((pose[:2],now))
                self.state = 'EXPLORE'
            return
        if self.state == 'PLANNING':
            if self.plan_future.done():
                try:
                    goal,self.plan_diagnostic = self.plan_future.result()
                except Exception as error:  # A planner bug must not kill the node mid-drive.
                    goal,self.plan_diagnostic = None,dict(planner_error=repr(error))
                if '_face_revisit_state' in self.plan_diagnostic:
                    self.face_revisit_state = self.plan_diagnostic.pop('_face_revisit_state')
                    self.plan_diagnostic.update(plan_sequence=self.plan_sequence,
                                                map_revision=self.planning_revision)
                if '_object_commitment_state' in self.plan_diagnostic:
                    self.object_commitment_state=self.plan_diagnostic.pop('_object_commitment_state')
                    self.plan_diagnostic.update(plan_sequence=self.plan_sequence,map_revision=self.planning_revision)
                if '_region_sweep_state' in self.plan_diagnostic:
                    self.region_sweep_state=self.plan_diagnostic.pop('_region_sweep_state')
                    self.plan_diagnostic.update(plan_sequence=self.plan_sequence,map_revision=self.planning_revision)
                self.route_tail = self.plan_diagnostic.get('route_tail',self.route_tail)
                self.plan_future = None
                self.state = 'EXPLORE'
                if goal is None and getattr(self,'deferred_targets',None):
                    # Nothing else is left to look at: the set-aside targets get
                    # another round rather than ending the search early.
                    for marker_id in self.deferred_targets:
                        self.approach_attempts.pop(marker_id,None)
                    self.deferred_targets = set()
                    self.last_select = 0.
                    return
                if goal is not None and self.cfg.get('detour_costmap_topic'):
                    pose = self.robot_pose()
                    if pose is None or not self.nav2_can_reach(pose,goal):
                        self.plan_diagnostic['rejection_reason'] = 'latest_nav2_costmap_unreachable'
                        goal = None
                if goal is not None and self.plan_diagnostic.get('selection_policy') in ('overdue_face','object_face_commitment','region_sweep'):
                    pose=self.robot_pose()
                    safe,distances=self.grid.reachable(pose[:2],self.cfg['clearance']) if pose is not None else (None,None)
                    r,c=self.grid.index(*goal[:2])
                    if (pose is None or not self.grid.inside(r,c) or not safe[r,c]
                            or not np.isfinite(distances[r,c])):
                        self.plan_diagnostic['rejection_reason']='latest_map_unreachable'
                        return
                if goal is not None:
                    if self.cfg.get('grouped_surface_scoring',False) and self.plan_diagnostic.get('goal_surfaces'):
                        self.surface_attempts.append(self.plan_diagnostic['goal_surfaces'])
                        self.surface_attempts = self.surface_attempts[-12:]
                    if self.plan_diagnostic.get('selection_policy') == 'passed_box_look':
                        self.attempted_box_backs.append((*self.plan_diagnostic['box_center'],
                                                         *self.plan_diagnostic['goal_surfaces'][0]))
                    if goal[3] == 'detour':
                        self.detour_attempts += 1
                        self.detour_reference_yaw = self.plan_diagnostic['detour_reference_yaw']
                    self.no_route_since = None
                    self.count_approach(goal)
                    self.navigate(goal)
                elif self.cfg['stop_on_no_route']:
                    if self.no_route_since is None:
                        self.no_route_since = now
                    if now-self.no_route_since >= self.cfg['no_route_wait']:
                        # Places remain but none fits in the time left: that is the
                        # clock running out, not a blocked robot.
                        late = self.plan_diagnostic.get('out_of_time_candidates',0)
                        problem = self.plan_diagnostic.get('rejection_reason','')
                        self.finish(problem if problem.startswith('nav2_start_') else
                                    'time_limit' if late else 'no_safe_route')
                elif not self.visited or now-self.visited[-1][1] > 20:
                    self.begin_spin()
            return
        if self.state != 'EXPLORE' or now-self.last_select < 2.0:
            return
        if self.plan_future is not None and not self.plan_future.done():
            return
        self.last_select = now
        self.visited = [(p,t) for p,t in self.visited if now-t < self.cfg['visited_ttl']]
        self.blocked = [(p,t) for p,t in self.blocked if now-t < self.cfg['blocked_ttl']]
        self.approach_views = [(p,t) for p,t in self.approach_views if now-t < self.cfg['blocked_ttl']]
        robot = self.robot_pose()
        blocked = [p for p,_ in self.blocked]
        grid = self.grid
        if self.scan_free_polygon is not None:
            polygon,stamp = self.scan_free_polygon
            if now-stamp < .5:
                grid = grid.observed_free(polygon)
        self.state = 'PLANNING'
        revisit = None
        commitment = None
        sweep = None
        if self.cfg.get('region_sweep',False):
            elapsed=self.mission_elapsed()
            sweep=dict(state=self.region_sweep_state,now=elapsed,remaining=self.mission_remaining(),
                       size=self.cfg['region_size'],object_priority=self.cfg['region_object_priority'],
                       refresh_faces=self.cfg['region_refresh_faces'],face_budget=self.cfg['region_face_budget'])
        if self.cfg.get('object_face_commitment',False):
            elapsed=self.mission_elapsed()
            commitment=dict(state=self.object_commitment_state,now=elapsed,remaining=self.mission_remaining())
        if self.cfg.get('face_revisit_scheduler',False):
            elapsed=self.mission_elapsed()
            score=sum(int(r['confirmed'])+int(r['confirmed'] and r['approached']) for r in records)
            if score!=self.face_revisit_progress_score:
                self.face_revisit_progress_score=score
                self.face_revisit_progress_time=elapsed
            revisit=dict(state=self.face_revisit_state,now=elapsed,remaining=self.mission_remaining(),
                         age=self.cfg['face_revisit_age'],quota=self.cfg['face_revisit_quota'],
                         cost_aware=self.cfg.get('face_revisit_cost_aware',False),
                         bounded=self.cfg['face_revisit_bounded'],progress_age=elapsed-self.face_revisit_progress_time)
        if revisit is not None or commitment is not None or sweep is not None:
            self.plan_sequence+=1
            self.planning_revision=self.map_revision
        box_view_interval = self.cfg['box_view_interval'] if approached < self.cfg['target_count'] else 0
        allow_detour = self.detour_attempts < self.cfg['detour_limit']
        deferred = getattr(self,'deferred_targets',())
        self.plan_future = self.planner.submit(plan_mission_goal,grid,robot,
                                              self.cfg['clearance'],
                                              [r for r in records if r['id'] not in deferred],
                                              [p for p,_ in self.visited],blocked,list(self.inspected),
                                              self.cfg['mapping_weight'],self.cfg['mapping_gain_cap'],
                                              self.cfg['local_goal_radius'],
                                              getattr(self,'observation_standoff',self.cfg['surface_standoff']),
                                              self.view_range(),self.cfg['compact_surface_weight'],
                                              self.cfg['viewpoint_routing'],self.cfg['route_commitment'],tuple(self.route_tail),
                                              self.cfg['paired_box_views'],box_view_interval,
                                              self.cfg['avoid_box_backtracking'],tuple(self.transit_views),
                                              self.cfg['nearby_box_inspection'] and approached<self.cfg['target_count'],
                                              self.cfg.get('frontier_first',False),
                                              self.cfg.get('opportunistic_box_range',0.),self.cfg.get('frontier_min_gain',.5),
                                              self.cfg.get('object_completion_range',0.),
                                              self.cfg.get('confirmed_box_discount',1.),
                                              tuple(p for p,_ in self.approach_views),
                                              self.surface_observations.copy() if self.cfg.get('grounded_surface_coverage',False) else None,
                                              self.cfg.get('complete_nearby_object',False),
                                              self.cfg.get('global_object_revisit',False),revisit,commitment,sweep,
                                              self.mission_remaining() if self.cfg.get('simple_exploration',False) else None,
                                              self.cfg.get('frontier_block_radius',.65),self.detour_costmap,
                                              self.cfg['detour_side'],allow_detour,self.detour_reference_yaw,
                                              self.look_allowed(),self.cfg.get('corridor_forward',False),
                                              tuple(self.attempted_box_backs),
                                              surface_attempts=tuple(self.surface_attempts)
                                              if self.cfg.get('grouped_surface_scoring',False) else None)

    def count_approach(self,goal):
        """Set a target aside after approach_attempt_limit visits in a row that never saw it.

        A false detection confirmed from far away is never seen again nearby, so
        without a bound the robot spends the whole mission driving at it. A real
        marker keeps being measured on the way in, which restarts the count.
        """
        limit = self.cfg.get('approach_attempt_limit',0)
        target = self.plan_diagnostic.get('approach_target')
        if goal[3] != 'approach' or target is None or limit <= 0:
            return
        if not hasattr(self,'approach_attempts'):
            self.approach_attempts,self.deferred_targets = {},set()
        seen = next((r['last_stamp'] for r in self.registry.records() if r['id']==target),None)
        count,last_seen = self.approach_attempts.get(target,(0,None))
        count = count+1 if seen == last_seen else 1
        self.approach_attempts[target] = (count,seen)
        if count >= limit:
            self.deferred_targets.add(target)
            self.get_logger().warn(f'Marker {target} not seen again in {limit} approaches. '
                                   'Searching elsewhere first.')

    def motion_time(self):
        # The stall verdict times the robot's own motion, so it follows the clock the
        # robot moves in. A simulator slower than real time would otherwise shrink
        # the allowance (15 s of wall time is 6 s of motion at 0.4x).
        if self.cfg.get('mission_time_source','steady')=='ros':
            return self.get_clock().now().nanoseconds*1e-9
        return time.monotonic()

    def mission_elapsed(self):
        if self.started is None:
            return 0.
        if self.cfg.get('mission_time_source','steady')=='ros':
            end = getattr(self,'ended_ros',None)
            if end is None:
                end = self.get_clock().now().nanoseconds*1e-9
            return max(0.,end-self.started_ros)
        return max(0.,(getattr(self,'ended',None) or time.monotonic())-self.started)

    def mission_remaining(self):
        # Keep planning budgets unlimited too; merely skipping the deadline
        # would still reject every route after the original duration elapsed.
        if not self.cfg.get('time_limit_enabled',True):
            return math.inf
        return max(0.,self.cfg['duration']-self.mission_elapsed())

    def publish_status(self):
        elapsed = self.mission_elapsed()
        wall_elapsed = 0.0 if self.started is None else (self.ended or time.monotonic())-self.started
        data = dict(run_id=self.run_id,state=self.state,reason=self.reason,
                    near_goal_recoveries=self.near_goal_recoveries,
                    stationary_goal_cancellations=self.stationary_goal_cancellations,
                    elapsed=elapsed,
                    remaining=self.mission_remaining() if self.cfg.get('time_limit_enabled',True) else None,
                    time_limit_enabled=self.cfg.get('time_limit_enabled',True),
                    elapsed_wall=wall_elapsed,time_source=self.cfg.get('mission_time_source','steady'),
                    targets=self.registry.records(),
                    goal=None if self.goal is None else dict(x=float(self.goal[0]),y=float(self.goal[1]),
                        yaw=float(self.goal[2]),kind=self.goal[3]),
                    observed_views=len(self.inspected),transit_views=len(self.transit_views),planning=self.plan_diagnostic,
                    camera_observed_surfaces=len(self.surface_observations),
                    camera_surface_observations=self.surface_observations.tolist(),
                    rgb_approach_steps=getattr(self,'rgb_approaches',0),rgb_candidate=getattr(self,'rgb_active',None),
                    rgb_candidate_activations=getattr(self,'rgb_candidate_activations',0),
                    rgb_resumptions=self.rgb_resumptions,
                    rgb_activation_evidence=self.rgb_activation_evidence,
                    rgb_reacquisitions=getattr(self,'rgb_reacquisitions',0),
                    rgb_end_reason=getattr(self,'rgb_end_reason',None),
                    rgb_tracking_refreshes=self.rgb_tracking_refreshes,
                    rgb_position_rechecks=self.rgb_position_rechecks,
                    rgb_recheck_seconds=round(self.rgb_recheck_seconds,3),
                    retired_frontiers=getattr(self,'retired_frontiers',0),
                    translation_stalls=getattr(self,'translation_stalls',0),
                    stationary_looks=self.stationary_looks,
                    health_problem=getattr(self,'health_problem',None),
                    health_pauses=getattr(self,'health_pauses',0),
                    observation_range=self.view_range(),
                    observation_standoff=getattr(self,'observation_standoff',self.cfg.get('surface_standoff')),
                    marker_range_limit=getattr(self,'marker_range_limit',None),
                    approach_view_samples=len(getattr(self,'approach_views',[])),
                    deferred_targets=sorted(getattr(self,'deferred_targets',())),
                    settled_arrivals=getattr(self,'settled_arrivals',0),
                    rear_turns=getattr(self,'rear_turns',0),
                    navigation_retries=self.navigation_retries,
                    navigation_goals_given_up=getattr(self,'navigation_goals_given_up',0),
                    navigation_retry_reason=self.navigation_retry_reason,
                    last_navigation_result=self.last_navigation_result,
                    readiness=self.start_problem() if self.state == 'READY' else None,
                    stop_confirmed=self.state == 'FINISHED')
        self.status_pub.publish(String(data=json.dumps(data,allow_nan=False)))


def main(args=None):
    rclpy.init(args=args)
    node = Mission()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:
        # Do not leave a Nav2 goal driving the robot after this node dies.
        node.get_logger().fatal('Mission crashed; cancelling the active goal and stopping.')
        node.cancel_action()
        for _ in range(10):
            node.zero_velocity()
            time.sleep(.05)
        raise
    finally:
        node.planner.shutdown(cancel_futures=True)
        node.destroy_node()
        rclpy.try_shutdown()
