"""Real ROS serialization, synchronization and TF integration (no simulator needed)."""
import json
import math
import os
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from irobot_create_msgs.msg import AudioNoteVector, HazardDetection, HazardDetectionVector
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from tf2_ros import Buffer, TransformListener, TransformBroadcaster
from rclpy.time import Time
from rclpy.clock import ClockType
from rclpy.duration import Duration

from osp_project.perception import Perception, has_white_margin, read_marker_candidates, thin_marker_detector
from osp_project.mission import Mission
from osp_project.origin import OriginAnchor
from osp_project.depth_obstacles import project_depth


@pytest.fixture(autouse=True)
def isolated_ros_domain(monkeypatch):
    # Never inherit the simulator's domain (85) when running tests beside it.
    monkeypatch.setenv('ROS_DOMAIN_ID',os.environ.get('OSP_TEST_ROS_DOMAIN_ID','86'))


def test_mission_accepts_sensor_stamps_up_to_configured_future_offset():
    now_ns = 100_000_000_000
    now = Time(nanoseconds=now_ns, clock_type=ClockType.ROS_TIME)
    clock = SimpleNamespace(now=lambda:now)
    cfg = dict(max_sensor_future_offset=0.1, sensor_timeout=2.0)
    node = SimpleNamespace(cfg=cfg, get_clock=lambda:clock)

    def fresh(offset_ns):
        stamp = Time(nanoseconds=now_ns+offset_ns, clock_type=ClockType.ROS_TIME)
        return Mission.stamp_fresh(node,stamp.to_msg())

    assert fresh(100_000_000)
    assert not fresh(100_000_001)
    assert not fresh(-2_000_000_000)
    cfg['max_sensor_future_offset'] = 0.0
    assert not fresh(1)


def test_depth_projection_rejects_missing_and_out_of_range_pixels():
    depth = np.array([[0,1000,4000],[500,2000,np.nan]],dtype=np.float32)
    projection = [2.,0.,1.,0.,0.,2.,0.,0.,0.,0.,1.,0.]
    assert project_depth(depth,projection,.001,1,.2,3.) == pytest.approx(
        np.array([[0.,0.,1.],[-.25,.25,.5],[0.,1.,2.]]))


def test_bumper_contact_ends_running_mission():
    stopped = []
    node = SimpleNamespace(stamp_fresh=lambda stamp:True,started=1.,finish=stopped.append)
    message = HazardDetectionVector(detections=[HazardDetection(type=HazardDetection.BUMP)])
    Mission.on_hazards(node,message)
    assert node.hardware_hazard == 'bumper_contact'
    assert stopped == ['bumper_contact']


@pytest.mark.parametrize('marker_id',[7,15,32,1023])
def test_marker_margin_preserves_unknown_ids_and_rejects_scene_edges(marker_id):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    marker = (cv2.aruco.generateImageMarker(dictionary,marker_id,70)
              if hasattr(cv2.aruco,'generateImageMarker') else cv2.aruco.drawMarker(dictionary,marker_id,70))
    image = np.full((110,110),255,dtype=np.uint8)
    image[20:90,20:90] = marker
    polygon = np.float32([[20,20],[89,20],[89,89],[20,89]])
    assert has_white_margin(image,polygon)
    image[:20] = 80
    assert not has_white_margin(image,polygon)
    assert not has_white_margin(np.full((110,110),120,dtype=np.uint8),polygon)


def test_rgb_bearings_reject_small_and_unbordered_scene_decodes():
    image=np.full((96,96),120,dtype=np.uint8)
    small=np.float32([[[5,5],[11,5],[11,11],[5,11]]])
    no_margin=np.float32([[[20,20],[50,20],[50,50],[20,50]]])
    detect=lambda frame:([small,no_margin],np.array([[7],[15]]),[])
    weak = []
    bearings,positions=read_marker_candidates(image,detect,False,weak_candidates=weak)
    assert not bearings
    assert not positions
    assert not weak


def test_partial_rim_on_small_marker_produces_only_a_tracking_bearing():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    marker = (cv2.aruco.generateImageMarker(dictionary,32,70)
              if hasattr(cv2.aruco,'generateImageMarker') else cv2.aruco.drawMarker(dictionary,32,70))
    image = np.full((52,52),245,np.uint8)
    image[20:32,20:32] = cv2.resize(marker,(12,12),interpolation=cv2.INTER_NEAREST)
    image[20:32,32:] = 30
    polygon = np.float32([[[20,20],[31,20],[31,31],[20,31]]])
    detect=lambda frame:([polygon],np.array([[32]]),[])
    tracking,weak = [],[]
    bearings,positions=read_marker_candidates(image,detect,False,weak_candidates=weak,
                                              tracking_candidates=tracking)
    assert not bearings and not positions and not weak
    assert [i for i,_ in tracking]==[32]


@pytest.mark.parametrize('rim,masked_sides,strict_ids,weak_ids',[
    (0,0,[],[]), (1,0,[],[15]), (2,0,[],[15]),
    (2,1,[],[15]), (2,2,[],[]), (24,0,[15],[])])
def test_thin_prints_are_separate_from_strict_decodes(rim,masked_sides,strict_ids,weak_ids):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    marker = (cv2.aruco.generateImageMarker(dictionary,15,48)
              if hasattr(cv2.aruco,'generateImageMarker') else cv2.aruco.drawMarker(dictionary,15,48))
    image = np.full((96,96),64,np.uint8)
    image[24-rim:72+rim,24-rim:72+rim] = 245
    image[24:72,24:72] = marker
    if masked_sides >= 1:
        image[:24,24:72] = 64
    if masked_sides == 2:
        image[24:72,:24] = 64
    detect = (cv2.aruco.ArucoDetector(dictionary).detectMarkers if hasattr(cv2.aruco,'ArucoDetector')
              else lambda frame: cv2.aruco.detectMarkers(frame,dictionary))
    weak = []
    bearings,positions = read_marker_candidates(image,detect,True,weak_candidates=weak,
                                               thin_detect=thin_marker_detector(dictionary))
    assert [i for i,_ in bearings] == strict_ids
    assert [i for i,_ in positions] == strict_ids
    assert [i for i,_ in weak] == weak_ids


def test_full_thin_rim_from_crop_takes_precedence_over_three_sided_bearing():
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    marker = (cv2.aruco.generateImageMarker(dictionary,15,48)
              if hasattr(cv2.aruco,'generateImageMarker') else cv2.aruco.drawMarker(dictionary,15,48))
    image = np.full((96,192),64,np.uint8)
    for left in (24,120):
        image[22:74,left-2:left+50] = 245
        image[24:72,left:left+48] = marker
    image[:24,24:72] = 64
    first = np.float32([[[24,24],[71,24],[71,71],[24,71]]])
    second = first+np.float32([96,0])

    def decode_crop(crop):
        y,x = np.nonzero(crop == 0)
        polygon = np.float32([[[x.min(),y.min()],[x.max(),y.min()],
                               [x.max(),y.max()],[x.min(),y.max()]]])
        return [polygon],np.array([[15]]),[]

    detect = lambda frame: ([first],np.array([[15]]),[second])
    weak = []
    bearings,positions = read_marker_candidates(image,detect,False,weak_candidates=weak,
                                                thin_detect=decode_crop)
    assert not bearings and not positions
    assert [i for i,_ in weak] == [15]
    np.testing.assert_allclose(weak[0][1],second)


def test_real_mission_and_origin_nodes_initialize_without_ros_name_collisions():
    rclpy.init()
    node = Mission()
    origin = OriginAnchor()
    assert node.state == 'READY' and node.started is None
    node.publish_status()
    node.planner.shutdown(wait=False)
    origin.destroy_node()
    node.destroy_node()
    rclpy.shutdown()


def test_robot_speaker_announces_each_confirmed_marker_once():
    rclpy.init(args=['--ros-args','-p','marker_audio_topic:=/cmd_audio'])
    mission = Mission()
    listener = Node('test_marker_audio')
    executor = SingleThreadedExecutor()
    executor.add_node(listener)
    sounds = []
    listener.create_subscription(AudioNoteVector,'/cmd_audio',sounds.append,10)
    stamp = mission.get_clock().now().nanoseconds/1e9 - 1.

    def observe(marker_id, detections):
        nonlocal stamp
        stamp += .03
        payload = dict(frame='map',stamp=stamp,robot=[0.,0.,0.],ids=[],
                       bearings=[dict(id=marker_id,yaw=0.)],detections=detections)
        mission.on_observations(String(data=json.dumps(payload)))

    def wait_for_sound(count):
        deadline = time.monotonic()+1.
        while len(sounds) < count and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.02)
        assert len(sounds) == count

    try:
        deadline = time.monotonic()+3.
        while not mission.marker_audio_pub.get_subscription_count() and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.02)
        assert mission.marker_audio_pub.get_subscription_count() == 1
        mission.state,mission.started = 'OBSERVE',time.monotonic()
        mission.stable_since = mission.started-1.
        observe(7,[])
        for _ in range(mission.registry.min_hits-1):
            observe(7,[dict(id=7,point=[.6,0.,0.])])
        executor.spin_once(timeout_sec=.10)
        assert not sounds

        observe(7,[dict(id=7,point=[.6,0.,0.])])
        wait_for_sound(1)
        observe(7,[dict(id=7,point=[.6,0.,0.])])
        for _ in range(mission.registry.min_hits):
            observe(15,[dict(id=15,point=[1.4,0.,0.])])
        wait_for_sound(2)
        executor.spin_once(timeout_sec=.10)
        assert len(sounds) == 2
        for sound in sounds:
            assert sound.append
            assert [note.frequency for note in sound.notes] == [660,880]
            assert [note.max_runtime.nanosec for note in sound.notes] == [120_000_000,160_000_000]
    finally:
        executor.shutdown()
        listener.destroy_node()
        mission.planner.shutdown(wait=False)
        mission.destroy_node()
        rclpy.shutdown()


def test_start_anchor_removes_existing_odometry_offset():
    rclpy.init()
    anchor = OriginAnchor()
    source = Node('osp_test_origin_source')
    executor = SingleThreadedExecutor()
    executor.add_node(anchor)
    executor.add_node(source)
    publisher = source.create_publisher(Odometry,'/odom',qos_profile_sensor_data)
    broadcaster = TransformBroadcaster(source)
    buffer = Buffer()
    listener = TransformListener(buffer,source)
    deadline = time.monotonic()+8
    result = None
    while time.monotonic() < deadline:
        tf = TransformStamped()
        tf.header.frame_id,tf.child_frame_id = 'odom','base_link'
        tf.header.stamp = source.get_clock().now().to_msg()
        tf.transform.translation.x,tf.transform.translation.y = 2.,-3.
        tf.transform.rotation.z,tf.transform.rotation.w = math.sin(.6),math.cos(.6)
        broadcaster.sendTransform(tf)
        odom = Odometry()
        odom.header.stamp = tf.header.stamp
        publisher.publish(odom)
        for _ in range(5):
            executor.spin_once(timeout_sec=.01)
        if buffer.can_transform('mission_odom','base_link',Time()):
            result = buffer.lookup_transform('mission_odom','base_link',Time())
            break
    executor.shutdown()
    anchor.destroy_node()
    source.destroy_node()
    rclpy.shutdown()
    assert result is not None
    p,q = result.transform.translation,result.transform.rotation
    assert [p.x,p.y,q.z,q.w] == pytest.approx([0.,0.,0.,1.],abs=1e-6)


@pytest.mark.parametrize('delayed_tf,edge,rim,mask_top,distance,expected',[
    (False,100,None,False,.6,'detections'),(True,100,None,False,.6,'detections'),
    (False,100,3,False,.6,'weak_detections'),(False,20,1,False,.6,'weak_bearings'),
    (False,100,3,True,.6,'weak_bearings'),
    (False,100,3,False,2.,'oversized'),(False,100,3,True,2.,'oversized')])
def test_actual_perception_with_ros_images_scan_and_tf(delayed_tf,edge,rim,mask_top,distance,expected):
    args = ['--ros-args','-p','max_sensor_future_offset:=0.1'] if delayed_tf else []
    rclpy.init(args=args)
    detector = Perception()
    source = Node('osp_test_sensor_source')
    executor = SingleThreadedExecutor()
    executor.add_node(detector)
    executor.add_node(source)
    image_pub = source.create_publisher(Image,'/oakd/rgb/preview/image_raw',qos_profile_sensor_data)
    info_pub = source.create_publisher(CameraInfo,'/oakd/rgb/preview/camera_info',qos_profile_sensor_data)
    scan_pub = source.create_publisher(LaserScan,'/scan',qos_profile_sensor_data)
    received = []
    subscription = source.create_subscription(String,'/osp/observations',received.append,10)
    broadcaster = StaticTransformBroadcaster(source)
    transforms = []
    for parent,child,q in [('map','base_link',[0.,0.,0.,1.]),
                           ('base_link','test_laser',[0.,0.,0.,1.]),
                           ('base_link','test_camera',[-.5,.5,-.5,.5])]:
        tf = TransformStamped()
        tf.header.frame_id,tf.child_frame_id = parent,child
        tf.header.stamp = source.get_clock().now().to_msg()
        tf.transform.rotation.x,tf.transform.rotation.y,tf.transform.rotation.z,tf.transform.rotation.w = q
        transforms.append(tf)
    if delayed_tf:
        dynamic_broadcaster = TransformBroadcaster(source)
        broadcaster.sendTransform(transforms[1:])
    else:
        broadcaster.sendTransform(transforms)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    marker = (cv2.aruco.generateImageMarker(dictionary,7,edge)
              if hasattr(cv2.aruco,'generateImageMarker') else cv2.aruco.drawMarker(dictionary,7,edge))
    pixels = np.full((240,320,3),255 if rim is None else 64,np.uint8)
    y,x = 120-edge//2,160-edge//2
    if rim is not None:
        pixels[y-rim:y+edge+rim,x-rim:x+edge+rim] = 255
    if mask_top:
        pixels[:y,x:x+edge] = 64
    pixels[y:y+edge,x:x+edge] = marker[:,:,None]
    image = CvBridge().cv2_to_imgmsg(pixels,'bgr8')
    image.header.frame_id = 'test_camera'
    info = CameraInfo()
    info.header.frame_id = 'test_camera'
    info.width,info.height = 320,240
    info.k = [200.,0.,159.5,0.,200.,119.5,0.,0.,1.]
    info.d = [0.,0.,0.,0.,0.]
    info.distortion_model = 'plumb_bob'
    scan = LaserScan()
    scan.header.frame_id = 'test_laser'
    scan.angle_min,scan.angle_max,scan.angle_increment = -.5,.5,1./180
    scan.range_min,scan.range_max = .1,12.
    # 100 px at fx=200 and 0.6 m is a 0.30 m marker, the real target size; a
    # wall at 2 m would make it 1 m wide and the size gate would reject it.
    scan.ranges = [distance/math.cos(-.5+i/180) for i in range(181)]
    deadline = time.monotonic()+10
    observation = None
    while time.monotonic() < deadline:
        stamp = source.get_clock().now()
        if delayed_tf:
            stamp += Duration(seconds=.06)
        stamp = stamp.to_msg()
        image.header.stamp = info.header.stamp = scan.header.stamp = stamp
        info_pub.publish(info)
        image_pub.publish(image)
        scan_pub.publish(scan)
        if delayed_tf:
            for _ in range(8):
                executor.spin_once(timeout_sec=.005)
            transforms[0].header.stamp = stamp
            dynamic_broadcaster.sendTransform(transforms[0])
        for _ in range(10):
            executor.spin_once(timeout_sec=.01)
        observation = next((data for data in map(json.loads,(msg.data for msg in received))
                            if data[expected]),None)
        if observation is not None:
            break
    source.destroy_subscription(subscription)
    executor.shutdown()
    source.destroy_node()
    detector.destroy_node()
    rclpy.shutdown()
    assert observation is not None, f'No synchronized {expected} through the real ROS pipeline'
    if expected == 'oversized':
        assert observation['oversized'] == [7]
        assert not any(observation[key] for key in ('bearings','weak_bearings','detections','weak_detections','ids'))
        return
    if expected.startswith('weak_'):
        assert not any(observation[key] for key in ('bearings','detections','ids'))
        assert [b['id'] for b in observation['weak_bearings']] == [7]
        if expected == 'weak_bearings':
            assert not observation['weak_detections']
            return
    else:
        assert not observation['weak_bearings'] and not observation['weak_detections']
    detection = observation[expected][0]
    assert detection['id'] == 7
    assert detection['point'][:2] == pytest.approx([.6,0.],abs=.04)
    assert detection['size'] == pytest.approx(.3,abs=.04)


def test_hardware_nav2_waits_for_delayed_tf_without_changing_obstacle_settings():
    import copy
    import importlib.util
    from pathlib import Path
    from ament_index_python.packages import get_package_share_directory
    import yaml
    spec=importlib.util.spec_from_file_location('mission_launch',Path(__file__).parents[1]/'resources/mission.launch.py')
    launch=importlib.util.module_from_spec(spec);spec.loader.exec_module(launch)
    nav=yaml.safe_load((Path(get_package_share_directory('turtlebot4_navigation'))/'config/nav2.yaml').read_text())
    original=copy.deepcopy(nav)
    timeout=yaml.safe_load((Path(__file__).parents[1]/'resources/mission_r32_hardware.yaml').read_text())['navigation_tuning']['ros__parameters']['transform_wait_timeout']
    launch.configure_transform_wait(nav,timeout)
    assert nav['controller_server']['ros__parameters']['FollowPath']['transform_tolerance']==.5
    assert nav['collision_monitor']['ros__parameters']['transform_tolerance']==.5
    assert nav['collision_monitor']['ros__parameters']['source_timeout']==original['collision_monitor']['ros__parameters']['source_timeout']
    for name in ('local_costmap','global_costmap'):
        for key in ('footprint','inflation_layer','plugins'):
            assert nav[name][name]['ros__parameters'][key]==original[name][name]['ros__parameters'][key]
    with pytest.raises(ValueError):launch.configure_transform_wait(nav,2.)


def test_tf_wait_receives_requested_time_instead_of_reusing_old_pose():
    import threading
    rclpy.init()
    timer=None
    try:
        buffer=Buffer()
        old=TransformStamped()
        old.header.frame_id='map';old.child_frame_id='odom'
        old.header.stamp=Time(seconds=100).to_msg()
        old.transform.rotation.w=1.
        buffer.set_transform(old,'recorded_delay_test')
        new=TransformStamped()
        new.header.frame_id='map';new.child_frame_id='odom'
        new.header.stamp=Time(seconds=101).to_msg()
        new.transform.rotation.w=1.;new.transform.translation.x=.1
        timer=threading.Timer(.3,lambda:buffer.set_transform(new,'recorded_delay_test'))
        timer.start()
        query=Time(seconds=101)
        assert not buffer.can_transform('map','odom',query,timeout=Duration(seconds=.1))
        result=buffer.lookup_transform('map','odom',query,timeout=Duration(seconds=.5))
        assert result.header.stamp.sec==101 and result.transform.translation.x==pytest.approx(.1)
    finally:
        if timer is not None:timer.join()
        rclpy.shutdown()


def test_hardware_launch_applies_tighter_clearance_and_inflation(tmp_path):
    import importlib.util
    from pathlib import Path
    from launch import LaunchContext
    from ament_index_python.packages import get_package_share_directory
    import yaml
    root=Path(__file__).parents[1]
    spec=importlib.util.spec_from_file_location('mission_launch_tuning',root/'resources/mission.launch.py')
    launch=importlib.util.module_from_spec(spec);spec.loader.exec_module(launch)
    context=LaunchContext()
    context.launch_configurations.update(config=str(root/'resources/mission_r32_hardware.yaml'),
        output_directory=str(tmp_path),use_sim_time='false',bringup='true',rviz='false')
    launch.launch_setup(context)
    generated=yaml.safe_load((tmp_path/'effective_nav2.yaml').read_text())
    original=yaml.safe_load((Path(get_package_share_directory('turtlebot4_navigation'))/'config/nav2.yaml').read_text())
    mission=yaml.safe_load((tmp_path/'effective_mission.yaml').read_text())
    assert mission['mission']['ros__parameters']['clearance']==.25
    for name in ('local_costmap','global_costmap'):
        actual=generated[name][name]['ros__parameters']
        assert actual['inflation_layer']['inflation_radius']==.35
        assert actual['footprint']==original[name][name]['ros__parameters']['footprint']
        layer = 'voxel_layer' if name == 'local_costmap' else 'obstacle_layer'
        assert actual['static_layer']['map_topic']=='/osp/navigation_map'
        assert actual[layer]['scan']['marking'] and actual[layer]['scan']['clearing']
        assert actual[layer]['scan']['inf_is_valid']
    assert mission['mission']['ros__parameters']['map_topic']=='/osp/navigation_map'
    assert mission['recorder']['ros__parameters']['map_topic']=='/map'
    assert generated['collision_monitor']['ros__parameters']['source_timeout']==original['collision_monitor']['ros__parameters']['source_timeout']
    controller=generated['controller_server']['ros__parameters']['FollowPath']
    smooth=generated['velocity_smoother']['ros__parameters']
    behavior=generated['behavior_server']['ros__parameters']
    assert (controller['vx_max'],controller['wz_max'])==(.306,.80)
    assert (controller['ax_max'],controller['ax_min'],controller['az_max'])==(3.,-3.,4.)
    assert smooth['max_velocity']==[.306,0.,.80]
    assert smooth['max_accel']==[3.,0.,4.] and smooth['max_decel']==[-3.,0.,-4.]
    assert (behavior['max_rotational_vel'],behavior['rotational_acc_lim'])==(.70,.9)


def test_navigation_map_clears_only_confirmed_free_space():
    from nav_msgs.msg import OccupancyGrid
    from osp_project.navigation_map import NavigationMap

    rclpy.init()
    node = NavigationMap()
    try:
        msg = OccupancyGrid()
        msg.header.frame_id = 'map'
        msg.info.resolution = .1
        msg.info.width = msg.info.height = 70
        msg.info.origin.position.x = msg.info.origin.position.y = -3.55
        msg.info.origin.orientation.w = 1.
        cells = np.zeros((70,70),dtype=np.int8)
        cells[35,45] = 100  # Can be cleared when the beam reaches the wall beyond it.
        cells[35,55] = 100  # Wall at the beam's endpoint.
        cells[36,45] = -1  # Unmapped cell stays unknown.
        msg.data = cells.ravel()
        node.on_map(msg)

        tf = TransformStamped()
        tf.header.frame_id = 'map'
        tf.child_frame_id = 'laser'
        tf.transform.rotation.w = 1.
        node.buffer.set_transform_static(tf, 'unit_test')
        scan = LaserScan()
        scan.header.frame_id = 'laser'
        scan.angle_min = -.5
        scan.angle_increment = .01
        scan.range_min, scan.range_max = .05, 12.
        published = []
        node.publisher = SimpleNamespace(publish=published.append)

        def observe(distance):
            scan.ranges = [distance]*101
            scan.header.stamp = node.get_clock().now().to_msg()
            node.on_scan(scan)
            node.update()
            return np.asarray(published[-1].data).reshape(cells.shape)

        for _ in range(3):
            assert observe(math.inf)[35,45] == 100
        assert observe(2.)[35,45] == 100
        assert observe(2.)[35,45] == 100
        cleared = observe(2.)
        assert (cleared[35,45],cleared[35,55],cleared[36,45]) == (0,100,-1)
        node.last_scan_time -= Duration(seconds=1)
        node.update()
        assert np.array_equal(np.asarray(published[-1].data).reshape(cells.shape), cells)
        for _ in range(3):
            observe(2.)
        assert observe(1.)[35,45] == 100
        assert np.array_equal(np.asarray(msg.data).reshape(cells.shape), cells)
    finally:
        node.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize('key,value',[
    ('max_linear_acceleration',0.),('max_linear_deceleration',-1.),
    ('max_angular_acceleration',float('nan')),('spin_angular_acceleration',float('inf')),
    ('spin_max_angular_speed',.9),('max_linear_speed',.31),('max_angular_speed',.86)])
def test_motion_limits_reject_invalid_settings(key,value):
    import copy
    import importlib.util
    from pathlib import Path
    from ament_index_python.packages import get_package_share_directory
    import yaml
    spec=importlib.util.spec_from_file_location('mission_launch_motion',Path(__file__).parents[1]/'resources/mission.launch.py')
    launch=importlib.util.module_from_spec(spec);spec.loader.exec_module(launch)
    nav=yaml.safe_load((Path(get_package_share_directory('turtlebot4_navigation'))/'config/nav2.yaml').read_text())
    original=copy.deepcopy(nav)
    tuning=dict(max_linear_speed=.30,max_angular_speed=.8)
    tuning[key]=value
    with pytest.raises(ValueError):
        launch.configure_motion_limits(nav,tuning)
    assert nav==original


def test_motion_limits_preserve_default_acceleration_without_override():
    import copy
    import importlib.util
    from pathlib import Path
    from ament_index_python.packages import get_package_share_directory
    import yaml
    spec=importlib.util.spec_from_file_location('mission_launch_default_motion',Path(__file__).parents[1]/'resources/mission.launch.py')
    launch=importlib.util.module_from_spec(spec);spec.loader.exec_module(launch)
    nav=yaml.safe_load((Path(get_package_share_directory('turtlebot4_navigation'))/'config/nav2.yaml').read_text())
    original=copy.deepcopy(nav)
    launch.configure_motion_limits(nav,dict(max_linear_speed=.25,max_angular_speed=.65))
    for key in ('ax_max','ax_min','az_max'):
        assert nav['controller_server']['ros__parameters']['FollowPath'][key]==original['controller_server']['ros__parameters']['FollowPath'][key]
    for key in ('max_accel','max_decel'):
        assert nav['velocity_smoother']['ros__parameters'][key]==original['velocity_smoother']['ros__parameters'][key]
