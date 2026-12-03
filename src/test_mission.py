"""State-machine tests without ROS. Executes the actual Mission class with fake I/O.

These tests exercise cancellation races and deadlines, not ROS middleware wiring.
"""
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from core import (TargetRegistry,Grid,camera_surface_evidence,connected_nav_cells,observed_surface_mask,
                  marker_detection_range,nav_start_problem)


@pytest.fixture
def mission():
    source = ast.parse(Path(__file__).with_name('mission.py').read_text())
    definition = next(n for n in source.body if isinstance(n,ast.ClassDef) and n.name == 'Mission')
    clock = SimpleNamespace(now=100.0)
    namespace = dict(Node=object,np=np,json=json,math=math,TargetRegistry=TargetRegistry,time=SimpleNamespace(monotonic=lambda:clock.now),
        camera_surface_evidence=camera_surface_evidence,connected_nav_cells=connected_nav_cells,
        observed_surface_mask=observed_surface_mask,marker_detection_range=marker_detection_range,
        nav_start_problem=nav_start_problem,GoalStatus=SimpleNamespace(STATUS_SUCCEEDED=4),
        Spin=SimpleNamespace(Goal=lambda:SimpleNamespace(target_yaw=0.,time_allowance=SimpleNamespace(sec=0))))
    exec(compile(ast.Module(body=[definition],type_ignores=[]),'mission.py','exec'),namespace)
    node = namespace['Mission'].__new__(namespace['Mission'])
    node.cfg = dict(duration=600.,target_count=3,finish_on_all_approached=True,sensor_timeout=2.,max_sensor_future_offset=0.,goal_timeout=50.,
                    observation_dwell=2.,start_origin_tolerance=.3,start_heading_tolerance=.25,map_frame='map',
                    separate_final_yaw=False,near_goal_recovery=False,stop_on_no_route=False,no_route_wait=0.,
                    stationary_goal_timeout=0.,detour_costmap_topic='',stationary_look_limit=0)
    node.state,node.reason = 'NAVIGATE','running'
    node.started = 1.
    node.pending,node.goal_handle,node.cancel_requested = False,None,False
    node.action_started,node.action_kind = 90.,'navigate'
    node.action_timeout = 50.
    node.last_odom,node.speed,node.angular_speed = 100.,0.,0.
    node.stopped_since = None
    node.no_route_since = None
    node.detour_costmap = None
    node.odom_position = None
    node.look_anchor = None
    node.stationary_looks = 0
    node.registry = TargetRegistry(min_hits=3)
    node.marker_audio_pub = None
    node.stable_since = None
    node.get_clock = lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=100_000_000_000))
    node.candidate_cooldown = {}
    node.rgb_candidate_cooldown = {}
    node.rgb_tracking_history,node.rgb_tracking_refreshes = [],0
    node.rgb_position_history,node.rgb_recheck_times = {},{}
    node.rgb_recheck,node.rgb_recheck_scans = None,set()
    node.rgb_position_rechecks,node.rgb_recheck_seconds = 0,0.
    node.weak_bearing_history,node.weak_look_times = {},{}
    node.weak_look_id,node.weak_registry,node.observe_from_stamp = None,None,None
    node.plan_diagnostic = {}
    node.blocked,node.visited = [],[]
    node.approach_views = []
    node.inspected = []
    node.transit_views = []
    node.surface_observations = np.empty((0,4))
    node.coverage_frames = []
    node.last_coverage_stamp = -math.inf
    node.near_goal_since = None
    node.near_goal_recoveries = 0
    node.stationary_goal_cancellations = 0
    node.goal = (1.,2.,0.,'frontier')
    node.last_select = 0.
    node.navigation_retry_count=node.navigation_retries=0
    node.navigation_retry_reason=None
    node.cancel_next = 'OBSERVE'
    node.events = []
    node.zero_velocity = lambda:node.events.append('zero')
    node.publish_status = lambda:node.events.append('status')
    node.health = lambda:None
    node.check_map_correction = lambda:None
    node.robot_pose = lambda:np.array([0.,0.,0.])
    node.begin_spin = lambda:node.events.append('spin')
    return node,clock


def test_deadline_cancels_active_action(mission):
    node,clock = mission
    node.goal_handle = SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    clock.now = 601.
    node.tick()
    assert node.state == 'FINISHING' and node.reason == 'time_limit'
    assert 'cancel' in node.events and 'zero' in node.events


def test_unlimited_mission_keeps_planning_after_ten_minutes(mission):
    node,clock = mission
    node.cfg['time_limit_enabled'] = False
    node.state,node.observe_until = 'OBSERVE',1e9
    clock.now = 3601.
    node.tick()
    assert node.state == 'OBSERVE' and math.isinf(node.mission_remaining())
    # The finite default remains available for the next independent run.
    node.cfg['time_limit_enabled'] = True
    node.tick()
    assert node.state == 'FINISHING' and node.reason == 'time_limit'


@pytest.mark.parametrize('problem',['bumper','scan_missing_or_stale'])
def test_unlimited_mission_still_stops_on_health_failure(mission,problem):
    node,clock = mission
    node.cfg['time_limit_enabled'] = False
    clock.now = 3601.
    node.health = lambda:problem
    node.tick()
    assert node.state == 'FINISHING' and node.reason == problem
    assert 'zero' in node.events


def test_surface_coverage_requires_three_distinct_processed_camera_frames(mission):
    node,_=mission
    node.cfg.update(grounded_surface_coverage=True,camera_observation_range=2.4)
    cells=np.zeros((120,120),dtype=int);cells[54:66,44:56]=100
    node.grid=Grid(cells,.05,(0.,0.,0.))
    payload=dict(stamp=99.5,robot=[2.5,1.5,0.],robot_yaw=math.pi/2)
    node.record_camera_coverage(payload,.1,[])
    node.record_camera_coverage(payload,.1,[])
    assert len(node.coverage_frames)==1 and not len(node.surface_observations)
    for stamp in (99.7,99.9):
        payload['stamp']=stamp;node.record_camera_coverage(payload,.1,[])
    assert len(node.surface_observations)>0
    payload['stamp']=100.1;node.record_camera_coverage(payload,.5,[])
    assert not node.coverage_frames


def test_grounded_transit_rejects_turning_and_uses_real_frames(mission):
    node,_=mission
    node.cfg.update(grounded_surface_coverage=True,record_transit_views=True,camera_observation_range=2.4)
    cells=np.zeros((120,120),dtype=int);cells[54:66,44:56]=100
    node.grid=Grid(cells,.05,(0.,0.,0.));node.speed=.2
    payload=dict(stamp=99.5,robot=[2.5,1.5,0.],robot_yaw=math.pi/2)
    for stamp in (99.5,99.7,99.9):
        payload['stamp']=stamp;node.record_camera_coverage(payload,.1,[])
    assert len(node.surface_observations)>0
    node.angular_speed=.2;payload['stamp']=100.1
    node.record_camera_coverage(payload,.1,[])
    assert not node.coverage_frames


def test_completed_spin_does_not_invent_full_circle_coverage(mission):
    node,_=mission
    node.cfg['grounded_surface_coverage']=True
    node.action_kind='spin'
    node.action_done(True)
    assert node.state=='OBSERVE' and not node.inspected and not len(node.surface_observations)


def test_transit_view_uses_processed_frame_without_fusing_moving_marker(mission):
    node,_ = mission
    node.cfg['record_transit_views'] = True
    node.speed = .2
    payload = dict(stamp=100.,frame='map',robot=[1.,2.,0.],robot_yaw=.3,
                   ids=[],detections=[dict(id=7,point=[1.5,2.,0.])])
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))
    assert node.transit_views==[(1.,2.,.3)]
    assert not node.registry.records()
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))
    assert len(node.transit_views)==1
    payload['robot'][0] = 1.5
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))
    assert len(node.transit_views)==2


@pytest.mark.parametrize('condition',['turning','stale_image','stale_odom','new_id','disabled'])
def test_transit_coverage_rejects_unreliable_views(mission,condition):
    node,_ = mission
    node.cfg['record_transit_views'] = condition!='disabled'
    node.speed = .2
    node.cancel_action = lambda:None
    payload = dict(stamp=100.,frame='map',robot=[1.,2.,0.],robot_yaw=.3,ids=[],detections=[])
    if condition=='turning':
        node.angular_speed = .2
    elif condition=='stale_image':
        payload['stamp'] = 99.5
    elif condition=='stale_odom':
        node.last_odom = 99.
    elif condition=='new_id':
        payload['ids'] = [7]
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))
    assert not node.transit_views


def test_late_goal_acceptance_after_finish_is_canceled(mission):
    node,_ = mission
    node.pending = True
    node.finish('time_limit')
    handle = SimpleNamespace(accepted=True,
        get_result_async=lambda:SimpleNamespace(add_done_callback=lambda callback:None),
        cancel_goal_async=lambda:node.events.append('cancel_late'))
    node.accepted(SimpleNamespace(result=lambda:handle))
    assert node.state == 'FINISHING'
    assert node.goal_handle is handle and 'cancel_late' in node.events


def test_never_claim_stopped_with_outstanding_goal(mission):
    node,clock = mission
    node.state = 'FINISHING'
    node.pending = True
    for now in [100.,101.,102.]:
        clock.now,node.last_odom = now,now
        node.tick()
    assert node.state == 'FINISHING' and node.stopped_since is None


def test_never_claim_stopped_with_stale_odometry(mission):
    node,clock = mission
    node.state = 'FINISHING'
    clock.now = 110.
    node.tick()
    assert node.state == 'FINISHING'


def test_finishes_only_after_stationary_dwell(mission):
    node,clock = mission
    node.state = 'FINISHING'
    node.tick()
    assert node.state == 'FINISHING'
    clock.now,node.last_odom = 101.1,101.1
    node.tick()
    assert node.state == 'FINISHED'


def test_sensor_loss_stops_mission(mission):
    node,_ = mission
    node.health = lambda:'scan_missing_or_stale'
    node.tick()
    assert node.state == 'FINISHING'
    assert node.reason == 'scan_missing_or_stale'


def test_start_rejects_missing_sensors_and_off_origin(mission):
    node,_ = mission
    node.state = 'READY'
    node.health = lambda:'camera_localization_missing_or_stale'
    assert node.start_problem() == 'camera_localization_missing_or_stale'
    response = node.start(None,SimpleNamespace(success=False,message=''))
    assert not response.success
    node.health = lambda:None
    node.robot_pose = lambda:np.array([2.,0.,0.])
    assert node.start_problem() == 'start_pose_not_at_origin'
    response = node.start(None,SimpleNamespace(success=False,message=''))
    assert not response.success and 'origin' in response.message
    node.robot_pose = lambda:np.zeros(3)
    node.speed = .04
    assert node.start_problem() == 'robot_not_stationary'
    node.speed = 0.
    assert node.start_problem() is None


def test_failed_navigation_blacklists_goal(mission):
    node,_ = mission
    node.action_done(False)
    assert node.state == 'EXPLORE'
    assert node.blocked[0][0] == (1.,2.)


def test_r32_rejects_nav2_success_short_of_requested_position(mission):
    node,_ = mission
    node.cfg['nav_goal_position_tolerance'] = .15
    node.goal = (.34,.15,0.,'frontier')
    node.robot_pose = lambda:np.array([.12,.13,0.])
    node.action_done(True)
    assert node.state == 'EXPLORE'
    assert not node.visited
    assert node.blocked[0][0] == (.34,.15)
    assert node.last_navigation_result == dict(nav2_succeeded=True,
        position_error_m=pytest.approx(.221,abs=.001),accepted=False)


@pytest.mark.parametrize('alternative',[(1.,-2.,0.,'frontier'),None])
def test_blocked_r32_goal_dispatches_alternative_or_stops(mission,alternative):
    node,clock = mission
    node.cfg['stop_on_no_route'] = True
    node.action_done(False)
    assert node.blocked == [((1.,2.),clock.now)]

    node.state = 'PLANNING'
    node.route_tail = []
    node.plan_future = SimpleNamespace(done=lambda:True,result=lambda:(alternative,{}))
    node.navigate = lambda goal:node.events.append(('navigate',goal))
    node.tick()

    if alternative is None:
        assert node.state == 'FINISHING' and node.reason == 'no_safe_route'
        assert 'zero' in node.events
        clock.now += 1
        node.last_odom = clock.now
        node.tick()
        clock.now += 1.1
        node.last_odom = clock.now
        node.tick()
        assert node.state == 'FINISHED'
    else:
        assert node.events == [('navigate',alternative)]
    assert 'spin' not in node.events


def test_r32_waits_stationary_for_initial_map_to_offer_route(mission):
    node,clock = mission
    node.cfg.update(stop_on_no_route=True,no_route_wait=4.)
    node.route_tail = []
    node.navigate = lambda goal:node.events.append(('navigate',goal))

    def complete_plan(goal):
        node.state = 'PLANNING'
        node.plan_future = SimpleNamespace(done=lambda:True,result=lambda:(goal,{}))
        node.tick()

    complete_plan(None)
    assert node.state == 'EXPLORE' and not node.events
    clock.now += 2.
    complete_plan((1.,-2.,0.,'frontier'))
    assert node.events == [('navigate',(1.,-2.,0.,'frontier'))]
    assert node.no_route_since is None


def test_observation_waits_for_cancellation_result(mission):
    node,_ = mission
    node.state = 'CANCELING'
    node.action_done(False)
    assert node.state == 'OBSERVE' and node.observe_until == 102.


def test_inspection_arrival_observes_instead_of_spinning(mission):
    node,clock = mission
    node.goal = (1.,2.,0.,'inspect')
    node.action_done(True)
    assert node.state == 'OBSERVE' and 'spin' not in node.events
    assert node.inspected == []
    clock.now = 103.
    node.stable_since = 101.
    node.tick()
    assert node.state == 'EXPLORE' and node.inspected == [(0.,0.,0.)]


def test_frontier_arrival_observes_without_redundant_full_spin(mission):
    node,_ = mission
    node.action_done(True)
    assert node.state == 'OBSERVE' and 'spin' not in node.events
    assert len(node.visited) == 1


def test_arrival_turns_to_camera_heading_before_observing(mission):
    node,_ = mission
    node.cfg['separate_final_yaw'] = True
    node.goal = (1.,2.,math.pi/2,'inspect')
    node.spin_action = object()
    sent = []
    node.send_action = lambda client,goal,kind:sent.append((goal.target_yaw,kind))
    node.action_done(True)
    assert sent==[(math.pi/2,'look')] and node.state=='SCAN'
    assert node.inspected==[]
    node.action_kind='look'
    node.action_done(True)
    assert node.state=='OBSERVE'


def test_stationary_near_goal_cancels_before_recovery_turn(mission):
    node,clock = mission
    node.cfg['near_goal_recovery'] = True
    node.goal = (.3,0.,math.pi/2,'inspect')
    node.goal_handle = SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.tick()
    assert node.state=='NAVIGATE' and 'cancel' not in node.events
    clock.now,node.last_odom = 102.1,102.1
    node.tick()
    assert node.state=='CANCELING' and node.cancel_next=='FACE_GOAL'
    assert node.near_goal_recoveries==1 and node.events==['cancel']
    sent = []
    node.spin_action = object()
    node.send_action = lambda client,goal,kind:sent.append((goal.target_yaw,kind))
    node.goal_handle = None
    node.action_done(False)
    assert node.state=='SCAN' and sent==[(math.pi/2,'look')]
    assert node.inspected==[]


@pytest.mark.parametrize('speed,angular,distance',[(.1,0.,.3),(0.,.1,.3),(0.,0.,.6)])
def test_near_goal_recovery_does_not_cancel_motion_or_distant_goal(mission,speed,angular,distance):
    node,clock = mission
    node.cfg['near_goal_recovery'] = True
    node.goal = (distance,0.,0.,'inspect')
    node.speed,node.angular_speed = speed,angular
    node.goal_handle = SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.near_goal_since = 90.
    node.tick()
    assert node.state=='NAVIGATE' and node.near_goal_since is None and not node.events


def test_deadline_takes_priority_over_near_goal_recovery(mission):
    node,clock = mission
    node.cfg['near_goal_recovery'] = True
    node.goal = (.3,0.,0.,'inspect')
    node.near_goal_since = 590.
    node.goal_handle = SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    clock.now,node.last_odom = 601.,601.
    node.tick()
    assert node.state=='FINISHING' and node.reason=='time_limit' and node.near_goal_recoveries==0


def test_stationary_distant_goal_is_blocked_before_replanning(mission):
    node,clock = mission
    node.cfg['stationary_goal_timeout'] = 12.
    node.goal_handle = SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.stable_since = 80.
    node.tick()
    assert node.state=='NAVIGATE' and not node.events
    clock.now,node.last_odom = 102.,102.
    node.tick()
    assert node.state=='CANCELING' and node.events==['cancel']
    assert node.blocked==[((1.,2.),102.)] and node.stationary_goal_cancellations==1
    node.goal_handle = None
    node.action_done(False)
    assert node.state=='EXPLORE'


def test_rear_goal_rotates_before_forward_only_navigation(mission):
    node,_ = mission
    node.spin_action = object()
    sent = []
    node.send_action = lambda client,goal,kind:sent.append((goal.target_yaw,kind))
    node.navigate((-1.,0.,0.,'frontier'))
    assert node.state == 'SCAN' and sent == [(math.pi,'align')]
    continued = []
    node.navigate = lambda goal,align:continued.append((goal,align))
    node.action_kind = 'align'
    node.action_done(True)
    assert continued == [((-1.,0.,0.,'frontier'),False)]
    assert not node.inspected  # A partial turn must not count as a full camera scan.


def stuck_behind(node,clock,goal):
    """Navigate toward goal while parked, two ticks 2.1 s apart."""
    node.goal = goal
    node.goal_handle = SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.tick();clock.now += 2.1;node.tick()


def test_turns_in_place_only_after_standing_still_with_the_goal_behind(mission):
    node,clock = mission
    node.cfg.update(stop_on_no_route=True,rear_goal_align_angle=2.1)
    node.spin_action = object()
    stuck_behind(node,clock,(-.42,.02,0.,'inspect'))
    assert node.state=='CANCELING' and node.cancel_next=='ALIGN' and node.rear_turns==1
    assert not node.blocked
    sent = []
    node.send_action = lambda client,goal,kind:sent.append((round(goal.target_yaw,2),kind))
    node.goal_handle = None
    node.action_done(False)  # the cancelled navigation reports back
    assert node.state=='SCAN' and sent==[(round(math.atan2(.02,-.42),2),'align')]
    continued = []
    node.navigate = lambda goal,align=True:continued.append((goal,align))
    node.action_kind = 'align'
    node.action_done(True)
    assert continued == [((-.42,.02,0.,'inspect'),False)]


@pytest.mark.parametrize('goal,speed,angular',[((0.,1.,0.,'inspect'),0.,0.),  # beside, not behind
                                              ((-.42,0.,0.,'inspect'),0.,.3),  # already turning
                                              ((-.2,0.,0.,'inspect'),0.,0.)])  # too close to matter
def test_no_rear_turn_unless_parked_with_the_goal_behind(mission,goal,speed,angular):
    node,clock = mission
    node.cfg.update(stop_on_no_route=True,rear_goal_align_angle=2.1)
    node.speed,node.angular_speed = speed,angular
    stuck_behind(node,clock,goal)
    assert node.state=='NAVIGATE' and not getattr(node,'rear_turns',0)


def test_rear_turn_happens_once_per_goal_and_a_refused_turn_drives_on(mission):
    node,clock = mission
    node.cfg.update(stop_on_no_route=True,rear_goal_align_angle=2.1)
    goal = (-1.,0.,0.,'inspect')
    stuck_behind(node,clock,goal)
    assert node.rear_turns==1
    continued = []
    node.navigate = lambda goal,align=True:continued.append((goal,align))
    node.state,node.action_kind,node.goal_handle = 'SCAN','align',None
    node.action_done(False)  # Nav2 refused the turn
    assert continued==[(goal,False)] and not node.blocked
    node.state = 'NAVIGATE'
    stuck_behind(node,clock,goal)  # same goal, parked again: the stall verdict owns it now
    assert node.state=='NAVIGATE' and node.rear_turns==1


def test_look_goal_turns_then_observes_without_marking_a_full_scan(mission):
    node,_ = mission
    node.spin_action = object()
    sent = []
    node.send_action = lambda client,goal,kind:sent.append((goal.target_yaw,kind))
    node.navigate((0.,0.,math.pi/2,'look'))
    assert sent==[(math.pi/2,'look')] and node.state=='SCAN'
    node.action_kind='look'
    node.action_done(True)
    assert node.state=='OBSERVE' and not node.inspected


def test_hardware_look_budget_requires_odometry_translation_to_reset(mission):
    node,_ = mission
    node.cfg['stationary_look_limit'] = 2
    node.spin_action = object()
    node.stamp_fresh = lambda _:True
    node.send_action = lambda client,goal,kind:node.events.append(kind)
    position = SimpleNamespace(x=0., y=0.)
    velocity = SimpleNamespace(linear=SimpleNamespace(x=0.,y=0.),angular=SimpleNamespace(z=.4))
    odom = SimpleNamespace(header=SimpleNamespace(stamp=None),
                           pose=SimpleNamespace(pose=SimpleNamespace(position=position)),
                           twist=SimpleNamespace(twist=velocity))
    node.on_odom(odom)
    for yaw in (.5, 1.5, 2.5):
        node.navigate((0.,0.,yaw,'look'))
    assert node.events == ['look','look']
    assert not node.look_allowed()
    position.x = .21
    node.on_odom(odom)
    assert node.look_allowed()


def test_planning_discards_goal_blocked_in_latest_nav2_costmap(mission):
    node,_ = mission
    node.cfg.update(detour_costmap_topic='/global_costmap/costmap',stop_on_no_route=True)
    cells = np.zeros((80,80),dtype=int)
    cells[:,45] = 99
    node.detour_costmap = Grid(cells,.05,(-2.,-2.,0.))
    node.state = 'PLANNING'
    node.route_tail = []
    node.plan_future = SimpleNamespace(done=lambda:True,result=lambda:((.6,0.,0.,'frontier'),{}))
    node.navigate = lambda goal:pytest.fail('Sent a disconnected goal to Nav2')
    node.tick()
    assert node.state == 'FINISHING' and node.reason == 'no_safe_route'
    assert node.plan_diagnostic['rejection_reason'] == 'latest_nav2_costmap_unreachable'


def test_long_goal_uses_its_budget_without_weakening_mission_deadline(mission):
    node,clock = mission
    node.action_started,node.action_timeout = 0.,120.
    node.goal_handle = SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.tick()
    assert node.state == 'NAVIGATE'
    clock.now = 121.
    node.tick()
    assert node.state == 'CANCELING' and 'cancel' in node.events


def test_three_approached_ids_still_continue_mapping_until_deadline(mission):
    node,_ = mission
    node.cfg['finish_on_all_approached'] = False
    for marker,x in [(7,5.),(15,8.),(32,11.)]:
        for stamp in [1.,2.,3.]:
            node.registry.add(marker,[x,5.],stamp,[0.,0.])
    node.tick()
    assert node.state == 'NAVIGATE'
    for marker,x in [(7,5.),(15,8.),(32,11.)]:
        for stamp in (4.,5.,6.):
            node.registry.add(marker,[x,5.],stamp,[x-1,5.])
    assert all(target['approached'] for target in node.registry.records())
    node.tick()
    assert node.state == 'NAVIGATE' and node.reason == 'running'


def test_hardware_finishes_after_all_ids_are_confirmed_and_approached(mission):
    node,_ = mission
    node.goal_handle = SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    for marker,x in [(7,5.),(15,8.),(32,11.)]:
        for stamp in [1.,2.,3.]:
            node.registry.add(marker,[x,5.],stamp,[0.,0.])
    node.tick()
    assert node.state=='NAVIGATE' and not node.events
    for marker,x in [(7,5.),(15,8.),(32,11.)]:
        node.registry.add(marker,[x,5.],4.,[x-1,5.])
    node.tick()
    assert node.state=='NAVIGATE' and not node.events
    for marker,x in [(7,5.),(15,8.),(32,11.)]:
        for stamp in (5.,6.):
            node.registry.add(marker,[x,5.],stamp,[x-1,5.])
    node.tick()
    assert node.state=='FINISHING' and node.reason=='targets_complete'
    assert 'cancel' in node.events and 'zero' in node.events


def test_motion_detects_candidates_but_only_stationary_samples_update_map(mission):
    node,clock = mission
    node.state = 'SCAN'
    message = SimpleNamespace(data=json.dumps(dict(stamp=100.,frame='map',robot=[0,0],ids=[7],
                                                    detections=[dict(id=7,point=[1,1,0])])))
    node.on_observations(message)
    assert node.state == 'CANCELING'
    assert node.registry.records() == []
    node.state = 'OBSERVE'
    node.stable_since = 99.
    node.on_observations(message)
    assert node.registry.records()[0]['id'] == 7


def test_rgb_bearing_approach_uses_short_known_free_step(mission):
    node,clock = mission
    node.cfg['clearance'] = .30
    from osp_project.core import Grid
    node.grid = Grid(np.zeros((80,80),dtype=int),.05,(-2.,-2.,0.))
    node.rgb_active,node.rgb_steps,node.rgb_until,node.rgb_approaches = 7,0,200.,0
    node.rgb_candidates = {7:dict(yaw=0.,time=clock.now,hits=3)}
    goals=[]
    node.navigate=lambda g:goals.append(g)
    assert node.approach_rgb_candidate(clock.now)
    assert np.allclose(goals[0][:2],[.4,0.]) and goals[0][3]=='rgb_approach'
    assert node.rgb_approaches==1 and not node.registry.records()


def test_rgb_step_respects_depth_obstacles_in_nav2_costmap(mission):
    node,clock = mission
    node.cfg.update(clearance=.30,detour_costmap_topic='/global_costmap/costmap')
    cells = np.zeros((80,80),dtype=int)
    node.grid = Grid(cells,.05,(-2.,-2.,0.))
    costmap = cells.copy()
    costmap[:,44] = 99
    node.detour_costmap = Grid(costmap,.05,node.grid.origin)
    node.rgb_active,node.rgb_steps,node.rgb_until = 7,0,200.
    node.rgb_candidates = {7:dict(yaw=0.,time=clock.now)}
    node.navigate = lambda goal:pytest.fail('Sent an RGB step through a Nav2 obstacle')
    assert not node.approach_rgb_candidate(clock.now)
    assert node.rgb_end_reason == 'no_safe_step'


def test_rgb_bearing_does_not_drive_into_unknown_or_use_stale_candidate(mission):
    node,clock = mission
    node.cfg['clearance'] = .30
    from osp_project.core import Grid
    node.grid = Grid(np.full((80,80),-1,dtype=int),.05,(-2.,-2.,0.))
    node.rgb_active,node.rgb_steps,node.rgb_until,node.rgb_approaches = 7,0,200.,0
    node.rgb_candidates = {7:dict(yaw=0.,time=clock.now,hits=3)}
    node.navigate=lambda g:pytest.fail('must not drive into unknown space')
    assert not node.approach_rgb_candidate(clock.now)
    node.rgb_active=7
    node.grid = Grid(np.zeros((80,80),dtype=int),.05,(-2.,-2.,0.))
    assert not node.approach_rgb_candidate(clock.now+4.)


@pytest.mark.parametrize('gap, starts_approach', [(0.1, True), (3.234, True), (3.501, False)])
def test_two_rgb_bearings_start_approach_without_inventing_position(mission, gap, starts_approach):
    node,clock = mission
    node.get_clock = lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=round(clock.now*1e9)))
    node.cfg['rgb_candidate_approach']=True
    node.rgb_candidates={}
    node.rgb_active=None
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    payload=dict(frame='map',robot=[0.,0.,0.],robot_yaw=0.,ids=[],detections=[],
                 bearings=[dict(id=7,yaw=.1)],stamp=99.8)
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))
    assert node.state=='NAVIGATE' and node.rgb_active is None and 'cancel' not in node.events
    payload['stamp'] += gap
    clock.now += gap
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))
    if not starts_approach:
        assert node.state=='NAVIGATE' and node.rgb_active is None and 'cancel' not in node.events
        assert not node.registry.records()
        return
    assert node.state=='CANCELING' and node.rgb_active==7
    assert 'cancel' in node.events and not node.registry.records()
    node.action_done(False)
    assert node.state=='OBSERVE' and node.observe_until==clock.now


def thin_frame(node,stamp,angle=.3,position=None,robot_x=0.,robot_yaw=0.,marker_id=15):
    node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=round(stamp*1e9)))
    payload=dict(frame='map',stamp=stamp,robot=[robot_x,0.,0.],robot_yaw=robot_yaw,
                 ids=[],detections=[],bearings=[],weak_bearings=[dict(id=marker_id,yaw=angle)],
                 weak_detections=[] if position is None else [dict(id=marker_id,point=position)])
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))


def test_thin_margin_only_turns_once_after_independent_consistent_bearings(mission):
    node,clock=mission
    node.cfg['rgb_candidate_approach']=True
    node.rgb_active=None
    node.rgb_candidates={}
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.spin_action=object()
    commands=[]
    node.send_action=lambda client,goal,kind:commands.append((client,kind,goal.target_yaw))
    for stamp,angle in [(99.,.1),(99.,.1),(99.2,.5),(99.8,.3),(100.,.33)]:
        thin_frame(node,stamp,angle)
    assert node.state=='NAVIGATE' and not node.events
    thin_frame(node,100.1,.31)
    assert node.state=='CANCELING' and node.events==['cancel'] and not commands
    node.goal_handle=None
    node.action_done(False)
    node.tick()
    assert commands==[(node.spin_action,'look',pytest.approx(.31))]
    node.action_kind='look'
    node.action_done(True)
    assert node.state=='OBSERVE' and node.rgb_active is None and not node.registry.records()
    for stamp in (100.2,100.4,100.6):
        thin_frame(node,stamp,robot_yaw=.3)
    node.state='EXPLORE'
    for stamp in (110.,110.2,110.4):
        thin_frame(node,stamp)
    assert len(commands)==1 and node.state=='EXPLORE' and not node.registry.records()


def test_thin_position_requires_settled_centered_recheck_then_targeted_close_visit(mission):
    node,clock=mission
    node.cfg['rgb_candidate_approach']=True
    node.rgb_active=None
    node.rgb_candidates={}
    node.registry=TargetRegistry(min_hits=5)
    node.stable_since=clock.now-1.
    for stamp in (99.6,99.8,100.):
        thin_frame(node,stamp,angle=0.,position=[3.,0.])
    assert node.state=='VERIFY_BEARING' and not node.registry.records()
    node.tick()
    assert node.state=='OBSERVE'
    thin_frame(node,100.1,angle=.4,position=[3.,0.])
    thin_frame(node,100.2,angle=0.,position=[3.,0.],marker_id=32)
    node.stable_since=None
    thin_frame(node,100.3,angle=0.,position=[3.,0.])
    assert not node.weak_registry.records()
    node.stable_since=clock.now-1.
    for stamp in (100.4,100.5,100.6,100.7):
        thin_frame(node,stamp,angle=0.,position=[3.,0.])
    assert not node.registry.records()  # The planner sees no partial weak track.
    thin_frame(node,100.8,angle=0.,position=[3.,0.])
    record,=node.registry.records()
    assert record['id']==15 and record['confirmed'] and not record['approached']
    node.state='NAVIGATE'
    node.goal=(1.4,0.,0.,'approach')
    node.plan_diagnostic={'approach_target':15}
    for stamp in (102.,102.1,102.2):
        thin_frame(node,stamp,angle=0.,position=[3.,0.],robot_x=1.4)
        thin_frame(node,stamp,angle=.5,marker_id=32)
    assert node.state=='NAVIGATE' and not node.registry.records()[0]['approached']
    node.observe_arrival()
    for stamp in (102.3,102.4,102.5,102.6,102.7):
        thin_frame(node,stamp,angle=0.,position=[3.,0.],robot_x=1.4)
    assert node.registry.records()[0]['approached']


def test_first_metric_candidate_shares_the_rgb_retry_cooldown(mission):
    node,clock=mission
    node.cfg['rgb_candidate_approach']=True
    node.rgb_candidates={};node.rgb_active=None
    payload=dict(frame='map',robot=[0.,0.,0.],robot_yaw=0.,ids=[7],detections=[],
                 bearings=[dict(id=7,yaw=.4)],stamp=99.6)
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))
    assert node.rgb_active is None and node.state=='NAVIGATE'
    payload['stamp']=99.8
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))
    assert node.rgb_active==7 and node.state=='OBSERVE'
    assert node.rgb_candidate_cooldown[7]==clock.now
    assert node.rgb_candidate_activations==1
    assert not node.registry.records()  # A bearing is not a measured map position.
    node.rgb_active=None;node.state='NAVIGATE';payload.update(stamp=99.9,ids=[])
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))
    assert node.rgb_active is None  # Retain the bounded RGB retry cooldown.


@pytest.mark.parametrize('times,edge_ratio,positions,expected',[
    ((0.,.125),.85,True,None),
    ((0.,.125,1.125),.85,True,None),
    ((0.,.4),.85,True,'lidar_positions'),
    ((0.,.26,.66),.34,False,'rgb_bearings'),
    ((0.,.26,.66),.25,False,None),
])
def test_rgb_approach_admission_requires_persistent_bearings_or_distinct_lidar(mission,times,edge_ratio,positions,expected):
    node,clock=mission
    node.cfg.update(rgb_candidate_approach=True,rgb_approach_guard=True)
    node.rgb_candidates={}
    node.rgb_active=None
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=round(clock.now*1e9)))
    for index,elapsed in enumerate(times):
        clock.now=100.+elapsed
        data=dict(frame='map',stamp=clock.now,robot=[0.,0.,0.],robot_yaw=0.,ids=[7],
                  mode='lidar',range_stamp_ns=100+index,
                  detections=[dict(id=7,point=[.7,0.])] if positions else [],
                  bearings=[dict(id=7,yaw=.1,edge_ratio=edge_ratio)])
        node.on_observations(SimpleNamespace(data=json.dumps(data)))
    if expected is None:
        assert node.rgb_active is None and node.state=='NAVIGATE' and not node.events
    else:
        assert node.rgb_active==7 and node.state=='CANCELING' and node.events==['cancel']
        assert node.rgb_activation_evidence==expected


def test_confirmed_marker_measurement_does_not_cancel_its_navigation(mission):
    node,_=mission
    node.cfg['rgb_candidate_approach']=True
    node.rgb_candidates={};node.rgb_active=None
    for stamp in (97.,98.,99.):
        node.registry.add(7,[3.,0.],stamp,[0.,0.])
    node.goal=(1.5,0.,0.,'approach')
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    payload=dict(frame='map',robot=[0.,0.,0.],robot_yaw=0.,ids=[7],detections=[],
                 bearings=[dict(id=7,yaw=0.)],stamp=100.)
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))
    assert node.registry.records()[0]['confirmed'] and not node.registry.records()[0]['approached']
    assert node.state=='NAVIGATE' and node.rgb_active is None and 'cancel' not in node.events


@pytest.mark.parametrize('remaining,expected_resume',[(15.,True),(-1.,False)])
def test_stale_rgb_restarts_on_fresh_same_id_with_original_budget(mission,remaining,expected_resume):
    node,clock=mission
    node.cfg['rgb_candidate_approach']=True
    node.rgb_active,node.rgb_steps,node.rgb_until=15,4,clock.now+remaining
    node.rgb_resumptions=0
    node.rgb_candidates={15:dict(yaw=.1,time=96.,stamp=99.,hits=2)}
    node.rgb_candidate_cooldown={15:90.,32:90.}
    node.end_rgb_approach('stale')
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    payload=dict(frame='map',robot=[0.,0.,0.],robot_yaw=0.,ids=[],detections=[],stamp=100.,
                 bearings=[dict(id=32,yaw=.2),dict(id=15,yaw=.1)])
    node.on_observations(SimpleNamespace(data=json.dumps(payload)))
    assert node.rgb_active==(15 if expected_resume else None)
    assert node.rgb_resumptions==int(expected_resume)
    assert node.rgb_steps==4 and node.rgb_until==clock.now+remaining
    if expected_resume:
        assert node.state=='CANCELING' and 'cancel' in node.events
        node.action_done(False)
        assert node.state=='OBSERVE' and node.observe_until==clock.now
    else:
        assert node.state=='NAVIGATE' and 'cancel' not in node.events


def test_finished_frontier_is_cancelled_without_extra_wall_scan(mission):
    node,clock=mission
    from osp_project.core import Grid
    cells=np.zeros((60,60),dtype=int)
    cells[0,:]=cells[-1,:]=100
    cells[:,0]=cells[:,-1]=100
    node.grid=Grid(cells,.1,(0.,0.,0.))
    node.cfg.update(retire_stale_frontiers=True,frontier_min_gain=1.5)
    node.retired_frontiers=0
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.tick()
    assert node.state=='CANCELING' and node.cancel_next=='EXPLORE'
    assert node.retired_frontiers==1 and 'cancel' in node.events


def test_translation_watchdog_catches_spinning_without_forward_progress(mission):
    node,clock=mission
    node.cfg['translation_stall_timeout']=15.
    node.progress_anchor=np.array([0.,0.])
    node.progress_since=70.
    node.translation_stalls=0
    node.speed,node.angular_speed=0.,.4
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.tick()
    assert node.translation_stalls==1 and node.state=='CANCELING'
    assert node.cancel_next=='EXPLORE' and node.blocked


def test_ros_mission_budget_is_independent_of_wall_clock_and_freezes_on_finish(mission):
    node,wall=mission
    node.cfg['mission_time_source']='ros'
    node.started_ros=20.
    sim=SimpleNamespace(now=120.)
    node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=int(sim.now*1e9)))
    node.state='OBSERVE'
    node.observe_until=1e9
    wall.now=1000.
    node.tick()
    assert node.state=='OBSERVE' and node.mission_elapsed()==pytest.approx(100.)
    sim.now=620.
    node.tick()
    assert node.state=='FINISHING' and node.reason=='time_limit'
    assert node.mission_elapsed()==pytest.approx(600.)
    sim.now=650.
    assert node.mission_elapsed()==pytest.approx(600.)


def test_reached_approach_records_view_instead_of_blocking_navigation_area(mission):
    node,clock=mission
    node.goal=(1.,2.,0.,'approach')
    node.action_done(True)
    assert node.state=='OBSERVE' and not node.blocked
    clock.now=node.observe_until+1.
    node.stable_since=clock.now-2.
    node.robot_pose=lambda:np.array([1.,2.,0.])
    node.tick()
    assert node.state=='EXPLORE' and not node.blocked
    assert len(node.approach_views)==1 and np.allclose(node.approach_views[0][0],[1.,2.])
    node.action_done(False)
    assert len(node.blocked)==1  # A real navigation failure still blocks the area.


def test_stale_rgb_returns_once_to_observed_view_without_metric_target(mission):
    node,clock=mission
    node.cfg.update(clearance=.3,rgb_reacquire_view=True)
    node.grid=Grid(np.zeros((80,80),dtype=int),.05,(-2.,-2.,0.))
    node.rgb_active,node.rgb_steps,node.rgb_until=32,0,135.
    node.rgb_candidates={32:dict(yaw=.5,time=96.,view=(.3,0.,.2))}
    goals=[];node.navigate=lambda g:goals.append(g)
    assert node.approach_rgb_candidate(clock.now)
    assert goals==[(.3,0.,.2,'rgb_reacquire')]
    assert node.rgb_reacquisitions==1 and not node.registry.records()
    assert not node.approach_rgb_candidate(clock.now+1)
    assert node.rgb_end_reason=='stale_after_reacquire'


@pytest.mark.parametrize('unsafe', ['unknown','far','expired'])
def test_rgb_recovery_rejects_unsafe_or_expired_view(mission,unsafe):
    node,clock=mission
    node.cfg.update(clearance=.3,rgb_reacquire_view=True)
    node.grid=Grid(np.full((160,160),-1 if unsafe=='unknown' else 0,dtype=int),.05,(-4.,-4.,0.))
    node.rgb_active,node.rgb_steps,node.rgb_until=32,0,99. if unsafe=='expired' else 135.
    node.rgb_candidates={32:dict(yaw=.5,time=96.,view=(3. if unsafe=='far' else .3,0.,.2))}
    node.navigate=lambda g:pytest.fail('unsafe recovery goal')
    assert not node.approach_rgb_candidate(clock.now)
    assert node.rgb_active is None


def test_rgb_loss_cancels_motion_but_retains_candidate_for_recovery(mission):
    node,clock=mission
    node.cfg['rgb_reacquire_view']=True
    node.rgb_active,node.rgb_until=32,135.
    node.rgb_candidates={32:dict(time=96.)}
    node.cancel_action=lambda:node.events.append('cancel')
    node.tick()
    assert node.state=='CANCELING' and node.rgb_active==32
    assert 'cancel' in node.events


def test_rgb_keep_view_steps_toward_marker_without_large_centering_spin(mission):
    node,clock=mission
    node.cfg.update(clearance=.3,rgb_keep_view=True)
    node.grid=Grid(np.zeros((80,80),dtype=int),.05,(-2.,-2.,0.))
    node.rgb_active,node.rgb_steps,node.rgb_until,node.rgb_approaches=32,0,135.,0
    node.rgb_candidates={32:dict(yaw=.5,time=100.)}
    goals=[];node.navigate=lambda g:goals.append(g)
    assert node.approach_rgb_candidate(clock.now)
    assert goals[0][3]=='rgb_approach' and goals[0][2]==0.
    assert np.allclose(goals[0][:2],.4*np.array([math.cos(.5),math.sin(.5)]))
    assert not node.registry.records()


def test_rgb_keep_view_waits_for_fresh_frame_then_expires(mission):
    node,clock=mission
    node.cfg.update(clearance=.3,rgb_keep_view=True)
    node.rgb_active,node.rgb_steps,node.rgb_until=32,0,135.
    node.rgb_candidates={32:dict(yaw=.5,time=99.)}
    node.navigate=lambda g:pytest.fail('old frame cannot command motion')
    assert node.approach_rgb_candidate(clock.now)
    assert not node.approach_rgb_candidate(clock.now+3.)
    assert node.rgb_end_reason=='stale'


def test_rgb_keep_view_limits_rotation_for_large_bearing_error(mission):
    node,clock=mission
    node.cfg.update(rgb_keep_view=True)
    node.rgb_active,node.rgb_steps,node.rgb_until=32,0,135.
    node.rgb_candidates={32:dict(yaw=.8,time=100.)}
    goals=[];node.navigate=lambda g:goals.append(g)
    assert node.approach_rgb_candidate(clock.now)
    assert goals==[(0.,0.,.15,'look')]


@pytest.mark.parametrize('bearing',[.6,.8,-.8])
def test_visible_edge_marker_skips_both_centering_and_navigation_alignment(mission,bearing):
    node,clock=mission
    node.cfg.update(clearance=.3,rgb_keep_view=True,rgb_edge_step=True)
    node.grid=Grid(np.zeros((80,80),dtype=int),.05,(-2.,-2.,0.))
    node.rgb_active,node.rgb_steps,node.rgb_until,node.rgb_approaches=32,0,135.,0
    node.rgb_candidates={32:dict(yaw=bearing,time=100.)}
    goals=[];node.navigate=lambda g,align=True:goals.append((g,align))
    assert node.approach_rgb_candidate(clock.now)
    goal,align=goals[0]
    assert goal[3]=='rgb_approach' and goal[2]==0. and align is False
    assert np.allclose(goal[:2],.4*np.array([math.cos(bearing),math.sin(bearing)]))
    assert not node.registry.records()


@pytest.mark.parametrize('blocked',[True,False])
def test_edge_tracking_rejects_unknown_space_and_backward_bearing(mission,blocked):
    node,clock=mission
    node.cfg.update(clearance=.3,rgb_keep_view=True,rgb_edge_step=True)
    node.grid=Grid(np.full((80,80),-1 if blocked else 0,dtype=int),.05,(-2.,-2.,0.))
    node.rgb_active,node.rgb_steps,node.rgb_until,node.rgb_approaches=32,0,135.,0
    node.rgb_candidates={32:dict(yaw=.8 if blocked else 2.,time=100.)}
    node.navigate=lambda *a,**kw:pytest.fail('unsafe tracking motion')
    assert not node.approach_rgb_candidate(clock.now)
    assert node.rgb_end_reason==('no_safe_step' if blocked else 'bearing_behind_robot')


def test_partial_margin_only_extends_an_active_track(mission):
    node,clock=mission
    node.cfg.update(rgb_candidate_approach=True,clearance=.3,rgb_keep_view=True,rgb_edge_step=True)
    node.rgb_active=None
    node.rgb_candidates={7:dict(yaw=.1,time=96.,stamp=96.)}
    node.navigate=lambda *a,**kw:pytest.fail('a partial rim cannot start motion')
    frame=dict(stamp=99.4,tracking_bearings=[dict(id=7,yaw=.11)])
    for stamp in (99.4,99.6,99.8):
        node.refresh_rgb_tracking(dict(frame,stamp=stamp),clock.now)
    assert 'tracking_time' not in node.rgb_candidates[7]
    node.rgb_active,node.rgb_steps,node.rgb_until=7,1,125.
    for stamp in (99.4,99.4,99.6):
        node.refresh_rgb_tracking(dict(frame,stamp=stamp),clock.now)
    assert 'tracking_time' not in node.rgb_candidates[7]
    node.refresh_rgb_tracking(dict(frame,stamp=99.8),clock.now)
    assert node.rgb_candidates[7]['tracking_time']==100.
    assert node.rgb_candidates[7]['time']==96.
    assert node.approach_rgb_candidate(clock.now)
    assert not node.approach_rgb_candidate(102.)
    assert node.rgb_end_reason=='stale'


@pytest.mark.parametrize('gap,same_scan,distance,starts',[
    (.125,False,.032,False),(.40,True,.024,False),
    (.40,False,.24,False),(.40,False,.024,True)])
def test_rgb_navigating_fix_pair_requires_time_scan_and_position_agreement(mission,gap,same_scan,distance,starts):
    node,clock=mission
    node.state='OBSERVE'
    node.cfg.update(rgb_position_recheck=True,clearance=.25,rgb_keep_view=True,rgb_edge_step=True)
    node.grid=Grid(np.full((80,80),-1,dtype=int),.05,(-2.,-2.,0.))
    node.rgb_active,node.rgb_steps,node.rgb_until=7,0,125.
    node.rgb_candidates={7:dict(yaw=.6,time=99.9)}
    node.observe_until=100.
    node.navigate=lambda *a,**kw:pytest.fail('the direct RGB route is blocked')
    for stamp,scan,point in [(99.95-gap,1,[.7,0.]),(99.95,1 if same_scan else 2,[.7+distance,0.])]:
        node.remember_rgb_positions(dict(stamp=stamp,range_stamp_ns=scan,mode='lidar',
                                        detections=[dict(id=7,point=point)]),set())
    assert node.approach_rgb_candidate(clock.now) is starts
    if starts:
        assert node.rgb_position_rechecks==1 and node.events==['zero']
        assert not node.registry.records()
        clock.now=102.9
        node.tick()
        assert node.rgb_recheck is not None and node.events==['zero','zero']
        clock.now=103.
        node.tick()
        assert node.rgb_recheck is None and node.rgb_recheck_seconds==3.
        assert node.rgb_position_rechecks==1 and node.state=='EXPLORE'
    else:
        assert node.rgb_recheck is None and node.rgb_end_reason=='no_safe_step'


def test_rgb_recheck_counts_only_fresh_stationary_fixes_from_distinct_scans(mission):
    node,clock=mission
    node.state='OBSERVE'
    node.rgb_recheck=(7,100.,100.)
    node.rgb_active,node.rgb_steps,node.rgb_until=7,0,125.
    node.rgb_candidates={}
    node.observe_until=100.
    node.stable_since=100.
    node.registry=TargetRegistry(min_hits=5)
    node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=round(clock.now*1e9)))
    for now,stamp,scan in [(100.4,100.4,1),(100.5,99.99,2),
                           (100.6,100.6,3),(100.7,100.7,3),
                           (100.8,100.8,4),(100.9,100.9,5),(101.,101.,6)]:
        clock.now=node.last_odom=now
        data=dict(stamp=stamp,range_stamp_ns=scan,frame='map',robot=[0.,0.,0.],
                  detections=[dict(id=7,point=[.7,0.,0.])],ids=[])
        node.on_observations(SimpleNamespace(data=json.dumps(data)))
    assert node.registry.records()[0]['hits']==4 and not node.registry.records()[0]['confirmed']
    clock.now=node.last_odom=101.1
    node.on_observations(SimpleNamespace(data=json.dumps(dict(data,stamp=101.1,range_stamp_ns=7))))
    assert node.registry.records()[0]['confirmed']
    node.tick()
    assert node.rgb_recheck is None and node.rgb_recheck_seconds==pytest.approx(1.1)


def test_overdue_plan_revalidates_latest_map_before_motion(mission):
    node,_=mission
    node.state='PLANNING';node.route_tail=[]
    node.plan_sequence=3;node.planning_revision=10;node.cfg['clearance']=.3
    node.grid=Grid(np.full((40,40),100),.1,(-2.,-2.,0.))
    updated=dict(faces=[],time=99.)
    diagnostic=dict(_face_revisit_state=updated,selection_policy='overdue_face')
    node.plan_future=SimpleNamespace(done=lambda:True,result=lambda:((1.,1.,0.,'inspect'),diagnostic))
    node.navigate=lambda goal:node.events.append('unsafe_navigation')
    node.tick()
    assert node.face_revisit_state==updated
    assert node.state=='EXPLORE' and 'unsafe_navigation' not in node.events
    assert node.plan_diagnostic['rejection_reason']=='latest_map_unreachable'
    assert '_face_revisit_state' not in node.plan_diagnostic


def test_stale_sensor_pauses_within_grace_and_resumes(mission):
    node,clock = mission
    node.cfg['health_grace'] = 10.
    node.goal_handle = SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.health = lambda:'camera_localization_missing_or_stale'
    node.tick()
    assert node.state == 'CANCELING' and node.cancel_next == 'EXPLORE'
    assert node.health_problem == 'camera_localization_missing_or_stale' and node.health_pauses == 1
    assert 'cancel' in node.events and 'zero' in node.events
    # The cancelled goal is not a navigation failure: nothing is blocked.
    node.goal_handle = None
    node.action_done(False)
    assert node.state == 'EXPLORE' and not node.blocked
    clock.now = 105.
    node.health = lambda:None
    node.tick()
    assert node.health_problem is None and node.health_problem_since is None
    assert node.state not in ('FINISHING','FINISHED') and node.health_pauses == 1


def test_stale_sensor_ends_mission_after_grace(mission):
    node,clock = mission
    node.cfg['health_grace'] = 10.
    node.health = lambda:'scan_missing_or_stale'
    node.tick()
    assert node.state != 'FINISHING'
    clock.now = 109.
    node.tick()
    assert node.state != 'FINISHING'
    clock.now = 110.5
    node.tick()
    assert node.state == 'FINISHING' and node.reason == 'scan_missing_or_stale'


def test_hazard_and_zero_grace_stop_immediately(mission):
    node,_ = mission
    node.cfg['health_grace'] = 10.
    node.hardware_hazard = 'bumper_contact'
    node.health = lambda:'bumper_contact'
    node.tick()
    assert node.state == 'FINISHING' and node.reason == 'bumper_contact'


def test_missing_pose_in_action_callback_does_not_crash(mission):
    node,_ = mission
    node.robot_pose = lambda:None
    node.navigate((1.,1.,0.,'inspect'))
    assert node.state == 'EXPLORE'
    node.goal = (1.,1.,0.,'look')
    node.face_goal()
    assert node.state == 'OBSERVE'


def test_marker_size_caps_observation_range_by_camera_resolution(mission):
    node,_ = mission
    messages = []
    node.get_logger = lambda:SimpleNamespace(warn=messages.append,error=messages.append)
    node.cfg.update(camera_observation_range=2.4,surface_standoff=1.8,marker_size=0.)
    node.update_observation_limits(180.)
    assert node.view_range() == 2.4 and not messages
    # 0.20 m marker, fx 222 px: 0.9*222*0.20/14 = 2.85 m, beyond the configured 2.4 m.
    node.cfg['marker_size'] = .20
    node.update_observation_limits(222.)
    assert node.observation_range == 2.4 and node.observation_standoff == 1.8 and not messages
    # 0.10 m marker, fx 180 px: 0.9*180*0.10/14 = 1.157 m.
    node.cfg['marker_size'] = .10
    node.update_observation_limits(180.)
    assert node.observation_range == pytest.approx(1.157,abs=1e-3)
    assert node.observation_standoff == pytest.approx(.8*node.observation_range)
    assert len(messages) == 1
    node.update_observation_limits(180.)
    assert len(messages) == 1


def test_translation_watchdog_allows_a_turn_in_progress_but_not_endless_spinning(mission):
    node,clock=mission
    node.cfg['translation_stall_timeout']=15.
    node.progress_anchor=np.array([0.,0.])
    node.progress_since=node.turn_since=80.
    node.progress_yaw=0.
    node.translation_stalls=0
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    # 20 s without translation, but the heading just changed: still aligning.
    node.robot_pose=lambda:np.array([0.,0.,1.0])
    node.tick()
    assert node.translation_stalls==0 and node.state=='NAVIGATE'
    # Keeps turning past twice the timeout with no forward progress: a stall.
    clock.now=111.
    node.robot_pose=lambda:np.array([0.,0.,2.0])
    node.tick()
    assert node.translation_stalls==1 and node.state=='CANCELING'


def test_translation_watchdog_follows_the_simulator_clock(mission):
    node,clock=mission
    node.cfg.update(translation_stall_timeout=15.,mission_time_source='ros')
    sim=SimpleNamespace(now=100.)
    node.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=int(sim.now*1e9)))
    node.started_ros=0.
    node.progress_anchor=np.array([0.,0.])
    node.progress_since=node.turn_since=100.
    node.progress_yaw=0.
    node.translation_stalls=0
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.robot_pose=lambda:np.array([0.,0.,0.])
    # 40 s of wall time but only 10 s of simulated motion: not a stall yet.
    clock.now+=40.
    sim.now=110.
    node.tick()
    assert node.translation_stalls==0 and node.state=='NAVIGATE'
    sim.now=116.
    node.tick()
    assert node.translation_stalls==1 and node.state=='CANCELING'


def test_unseen_target_is_set_aside_after_bounded_approaches(mission):
    node,_=mission
    node.cfg['approach_attempt_limit']=3
    node.get_logger=lambda:SimpleNamespace(warn=lambda text:node.events.append(text))
    node.navigate=lambda goal:node.events.append(('navigate',goal[3]))
    node.route_tail=[]
    for stamp in (1.,2.,3.):
        node.registry.add(0,[5.,0.],stamp,[0.,0.])
    goal=(1.,0.,0.,'approach')
    def plan(result,diagnostic):
        node.state='PLANNING'
        node.plan_future=SimpleNamespace(done=lambda:True,result=lambda:(result,dict(diagnostic)))
        node.tick()
    plan(goal,dict(approach_target=0));plan(goal,dict(approach_target=0))
    # Measured again on the way in: a real marker restarts the count.
    node.registry.add(0,[5.,0.],4.,[2.,0.])
    plan(goal,dict(approach_target=0));plan(goal,dict(approach_target=0))
    assert node.deferred_targets==set()
    plan(goal,dict(approach_target=0))
    assert node.deferred_targets=={0}
    # Other goals do not count against a target.
    plan((2.,0.,0.,'inspect'),{})
    assert node.approach_attempts[0][0]==3
    # With nowhere else to go the target is released for another bounded round.
    plan(None,{})
    assert node.deferred_targets==set() and node.approach_attempts=={} and node.state=='EXPLORE'
    assert 'spin' not in node.events


def test_parked_aligned_robot_just_outside_tolerance_counts_as_arrived(mission):
    node,clock=mission
    node.cfg.update(settled_arrival_radius=.30,translation_stall_timeout=15.)
    node.goal=(1.,2.,.5,'inspect')
    node.progress_anchor=np.array([.8,2.]);node.progress_since=node.turn_since=99.;node.progress_yaw=.5
    node.translation_stalls=0
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.robot_pose=lambda:np.array([.8,2.,.45])
    node.tick()
    assert node.state=='NAVIGATE'
    clock.now+=2.1
    node.tick()
    assert node.state=='CANCELING' and node.cancel_next=='OBSERVE' and node.settled_arrivals==1
    assert not node.blocked and node.translation_stalls==0
    node.action_done(False)
    assert node.state=='OBSERVE'


def test_settled_frontier_arrival_marks_the_place_visited(mission):
    node,clock=mission
    node.cfg['settled_arrival_radius']=.30
    node.goal=(1.,2.,.5,'frontier')
    node.visited=[];node.detour_attempts=2
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.robot_pose=lambda:np.array([.8,2.,.45])
    node.tick();clock.now+=2.1;node.tick()
    assert node.settled_arrivals==1 and node.state=='CANCELING' and node.detour_attempts==0
    assert len(node.visited)==1 and np.allclose(node.visited[0][0],[.8,2.])


@pytest.mark.parametrize('pose,speed,angular',[((.8,2.,1.2),0.,0.),((.5,2.,.5),0.,0.),((.8,2.,.5),.1,0.),((.8,2.,.5),0.,.3)])
def test_settled_arrival_needs_a_parked_aligned_nearby_robot(mission,pose,speed,angular):
    node,clock=mission
    node.cfg['settled_arrival_radius']=.30
    node.goal=(1.,2.,.5,'inspect')
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.robot_pose=lambda:np.array(pose)
    node.speed,node.angular_speed=speed,angular
    node.tick();clock.now+=3.;node.tick()
    assert node.state=='NAVIGATE' and not node.events


def test_nav2_arrival_survives_a_centimetre_of_pose_jitter(mission):
    node,_=mission
    node.cfg.update(nav_goal_position_tolerance=.15,settled_arrival_radius=.30)
    node.goal=(1.,2.,0.,'inspect')
    node.detour_attempts,node.detour_reference_yaw=0,None
    node.robot_pose=lambda:np.array([1.162,2.,0.])
    node.action_done(True)
    assert node.state=='OBSERVE' and node.last_navigation_result['accepted'] and not node.blocked


@pytest.mark.parametrize('late,reason',[(3,'time_limit'),(0,'no_safe_route')])
def test_running_out_of_time_is_not_reported_as_no_route(mission,late,reason):
    node,_=mission
    node.cfg.update(stop_on_no_route=True,no_route_wait=0.)
    node.state='PLANNING';node.route_tail=[]
    node.plan_future=SimpleNamespace(done=lambda:True,result=lambda:(None,dict(out_of_time_candidates=late)))
    node.tick()
    assert node.state=='FINISHING' and node.reason==reason


@pytest.mark.parametrize('code',[0,100,102,200,202])
def test_nav2_transient_result_retains_goal_and_retries_with_limit(mission,code):
    node,clock=mission
    node.cfg.update(navigation_retry_limit=2,navigation_retry_delay=.75,navigation_retry_wait=5.)
    goal=node.goal
    node.nav2_can_reach=lambda pose,target:True
    node.navigate=lambda target,**kwargs:node.events.append(('retry',target,kwargs))
    result=SimpleNamespace(status=6,result=SimpleNamespace(error_code=code,error_msg=''))
    future=SimpleNamespace(result=lambda:result)
    for attempt in range(2):
        node.state='NAVIGATE'
        node.result(future)
        assert node.state=='NAV_WAIT' and node.goal==goal and not node.blocked
        assert node.last_navigation_result['error_code']==code
        clock.now+=.5
        node.tick()
        assert not any(isinstance(e,tuple) for e in node.events)
        clock.now+=.5
        node.tick()
        assert node.events[-1]==('retry',goal,dict(align=False,retry=True))
        node.events.clear()
    node.state='NAVIGATE'
    node.result(future)
    # The spent budget gives up this goal only; the mission keeps exploring.
    assert node.state=='EXPLORE' and node.reason=='running'
    assert node.navigation_retries==2 and node.navigation_goals_given_up==1
    assert node.blocked[0][0]==goal[:2]


def test_real_no_path_result_selects_an_alternative(mission):
    node,_=mission
    node.cfg.update(navigation_retry_limit=2,navigation_retry_delay=.75,navigation_retry_wait=5.)
    node.action_done(False,208,'No valid path')
    assert node.state=='EXPLORE' and node.blocked[0][0]==node.goal[:2]
    assert node.navigation_retries==0


def test_sensor_pause_preserves_navigation_goal_until_cancel_ack(mission):
    node,clock=mission
    node.cfg.update(health_grace=10.,navigation_retry_limit=2,navigation_retry_delay=.75,navigation_retry_wait=5.)
    goal=node.goal
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.health=lambda:'scan_missing_or_stale'
    node.tick()
    assert node.state=='CANCELING' and node.cancel_next=='NAV_WAIT'
    node.tick()
    assert node.cancel_next=='NAV_WAIT' and node.navigation_retries==1
    node.goal_handle=None
    node.action_done(False)
    assert node.state=='NAV_WAIT' and node.goal==goal and not node.blocked
    node.health=lambda:None
    node.nav2_can_reach=lambda pose,target:True
    node.navigate=lambda target,**kwargs:node.events.append(('retry',target))
    clock.now+=2
    node.tick()
    assert node.state=='NAV_WAIT'
    clock.now+=1
    node.tick()
    assert node.events[-1]==('retry',goal)


def test_retried_goal_requires_fresh_safe_route_and_is_given_up_if_blocked(mission):
    node,clock=mission
    node.cfg.update(navigation_retry_limit=2,navigation_retry_delay=.75,navigation_retry_wait=5.)
    goal=node.goal
    node.action_done(False,102,'TF error')
    node.nav2_can_reach=lambda pose,target:False
    node.navigate=lambda *args,**kwargs:pytest.fail('blocked retry must not move')
    clock.now+=1
    node.tick()
    assert node.state=='NAV_WAIT'
    clock.now+=5
    node.tick()
    assert node.state=='EXPLORE' and node.reason=='running'
    assert node.blocked[0][0]==goal[:2] and node.navigation_goals_given_up==1


def test_sensor_pauses_past_the_retry_budget_give_up_only_that_goal(mission):
    node,_=mission
    node.cfg.update(health_grace=10.,navigation_retry_limit=2,navigation_retry_delay=.75,navigation_retry_wait=5.)
    goal=node.goal
    node.navigation_retry_count=2
    node.goal_handle=SimpleNamespace(cancel_goal_async=lambda:node.events.append('cancel'))
    node.health=lambda:'scan_missing_or_stale'
    node.tick()
    assert node.state=='CANCELING' and node.cancel_next=='EXPLORE'
    assert node.blocked[0][0]==goal[:2] and node.navigation_goals_given_up==1
    node.goal_handle=None
    node.action_done(False)
    assert node.state=='EXPLORE' and node.reason=='running'


def test_rejected_goal_past_the_retry_budget_is_given_up(mission):
    node,_=mission
    node.cfg.update(require_nav2_lifecycle=True,navigation_retry_limit=2,
                    navigation_retry_delay=.75,navigation_retry_wait=5.)
    goal=node.goal
    node.navigation_retry_count=2
    node.accepted(SimpleNamespace(result=lambda:SimpleNamespace(accepted=False)))
    assert node.state=='EXPLORE' and node.reason=='running'
    assert node.blocked[0][0]==goal[:2] and node.navigation_goals_given_up==1
