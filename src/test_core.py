import csv
import json
import math

import cv2
import numpy as np
import pytest
import yaml
from scipy import ndimage

from core import (Grid, TargetRegistry, choose_goal, inspection_candidates, visible_surfaces,
                  plan_mission_goal, mapping_gain, depth_point, lidar_intersection, transform,
                  deduplicate_surfaces, exploration_utility, surface_weights, coverage_route,
                  detour_waypoint)
from storage import save_snapshot
from experiments import fixed_frame_evaluation, target_face_exposure, saved_result_evaluation
from sim_world import load_scene, scene_bounds, scene_grid, randomize_scene, target_hidden, evaluate_map


def test_transform_round_trip():
    point = np.array([1.,2.,3.])
    q = [0,0,math.sin(math.pi/4),math.cos(math.pi/4)]
    assert np.allclose(transform(point,[3,4,0],q),[1,5,3])


def test_marker_evaluation_uses_saved_start_frame_and_preserves_old_diagnostic():
    data = dict(world_to_map_at_start=dict(matrix=[[0.,-1.],[1.,0.]],translation=[3.,4.]),
                status=dict(targets=[dict(id=7,x=1.,y=4.996,confirmed=True)]),
                position_errors_m={'7':1.7},ids_correct=True,all_approached=True,stopped=True,
                map_quality=dict(passed=False))
    scene = dict(targets=[dict(id=7,x=1.,y=2.,yaw=0.)])
    result = fixed_frame_evaluation(data,scene)
    assert result['position_errors_m']['7']<1e-8
    assert result['end_pose_aligned_position_errors_m']['7']==1.7
    assert result['marker_evaluation']=='pass' and result['evaluation']=='fail'
    assert data['position_errors_m']['7']==1.7


def test_rotated_grid_round_trip():
    grid = Grid(np.zeros((20,20)),.1,(2.,-1.,math.pi/3))
    for row,col in [(0,0),(19,19),(3,7)]:
        assert grid.index(*grid.world(row,col)) == (row,col)
    assert grid.index(*grid.world(-1,-1)) == (-1,-1)


def test_offline_wall_exposure_separates_heading_from_box_occlusion():
    scene = dict(room_size=[8.,8.],partitions=[],obstacles=[],
                 targets=[dict(id=7,x=3.95,y=0.,yaw=0.,attached_to='wall_east')])
    samples = [dict(x=1.5,y=0.,yaw=0.,elapsed=t) for t in (0.,1.,2.)]
    clear = target_face_exposure(samples,scene,2.8)[7]
    assert clear['first_unoccluded_view_seconds']==0.
    assert clear['unoccluded_view_seconds']==2.
    scene['obstacles'] = [dict(x=2.5,y=0.,sx=.5,sy=1.,yaw=0.)]
    blocked = target_face_exposure(samples,scene,2.8)[7]
    assert blocked['first_camera_heading_seconds']==0.
    assert blocked['first_unoccluded_view_seconds'] is None
    assert blocked['unoccluded_view_seconds']==0.
    scene['obstacles'] = []
    for sample in samples:
        sample['yaw'] = math.pi
    assert target_face_exposure(samples,scene,2.8)[7]['first_camera_heading_seconds'] is None


def test_depth_ignores_holes_and_outliers():
    depth = np.full((100,100),2000,dtype=np.uint16)
    depth[40:45,40:45] = 0
    depth[55:58,55:58] = 60000
    corners = np.array([[30,30],[70,30],[70,70],[30,70]],float)
    k = np.array([[100,0,50],[0,100,50],[0,0,1]],float)
    assert np.allclose(depth_point(depth,corners,k,.001,.2,5),[0,0,2])
    assert depth_point(np.zeros_like(depth),corners,k,.001,.2,5) is None


def test_lidar_camera_offset_and_wall_intersection():
    points = np.column_stack((np.full(101,2.),np.linspace(-1,1,101),np.zeros(101)))
    origin = np.array([.2,.1,.5])
    direction = np.array([1.,.2,0.])
    assert np.allclose(lidar_intersection(origin,direction,points),[2,.46,0])
    assert lidar_intersection(origin,[-1,0,0],points) is None


def test_lidar_does_not_invent_a_surface_across_gap():
    points = np.column_stack((np.full(11,2.),np.linspace(-.1,.1,11),np.zeros(11)))
    points[3:8] = np.nan
    assert lidar_intersection([0,0,0],[1,0,0],points) is None


def test_registry_requires_independent_consistent_frames():
    registry = TargetRegistry(min_hits=3)
    registry.add(7,[1,1],1,[0,0])
    registry.add(7,[1,1],1,[0,0])
    assert not registry.records()[0]['confirmed']
    assert not registry.add(7,[8,8],2,[0,0])
    registry.add(7,[1.01,1],3,[0,0])
    registry.add(7,[1,1.01],4,[0,0])
    assert registry.records()[0]['confirmed']
    assert registry.records()[0]['approached']
    assert len(registry.records()) == 1


def test_registry_far_observation_not_approach_and_stale_not_confirmed():
    registry = TargetRegistry(min_hits=3,window=2.)
    for stamp in [1,4,7]:
        registry.add(4,[4,4],stamp,[0,0])
    assert not registry.records()[0]['confirmed']
    for stamp in [7.1,7.2,7.3]:
        registry.add(4,[4,4],stamp,[0,0])
    assert registry.records()[0]['confirmed']
    assert not registry.records()[0]['approached']


def test_close_measurements_replace_distant_approach_estimate():
    registry=TargetRegistry(min_hits=3)
    for stamp in range(1,9):
        registry.add(7,[4.3,0.],stamp,[0.,0.])
    assert registry.records()[0]['confirmed'] and not registry.records()[0]['approached']
    registry.add(7,[4.,0.],9.,[2.5,0.])
    registry.add(7,[4.01,0.],10.,[2.5,0.])
    assert not registry.records()[0]['approached']
    registry.add(7,[3.99,0.],11.,[2.5,0.])
    registry.add(7,[4.3,0.],12.,[0.,0.])
    target=registry.records()[0]
    assert target['approached'] and target['x']==pytest.approx(4.)


def test_conflicting_ids_on_same_physical_marker_count_once():
    registry = TargetRegistry(min_hits=3)
    for stamp in range(1,21):
        registry.add(32,[2.,1.],stamp,[1.,1.])
    for stamp in range(21,27):
        registry.add(1023,[2.05,1.02],stamp,[1.,1.])
    assert [r['id'] for r in registry.records()] == [32]
    for stamp in range(30,35):
        registry.add(7,[4.,4.],stamp,[3.,4.])
    assert [r['id'] for r in registry.records()] == [7,32]


def test_consistent_reobservation_updates_position_after_map_adjustment():
    registry = TargetRegistry(min_hits=3)
    for stamp in [1,2,3]:
        registry.add(7,[1,1],stamp,[0,0])
    assert not registry.add(7,[2,2],4,[0,0])
    assert not registry.add(7,[2,2],4,[0,0])
    assert not registry.add(7,[2.01,2],5,[0,0])
    assert registry.add(7,[2,2.01],6,[0,0])
    assert registry.records()[0]['x'] == pytest.approx(2)
    assert registry.records()[0]['approached']  # A verified past visit remains a visit.


def test_frontier_goal_stays_in_reachable_safe_space():
    cells = np.full((60,80),-1)
    cells[5:55,5:35] = 0
    cells[5:55,45:75] = 0  # disconnected island
    grid = Grid(cells,.1,(0,0,0))
    robot = grid.world(30,15)
    goal = choose_goal(grid,robot,.3)
    assert goal is not None
    row,col = grid.index(*goal[:2])
    _,distance = grid.reachable(robot,.3)
    assert np.isfinite(distance[row,col])
    assert col < 35
    assert cells[row,col] == 0


def test_detour_selects_connected_right_space_and_rejects_sealed_side():
    slam = Grid(np.zeros((41, 41), dtype=int), .05, (-1.025, -1.025, 0.))
    costmap = Grid(slam.cells.copy(), slam.resolution, slam.origin)
    robot = np.zeros(3)
    goal = detour_waypoint(slam, costmap, robot, .30, [], [], .18, 'right')
    assert goal is not None and goal[1] <= -.15 and goal[3] == 'detour'
    # Unknown and inscribed costs form a barrier between the robot and an
    # otherwise empty side. It cannot be used as a path to the far side.
    costmap.cells[14:19, :20] = -1
    costmap.cells[14:19, 20:] = 99
    costmap.cells[19:20, :] = 99
    alternate = detour_waypoint(slam, costmap, robot, .30, [], [], .18, 'right')
    assert alternate is not None and alternate[1] > .15
    costmap.cells[21, :] = 99
    costmap.cells[20, [19,21]] = 99
    assert detour_waypoint(slam, costmap, robot, .30, [], [], .18, 'right') is None


def test_detour_keeps_the_original_right_side_after_turning():
    grid = Grid(np.zeros((61, 61), dtype=int), .05, (-1.525, -1.525, 0.))
    robot = np.array([0., -.4, -math.pi/2])
    goal = detour_waypoint(grid, grid, robot, .30, [], [], .18, 'right', reference_yaw=0.)
    assert goal is not None
    assert goal[1] <= robot[1] - .15


def test_simple_policy_uses_connected_nav2_cells_for_marker_approach():
    slam = Grid(np.zeros((80, 80), dtype=int), .05, (0., 0., 0.))
    costmap = Grid(slam.cells.copy(), slam.resolution, slam.origin)
    robot = np.array([1., 2., 0.])
    records = [dict(confirmed=True, approached=False, x=3.1, y=2.1)]
    kwargs = dict(simple_remaining=600., allow_detour=False)
    baseline, _ = plan_mission_goal(slam, robot, .30, records, [], [], **kwargs)
    assert baseline[3] == 'approach'
    row, col = costmap.index(*baseline[:2])
    costmap.cells[row-1:row+2, col-1:col+2] = 99
    costmap.cells[row, col] = 0
    alternate, diagnostic = plan_mission_goal(
        slam, robot, .30, records, [], [], detour_costmap=costmap, **kwargs)
    assert alternate[3] == 'approach'
    assert alternate[:2] != baseline[:2]
    assert diagnostic['nav2_filtered_goal_cells'] > 0


def test_approach_goal_faces_target_and_avoids_wall():
    cells = np.zeros((60,60),dtype=int)
    cells[:,40] = 100
    grid = Grid(cells,.1,(0,0,0))
    target = grid.world(30,40)
    goal = choose_goal(grid,[1,3],.3,target=target)
    assert goal is not None and goal[0] < 4
    assert .75 <= np.linalg.norm(target-np.array(goal[:2])) <= 1.6
    assert goal[2] == pytest.approx(math.atan2(target[1]-goal[1],target[0]-goal[0]))


def test_blocked_all_goals_returns_none():
    grid = Grid(np.zeros((10,10)),.1,(0,0,0))
    assert choose_goal(grid,[.5,.5],.3,blocked=[[.5,.5]]) is None


def test_tight_start_connects_outward_without_lowering_goal_clearance():
    cells = np.zeros((40,60),dtype=int)
    cells[:,0] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    robot = grid.world(20,5)  # 0.25m from wall: below desired 0.30, above hard 0.23.
    safe,distances = grid.reachable(robot,.30)
    assert not safe[20,5] and np.isfinite(distances[20,20])
    assert not np.isfinite(distances[20,4])  # Never move closer to wall.
    goal = choose_goal(grid,robot,.30)
    assert goal is not None and safe[grid.index(*goal[:2])]


def test_start_inside_physical_clearance_does_not_plan_through_wall():
    cells = np.zeros((40,60),dtype=int)
    cells[:,0] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    assert not np.isfinite(grid.reachable(grid.world(20,3),.30)[1]).any()


def test_lidar_free_polygon_repairs_unknown_hole_but_preserves_occupied_cells():
    cells = np.zeros((60,60),dtype=int)
    cells[29:32,32:35] = -1
    cells[30,40] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    robot = grid.world(30,30)
    assert not np.isfinite(grid.reachable(robot,.30)[1]).any()
    angles = np.linspace(0,2*math.pi,100)
    polygon = robot+.7*np.column_stack((np.cos(angles),np.sin(angles)))
    repaired = grid.observed_free(polygon)
    assert np.isfinite(repaired.reachable(robot,.30)[1]).any()
    assert repaired.cells[30,40] == 100 and grid.cells[30,33] == -1


def test_inspection_visits_box_back_and_stops_revisiting_observed_faces():
    cells = np.zeros((120,120),dtype=int)
    cells[50:70,50:70] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    robot = [1.5,3.]
    inspected = [(1.5,3.,0.)]
    goals = []
    for _ in range(6):
        candidates,_,_,_ = inspection_candidates(grid,robot,.30,inspected)
        if not candidates:
            break
        goal = min(candidates,key=lambda g:np.linalg.norm(np.array(g[:2])-robot))
        goals.append(goal)
        inspected.append(goal[:3])
        robot = goal[:2]
    assert any(goal[0] > 3.5 for goal in goals)  # Back of the initially seen west face.
    assert len(goals) == 3
    assert not inspection_candidates(grid,robot,.30,inspected)[0]


def test_diagonal_nearby_inspection_does_not_become_zero_motion_nav_goal():
    cells=np.zeros((100,100),dtype=int)
    cells[40:60,60:70]=100
    grid=Grid(cells,.05,(-2.,-2.,0.))
    # Grid path is 0.30 m, while Euclidean distance is inside Nav2's 0.25 m tolerance.
    robot=np.array([-.4750000238418579+.17,.5+.17])
    candidates,_,_,_=inspection_candidates(grid,robot,.30,observed_surfaces=np.empty((0,4)))
    moves=[g for g in candidates if g[3]=='inspect']
    assert moves and all(np.linalg.norm(np.asarray(g[:2])-robot)>=.4 for g in moves)
    # Turning to observe from the actual position remains available.
    assert any(g[3]=='look' for g in candidates)


def test_failed_same_position_look_is_not_selected_continuously():
    cells=np.zeros((100,100),dtype=int)
    cells[40:60,60:70]=100
    grid=Grid(cells,.05,(-2.,-2.,0.))
    robot=np.array([0.,0.])
    args=dict(observed_surfaces=np.empty((0,4)))
    candidates,_,covered,_=inspection_candidates(grid,robot,.30,**args)
    look=next(g for g in candidates if g[3]=='look')
    repeated,_,after,_=inspection_candidates(grid,robot,.30,inspected=[look[:3]]*8,**args)
    assert not any(g[3]=='look' and abs(math.atan2(math.sin(g[2]-look[2]),math.cos(g[2]-look[2])))<.2
                   for g in repeated)
    assert any(g[3]=='inspect' for g in repeated)
    # A failed viewing attempt must not mark the face as actually observed.
    assert np.array_equal(covered,after) and not after.any()
    # After other viewpoints, the old direction may be tried again.
    later,_,_,_=inspection_candidates(grid,robot,.30,inspected=[look[:3]]+[(3.,3.,0.)]*8,**args)
    assert any(g[3]=='look' and g[2]==look[2] for g in later)


def test_long_wall_is_sampled_and_one_view_does_not_cover_it_all():
    cells = np.zeros((100,100),dtype=int)
    cells[:,10] = 100
    grid = Grid(cells,.1,(0.,0.,0.))
    goals,surfaces,_,available = inspection_candidates(grid,[3.,5.],.3)
    assert goals and all(g[0]>1.3 for g in goals)
    assert np.ptp([g[1] for g in goals])>6.
    observed = visible_surfaces(grid,surfaces,(2.2,5.,math.pi)) & available
    assert 0<observed.sum()<available.sum()


def test_box_corner_views_cover_adjacent_faces_and_skip_covered_box():
    cells = np.zeros((120,120),dtype=int)
    cells[50:70,50:70] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    robot = [1.5,3.]
    goals,surfaces,_,_ = inspection_candidates(grid,robot,.30,max_range=2.8,paired_box_views=True)
    corners = [goal[:3] for goal in goals if goal[3]=='corner']
    assert len(corners)==4
    safe,distances = grid.reachable(robot,.30)
    for pose in corners:
        row,col = grid.index(*pose[:2])
        assert safe[row,col] and np.isfinite(distances[row,col])
        observed = surfaces[visible_surfaces(grid,surfaces,pose,2.8)]
        assert len(observed)==2
        assert np.dot(observed[0,2:],observed[1,2:]) == pytest.approx(0.)
    assert not inspection_candidates(grid,robot,.30,inspected=corners,max_range=2.8,paired_box_views=True)[0]


def test_box_priority_requires_a_gap_in_observations_and_a_local_goal():
    cells = np.zeros((120,160),dtype=int)
    cells[10,:] = 100
    cells[60:80,90:110] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    pose = (3.,1.7,-math.pi/2)
    views = [(x,1.7,math.pi/2) for x in (2.5,2.6,2.7,2.8)]
    args = (grid,pose,.30,[],[],[])
    goal,diagnostic = plan_mission_goal(*args,views,local_radius=5.,standoff=2.,
                                       max_range=2.8,box_view_interval=4)
    assert diagnostic['box_view_priority']=='observation_gap'
    assert goal[3]=='inspect' and goal[0]==pytest.approx(5.)
    _,diagnostic = plan_mission_goal(*args,views,local_radius=2.,standoff=2.,
                                    max_range=2.8,box_view_interval=4)
    assert not diagnostic.get('box_view_priority')
    _,diagnostic = plan_mission_goal(*args,[*views,(5.,2.25,math.pi/2)],local_radius=5.,
                                    standoff=2.,max_range=2.8,box_view_interval=4)
    assert not diagnostic.get('box_view_priority')
    _,diagnostic = plan_mission_goal(grid,pose,.30,[],[(4.5,1.7)],[(3.325,3.5)],views,
                                    local_radius=2.2,standoff=2.,max_range=2.8,
                                    box_view_interval=4,avoid_box_backtracking=True)
    assert not diagnostic.get('box_view_priority')


def test_box_priority_checks_adjacent_face_while_still_at_box():
    cells = np.zeros((120,160),dtype=int)
    cells[10,:] = 100
    cells[60:80,90:110] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    pose = (5.,1.825,math.pi/2)
    goal,diagnostic = plan_mission_goal(grid,pose,.30,[],[],[],[pose],standoff=2.,
                                       max_range=2.8,box_view_interval=4)
    assert diagnostic['box_view_priority']=='nearby_face'
    assert goal[3]=='inspect' and goal[1]==pytest.approx(3.5)


def test_nearby_box_inspection_turns_toward_unseen_face_before_leaving():
    cells = np.zeros((120,160),dtype=int)
    cells[10,:] = 100
    cells[60:80,90:110] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    pose = (5.,1.825,0.)
    goal,diagnostic = plan_mission_goal(grid,pose,.30,[],[],[],standoff=2.,max_range=2.8,
                                       nearby_box_inspection=True)
    assert diagnostic['nearby_box_priority']=='look'
    assert goal[3]=='look' and goal[:2]==pose[:2]
    assert goal[2]==pytest.approx(math.pi/2,abs=.05)


def test_nearby_box_inspection_gives_walls_a_turn_after_two_box_views():
    cells = np.zeros((120,160),dtype=int)
    cells[10,:] = 100
    cells[60:80,90:110] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    views = [(5.,1.825,math.pi/2),(3.2,3.5,0.)]
    goal,diagnostic = plan_mission_goal(grid,views[-1],.30,[],[],[],views,standoff=2.,max_range=2.8,
                                       nearby_box_inspection=True)
    assert diagnostic['recent_box_views']==2
    assert diagnostic['nearby_box_priority']=='wall_or_frontier_turn'
    assert goal is not None


def test_inspection_looks_into_unknown_back_face_from_a_known_safe_goal():
    cells = np.zeros((100,100),dtype=int)
    cells[40:50,40:50] = 100
    cells[40:50,50:54] = -1
    grid = Grid(cells,.1,(0.,0.,0.))
    observed = [(3.,4.5,0.),(4.5,3.,math.pi/2),(4.5,6.,-math.pi/2)]
    goals,_,_,_ = inspection_candidates(grid,[4.5,6.],.3,observed)
    assert goals
    goal = goals[0]
    assert goal[0] > 5.5
    assert not grid.line_clear(goal[:2],[4.95,4.5])
    assert grid.line_clear(goal[:2],[4.95,4.5],allow_unknown=True)
    safe,distances = grid.reachable([4.5,6.],.3)
    row,col = grid.index(*goal[:2])
    assert safe[row,col] and np.isfinite(distances[row,col])
    cells[40:50,54] = 100
    assert not grid.line_clear(goal[:2],[4.95,4.5],allow_unknown=True)


def test_partial_box_uses_sensor_wall_orientation_in_rotated_map():
    cells = np.zeros((200,200),dtype=int)
    cells[:,0] = 100
    cells[50:71,50] = 100
    cells[70,50:71] = 100
    grid = Grid(cells,.05,(0.,0.,.6))
    goals,_,_,_ = inspection_candidates(grid,grid.world(60,30),.3)
    assert goals
    assert all(abs(math.sin(2*(g[2]-.6))) < .03 for g in goals if g[3]=='inspect')


def test_mapping_gain_stops_at_known_wall():
    cells = np.zeros((100,100),dtype=int)
    cells[[0,-1],:] = 100
    cells[:,[0,50,-1]] = 100
    cells[1:-1,51:-1] = -1
    grid = Grid(cells,.1,(0.,0.,0.))
    assert mapping_gain(grid,[3.,5.],cells>=65) == 0.
    cells[1:-1,50] = 0
    assert mapping_gain(grid,[3.,5.],cells>=65)>0.


def test_joint_planner_compares_frontiers_and_surfaces_without_box_focus():
    cells = np.zeros((100,100),dtype=int)
    cells[65:,:] = -1
    cells[:,0] = 100
    cells[30:40,30:40] = 100
    grid = Grid(cells,.1,(0.,0.,0.))
    goal,diagnostic = plan_mission_goal(grid,[4.,5.,math.pi/2],.3,[],[],[],mapping_weight=1.5,gain_cap=8.)
    assert goal is not None
    assert diagnostic['frontier_candidates']>0 and diagnostic['surface_candidates']>0
    assert diagnostic['expected_unknown_area_m2']>0
    safe,distances = grid.reachable([4.,5.],.3)
    r,c = grid.index(*goal[:2])
    assert safe[r,c] and np.isfinite(distances[r,c])


def test_overlapping_wall_samples_do_not_multiply_visual_reward():
    base = np.array([[0.,0.,1.,0.],[0.,.8,1.,0.],[0.,1.6,1.,0.]])
    duplicated = np.vstack([base,base+[.05,.05,0.,0.],base+[.1,.1,0.,0.]])
    unique = deduplicate_surfaces(duplicated)
    assert len(unique)==len(base)
    # Opposite sides of a thin wall are distinct viewing directions.
    assert len(deduplicate_surfaces(np.vstack([base,base*[1,1,-1,-1]])))==6


def test_turn_cost_includes_departure_and_arrival_not_only_final_heading():
    robot = [0.,0.,0.]
    forward = exploration_utility((1.,0.,0.,'inspect'),robot,1.,0.,1,[],.4,4.)
    behind = exploration_utility((-1.,0.,0.,'inspect'),robot,1.,0.,1,[],.4,4.)
    assert forward>behind


def test_compact_object_reward_does_not_boost_long_walls_or_unknown_space():
    cells = np.zeros((120,120),dtype=int)
    cells[:,3] = 100
    cells[40:60,40:60] = 100
    grid = Grid(cells,.05,(2.,-3.,.7))
    samples = np.array([(*grid.world(50,40),1.,0.),
                        (*grid.world(50,3),1.,0.),(*grid.world(90,90),1.,0.)])
    assert np.allclose(surface_weights(grid,samples,2.),[2.,1.,1.])
    assert np.allclose(surface_weights(grid,samples,1.),np.ones(3))


def test_coverage_route_keeps_rare_back_view_and_reduces_duplicate_stops():
    goals = [(1.,0.,0.,'inspect'),(1.2,0.,0.,'inspect'),
             (3.,0.,math.pi,'inspect'),(8.,0.,math.pi,'inspect')]
    visible = np.array([[1,1,0],[1,0,0],[0,0,1],[0,0,0]],dtype=bool)
    route,initial,cost = coverage_route(goals,visible,[0.,0.,0.],[1.,1.2,3.,8.],[0.,0.,0.,.6])
    assert set(route)=={0,2,3}
    assert visible[route].any(axis=0).all()
    assert cost<=initial+1e-8


def test_coverage_route_shortens_path_without_losing_any_view():
    goals = [(2.,0.,math.pi/2,'inspect'),(0.,3.,0.,'inspect'),
             (3.,3.,math.pi,'inspect'),(1.,4.,-math.pi/2,'inspect')]
    route,initial,cost = coverage_route(goals,np.eye(4,dtype=bool),[0.,0.,0.],[2.,3.,4.2,4.1],[0.]*4)
    assert len(route)==len(set(route))==4 and cost<=initial+1e-8


def test_route_planner_uses_only_connected_safe_goals():
    cells = np.zeros((100,100),dtype=int)
    cells[[0,-1],:] = 100
    cells[:,[0,-1]] = 100
    cells[30:45,35:50] = 100
    cells[80:,:] = -1
    grid = Grid(cells,.1,(0.,0.,0.))
    goal,diagnostic = plan_mission_goal(grid,[2.,3.,0.],.3,[],[],[],viewpoint_routing=True)
    safe,distances = grid.reachable([2.,3.],.3)
    r,c = grid.index(*goal[:2])
    assert safe[r,c] and np.isfinite(distances[r,c])
    assert diagnostic['route_viewpoints']>0
    assert diagnostic['route_cost']<=diagnostic['route_initial_cost']+1e-8


def test_route_rechecks_blocked_view_and_travels_to_saved_look_location():
    cells = np.zeros((100,100),dtype=int)
    cells[:,10] = 100
    cells[60,25] = 100
    grid = Grid(cells,.1,(0.,0.,0.))
    pending = [(2.55,6.05,math.pi,'inspect'),(2.55,4.05,math.pi,'look')]
    goal,diagnostic = plan_mission_goal(grid,[4.,4.,0.],.3,[],[],[],viewpoint_routing=True,
                                       route_commitment=4,pending_route=pending)
    assert goal==(2.55,4.05,math.pi,'inspect')
    assert diagnostic['route_reused'] and not diagnostic['route_tail']


def test_route_reconsiders_a_view_that_has_already_been_observed():
    cells = np.zeros((100,100),dtype=int)
    cells[[0,-1],:] = 100
    cells[:,[0,-1]] = 100
    cells[:,10] = 100
    grid = Grid(cells,.1,(0.,0.,0.))
    old = (2.55,4.05,math.pi,'inspect')
    goal,diagnostic = plan_mission_goal(grid,[4.,4.,0.],.3,[],[],[],[old[:3]],
        viewpoint_routing=True,route_commitment=4,pending_route=[old])
    assert goal is not None and goal!=old and not diagnostic.get('route_reused')


def test_near_surface_can_be_observed_by_turning_without_translation():
    cells = np.zeros((80,80),dtype=int)
    cells[:,10] = 100
    grid = Grid(cells,.1,(0.,0.,0.))
    candidates,_,_,_ = inspection_candidates(grid,[2.2,4.],.3)
    assert any(g[3]=='look' and np.allclose(g[:2],[2.2,4.]) for g in candidates)
    goal,diagnostic = plan_mission_goal(grid,[2.2,4.,math.pi-.1],.3,[],[],[],mapping_weight=0.)
    assert goal[3]=='look' and np.allclose(goal[:2],[2.2,4.])
    assert diagnostic['expected_unknown_area_m2']==0.


def test_configured_camera_range_changes_coverage_but_keeps_facing_constraint():
    grid = Grid(np.zeros((80,80),dtype=int),.1,(0.,0.,0.))
    surfaces = np.array([[4.,4.,-1.,0.]])
    assert not visible_surfaces(grid,surfaces,[1.5,4.,0.])[0]
    assert visible_surfaces(grid,surfaces,[1.5,4.,0.],2.8)[0]
    assert not visible_surfaces(grid,surfaces,[1.5,4.,math.pi],2.8)[0]
    bearing = math.atan2(2.4,1.4)
    assert not visible_surfaces(grid,surfaces,[2.6,1.6,bearing],2.8)[0]


def test_transit_coverage_has_shorter_range_than_stationary_coverage():
    cells = np.zeros((80,80),dtype=int)
    cells[:,10] = 100
    grid = Grid(cells,.1,(0.,0.,0.))
    pose = (3.5,4.,math.pi)
    _,_,stationary,_ = inspection_candidates(grid,pose[:2],.3,inspected=[pose],max_range=2.8)
    _,_,moving,_ = inspection_candidates(grid,pose[:2],.3,transit_views=[pose],max_range=2.8)
    assert stationary.any() and not moving.any()
    _,_,close,_ = inspection_candidates(grid,pose[:2],.3,transit_views=[(2.5,4.,math.pi)],max_range=2.8)
    assert close.any()


@pytest.mark.parametrize('seed',[23,665409544])
def test_two_wall_targets_are_hidden_separated_and_reachable(seed):
    template = load_scene('open_10x20')
    template['randomization']['wall_marker_count']=2
    scene = randomize_scene(template,seed)
    assert sum(t['attached_to'].startswith('wall_') for t in scene['targets'])==2
    for target in scene['targets']:
        assert target_hidden(scene,scene['robot_start_expected'],target)
    points = np.array([[t['x'],t['y']] for t in scene['targets']])
    assert min(np.linalg.norm(points[i]-points[j]) for i in range(3) for j in range(i))>.75


def test_occluded_world_hides_targets_but_has_reachable_observation_positions():
    scene = load_scene('occluded')
    grid = Grid(scene_grid(scene),.05,(-4.,-4.,0.))
    start = [-.35,0.]
    assert len(scene['partitions']) == 6 and len(scene['obstacles']) == 5
    for target in scene['targets']:
        point = [target['x']-.004*math.cos(target['yaw']),target['y']-.004*math.sin(target['yaw'])]
        assert not grid.line_clear(start,point), f"Target {target['id']} is visible from start"
        assert choose_goal(grid,start,.30,target=point) is not None, f"Target {target['id']} unreachable"


def test_open_room_dimensions_box_faces_and_reachable_marker_views():
    scene = randomize_scene(load_scene('open_10x20'),1)
    assert scene['room_size'] == [10.,20.]
    assert not scene['partitions']
    assert len(scene['obstacles']) == 6
    cells = scene_grid(scene)
    assert cells.shape == (400,200)
    grid = Grid(cells,.05,(-5.,-10.,0.))
    start = scene['robot_start_expected']
    _,distances = grid.reachable([start['x'],start['y']],.30)
    bodies = {body['name']:body for body in scene['obstacles']}
    assert sum(t['attached_to'].startswith('wall_') for t in scene['targets']) == 1
    for target in scene['targets']:
        normal = np.array([math.cos(target['yaw']),math.sin(target['yaw'])])
        position = np.array([target['x'],target['y']])
        if target['attached_to'] in bodies:
            body = bodies[target['attached_to']]
            half_depth = (abs(normal[0])*body['sx']+abs(normal[1])*body['sy'])/2
            assert np.dot(np.array([body['x'],body['y']])-position,normal) == pytest.approx(half_depth)
        viewpoint = position-normal
        row,col = grid.index(*viewpoint)
        assert np.isfinite(distances[row,col]), f"Target {target['id']} front face unreachable"
        assert grid.line_clear(viewpoint,position-normal*.004)


@pytest.mark.parametrize('seed',range(8))
def test_random_start_hides_all_marker_faces_without_trapping_robot(seed):
    scene = randomize_scene(load_scene('open_10x20'),seed)
    grid = Grid(scene_grid(scene),.05,(-5.,-10.,0.))
    spawn,start = scene['robot_spawn'],scene['robot_start_expected']
    for pose in (spawn,start):
        _,distances = grid.reachable([pose['x'],pose['y']],.30)
        assert np.isfinite(distances).any()
    assert len({t['attached_to'] for t in scene['targets']}) == 3
    for target in scene['targets']:
        inward = np.array([math.cos(target['yaw']),math.sin(target['yaw'])])
        face = np.array([target['x'],target['y']])
        for pose in (spawn,start):
            position = np.array([pose['x'],pose['y']])
            assert target_hidden(scene,pose,target,grid)
            assert not grid.line_clear(position,face-inward*.004)
        view = face-inward
        row,col = grid.index(*view)
        assert np.isfinite(distances[row,col])
        assert grid.line_clear(view,face-inward*.004)


def test_random_scene_seed_replays_and_changes_both_start_and_marker_layout():
    template = load_scene('open_10x20')
    a,b,c = randomize_scene(template,21),randomize_scene(template,21),randomize_scene(template,22)
    assert a == b
    assert a['robot_spawn'] != c['robot_spawn']
    assert a['targets'] != c['targets']
    assert 'robot_spawn' not in template


def test_map_quality_perfect_rotated_map_and_missing_half():
    scene = load_scene('open_10x20')
    truth = scene_grid(scene)
    angle = .7
    matrix = np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    translation = np.array([2.,3.])
    origin = matrix@[-5.,-10.]+translation
    grid = Grid(truth.copy(),.05,(*origin,angle))
    metrics,_ = evaluate_map(grid,scene,matrix,translation,[0.,0.])
    assert metrics['passed'] and metrics['correct_free_floor_fraction'] == 1.
    assert metrics['boundary_recall_015m'] == 1.
    grid.cells[:200,:] = -1
    metrics,_ = evaluate_map(grid,scene,matrix,translation,[0.,0.])
    assert not metrics['passed'] and .45<metrics['observed_floor_fraction']<.55


def test_demo_columns_are_occupied_but_painted_track_is_drivable():
    from demo_room import track_centerline
    scene = load_scene(config_path='resources/demo_simulation.yaml')
    assert scene['room_size']==[20.15,11.35]
    xmin,_,ymin,_ = scene_bounds(scene)
    grid = Grid(scene_grid(scene),.05,(xmin,ymin,0.))
    for body in scene['partitions']:
        r,c = grid.index(body['x'],body['y'])
        if grid.inside(r,c):
            assert grid.cells[r,c]==100
    path = track_centerline()
    assert np.allclose(path[0],path[-1])
    assert all(grid.cells[grid.index(*point)]==0 for point in path)
    # Neither painted road nor a tabletop is a solid wall at the robot's height.


@pytest.mark.parametrize('config', ['demo_simulation', 'demo_mixed_simulation', 'demo_boxes_walls'])
def test_demo_south_recess_is_open_and_included_in_map_truth(config):
    scene = load_scene(config_path=f'resources/{config}.yaml')
    xmin,_,ymin,_ = scene_bounds(scene)
    grid = Grid(scene_grid(scene),.05,(xmin,ymin,0.))
    assert grid.line_clear((2.,-5.4),(2.,-6.1))
    assert grid.cells[grid.index(7.,-5.9)]==100
    assert grid.cells[grid.index(2.,-6.25)]==100


def test_demo_table_capacity_spacing_and_parts_stay_inside_wood_floor():
    from demo_room import table_layout, furniture_parts
    scene = load_scene(config_path='resources/demo_simulation.yaml')
    tables = table_layout(scene)
    assert len(tables)==14
    assert [t['seats'] for t in tables if t['row']=='middle']==[3,5,3,5]
    assert len(furniture_parts(scene))==70  # Four legs and one top for each table.
    assert all('chair' not in p['name'] for p in furniture_parts(scene))
    for row in ('north','south'):
        selected = [t for t in tables if t['row']==row]
        assert len(selected)==5 and all(t['seats']==3 for t in selected)
        assert np.ptp(np.diff([t['x'] for t in selected]))<1e-8
    middle = [t for t in tables if t['row']=='middle']
    gaps = [b['x']-b['sx']/2-a['x']-a['sx']/2 for a,b in zip(middle,middle[1:])]
    assert gaps==pytest.approx([0.,2.93,0.])
    xmin,xmax,ymin,ymax = scene['furniture']['wood_bounds']
    for part in furniture_parts(scene):
        c,s = abs(math.cos(part['yaw'])),abs(math.sin(part['yaw']))
        hx,hy = (c*part['sx']+s*part['sy'])/2,(s*part['sx']+c*part['sy'])/2
        assert xmin<=part['x']-hx and part['x']+hx<=xmax
        assert ymin<=part['y']-hy and part['y']+hy<=ymax
    xmin,_,ymin,_ = scene_bounds(scene)
    grid = Grid(scene_grid(scene),.05,(xmin,ymin,0.))
    assert all(grid.cells[grid.index(t['x'],t['y'])]==0 for t in tables)


def test_optional_chairs_have_real_splayed_legs_casters_and_leave_seat_height_open(tmp_path):
    from demo_room import chair_layout, chair_parts, furniture_xml
    scene = load_scene(config_path='resources/demo_chairs.yaml')
    chairs,parts = chair_layout(scene),chair_parts(scene)
    assert len(chairs)==92 and len(parts)==920
    assert len({p['name'] for p in parts})==920
    from collections import Counter
    counts = Counter(c['table'] for c in chairs)
    assert counts['table_middle_2']==10 and counts['table_middle_4']==10
    assert all(v==6 for k,v in counts.items() if k not in ('table_middle_2','table_middle_4'))
    legs = [p for p in parts if '_leg_' in p['name']]
    assert len(legs)==368 and all(p['pitch']>0 for p in legs)
    casters = [p for p in parts if '_caster_' in p['name']]
    assert len(casters)==368
    xmin,_,ymin,_ = scene_bounds(scene)
    grid = Grid(scene_grid(scene),.05,(xmin,ymin,0.))
    assert all(grid.cells[grid.index(p['x'],p['y'])]==100 for p in legs+casters)
    assert all(grid.cells[grid.index(c['x'],c['y'])]==0 for c in chairs)
    import xml.etree.ElementTree as ET
    model = ET.fromstring(furniture_xml(scene))
    collisions = {c.attrib['name'] for c in model.findall('.//collision')}
    assert all(p['name'] in collisions for p in parts)
    merged = ET.fromstring(furniture_xml(scene,tmp_path))
    assert {c.attrib['name'] for c in merged.findall('.//collision')}==collisions
    assert len(merged.findall('.//visual'))==len({p['color'] for p in parts})+2
    ns = {'c':'http://www.collada.org/2005/11/COLLADASchema'}
    # Every box contributes twelve triangles, including inclined chair legs.
    meshes = [ET.parse(p) for p in tmp_path.glob('furniture_*.dae')]
    assert sum(int(t.attrib['count']) for mesh in meshes for t in mesh.findall('.//c:triangles',ns))==len(collisions)*12


def test_chair_variant_keeps_reachable_hidden_targets_and_original_unchanged():
    from demo_room import chair_layout
    original = load_scene(config_path='resources/demo_boxes_walls.yaml')
    assert chair_layout(original)==[]
    scene = randomize_scene(load_scene(config_path='resources/demo_chairs.yaml'),6102)
    xmin,_,ymin,_ = scene_bounds(scene)
    grid = Grid(scene_grid(scene),.05,(xmin,ymin,0.))
    start = scene['robot_start_expected']
    assert all(target_hidden(scene,start,t,grid) for t in scene['targets'])
    assert grid.cells[grid.index(start['x'],start['y'])]==0
    _,distances = grid.reachable([start['x'],start['y']],.25)
    assert np.isfinite(distances).sum()>10000
    for target in scene['targets']:
        point = [target['x']-math.cos(target['yaw']),target['y']-math.sin(target['yaw'])]
        assert np.isfinite(distances[grid.index(*point)])


def test_compact_furniture_preserves_capacity_and_touching_middle_pairs():
    from demo_room import table_layout,chair_layout
    scene = load_scene(config_path='resources/demo_chairs.yaml')
    scene['furniture'].update(column_spacing_scale=.8,row_spacing_scale=.85,
                              column_spacing_anchor=1.7375,row_spacing_anchor=-3.04)
    tables = table_layout(scene)
    south = [t for t in tables if t['row']=='south']
    assert np.diff([t['x'] for t in south])==pytest.approx([2.6925*.8]*4)
    assert south[3]['x']==pytest.approx(1.7375) and south[3]['y']==pytest.approx(-3.04)
    middle = [t for t in tables if t['row']=='middle']
    gaps = [b['x']-b['sx']/2-a['x']-a['sx']/2 for a,b in zip(middle,middle[1:])]
    assert gaps==pytest.approx([0.,2.93*.8,0.])
    assert len(chair_layout(scene))==92


def test_chair_jitter_is_repeatable_and_preserves_tables_and_capacity():
    from copy import deepcopy
    from demo_room import chair_layout,table_layout
    scene = load_scene(config_path='resources/demo_chairs.yaml')
    tables = table_layout(scene)
    scene['furniture']['table_leg_end_inset']=.04
    scene['furniture']['chairs']['placements']=[]
    scene['furniture']['chairs']['jitter']=dict(seed=6102,pullout_range=[.05,.15],
        lateral_max=.035,yaw_max=.14,respect_table_legs=True)
    before = deepcopy(scene)
    first=chair_layout(scene)
    assert first==chair_layout(scene) and len(first)==92
    assert scene==before
    assert table_layout(scene)==tables
    assert all(.05<=c['extra_pullout']<=.15 for c in first)
    assert all(abs(c['lateral_jitter'])<=.035+1e-9 for c in first)
    assert all(abs(c['yaw_jitter'])<=.14 for c in first)
    assert np.std([c['extra_pullout'] for c in first])>.02
    scene['furniture']['chairs']['jitter']['seed']=6103
    assert chair_layout(scene)!=first


@pytest.mark.parametrize('seed,column_side',[(6102,False),(7301,True)])
def test_parked_chairs_leave_a_perimeter_and_reachable_marker_faces(seed,column_side):
    from osp_project.demo_room import PARKED_CHAIR_LOOP, chair_layout
    from sim_world import clear_frontal_view

    template = load_scene(config_path='resources/demo_chairs.yaml')
    template['randomization'].update(parked_chairs=True,column_marker_probability=1.)
    scene = randomize_scene(template,seed)
    chairs = chair_layout(scene)
    assert len(chairs) == 92
    assert sum(chair.get('occupied',False) for chair in chairs) == 40
    assert all(chair['table'] is None for chair in chairs)
    assert all(chair['row'] == 1 for chair in chairs if chair['wall'] in ('east','west'))

    resolution = .05
    xmin,_,ymin,_ = scene_bounds(scene)
    cells = scene_grid(scene,resolution)
    grid = Grid(cells,resolution,(xmin,ymin,0.))
    clearance = ndimage.distance_transform_edt(np.pad(cells==0,1))[1:-1,1:-1]*resolution
    for a,b in zip(PARKED_CHAIR_LOOP,PARKED_CHAIR_LOOP[1:]):
        assert all(clearance[grid.index(*p)] >= .40 for p in np.linspace(a,b,400))
    labels,_ = ndimage.label(clearance >= .30)
    start = scene['robot_start_expected']
    component = labels[grid.index(start['x'],start['y'])]
    column, = [target for target in scene['targets'] if target['attached_to'].startswith('column_')]
    wall, = [target for target in scene['targets'] if target['attached_to'].startswith('wall_')]
    box, = [target for target in scene['targets']
            if target['attached_to'] in {obstacle['name'] for obstacle in scene['obstacles']}]
    assert (abs(math.cos(column['yaw'])) > .9) == column_side
    for target in (column,wall,box):
        assert clear_frontal_view(target,grid,labels,component)
        assert target_hidden(scene,start,target,grid)


def test_nochair_control_matches_calibrated_tables_without_changing_legacy_scene():
    from demo_room import table_layout,chair_layout,furniture_parts
    chairs = load_scene(config_path='resources/demo_chairs.yaml')
    control = load_scene(config_path='resources/demo_nochairs_control.yaml')
    legacy = load_scene(config_path='resources/demo_boxes_walls.yaml')
    assert table_layout(chairs)==table_layout(control)
    assert chair_layout(control)==[] and len(chair_layout(chairs))==92
    assert furniture_parts(control)==[p for p in furniture_parts(chairs) if p['name'].startswith('table_')]
    assert chairs['obstacles']==control['obstacles']
    assert table_layout(legacy)!=table_layout(control) and chair_layout(legacy)==[]


def test_all_free_map_is_not_complete_when_obstacle_boundaries_are_missing():
    scene = load_scene('open_10x20')
    grid = Grid(np.zeros((400,200),dtype=int),.05,(-5.,-10.,0.))
    metrics,_ = evaluate_map(grid,scene,np.eye(2),np.zeros(2),[0.,0.])
    assert metrics['correct_free_floor_fraction'] == 1.
    assert metrics['boundary_recall_015m'] == 0. and not metrics['passed']


def test_map_snapshot_orientation_and_manifest(tmp_path):
    grid = Grid(np.array([[0,100],[-1,20]]),.05,(1.,2.,.3))
    records = [dict(id=7,x=1.25,y=2.5,confirmed=True,approached=True),
               dict(id=8,x=2.,y=1.,confirmed=False,approached=False)]
    snapshot = save_snapshot(tmp_path,grid,records,dict(state='FINISHED'))
    pgm = (snapshot/'map.pgm').read_bytes()
    assert pgm.endswith(bytes([205,254,254,0]))
    metadata = yaml.safe_load((snapshot/'map.yaml').read_text())
    assert metadata['origin'] == [1.,2.,.3]
    assert metadata['image'] == 'map.pgm'
    with (snapshot/'markers.csv').open() as stream:
        assert list(csv.DictReader(stream)) == [dict(id='7',x='1.250000',y='2.500000')]
    manifest = json.loads((tmp_path/'latest.json').read_text())
    assert manifest['snapshot'] == snapshot.name
    assert manifest['map_saved'] and manifest['confirmed_count'] == 1


def test_task_artifact_check_accepts_partial_map_but_requires_saved_marker_coordinates(tmp_path):
    grid = Grid(np.array([[0,100],[-1,-1]]),.05,(1.,2.,.3))
    records = [dict(id=7,x=1.25,y=2.5,confirmed=True,approached=True)]
    status = dict(run_id='test',state='FINISHED',stop_confirmed=True,targets=records)
    snapshot = save_snapshot(tmp_path/'mission_results'/'test',grid,records,status)
    assert saved_result_evaluation(tmp_path,status)['passed']
    (snapshot/'markers.csv').write_text('id,x,y\n7,9.0,9.0\n')
    assert not saved_result_evaluation(tmp_path,status)['passed']
    (snapshot/'map.pgm').unlink()
    assert saved_result_evaluation(tmp_path,status)['reason']=='missing_map_or_markers'


@pytest.mark.parametrize('marker_id,size',[(7,80),(15,160),(32,240)])
def test_original_aruco_different_sizes(marker_id,size):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    marker = (cv2.aruco.generateImageMarker(dictionary,marker_id,size)
              if hasattr(cv2.aruco,'generateImageMarker') else cv2.aruco.drawMarker(dictionary,marker_id,size))
    image = np.full((400,400),255,dtype=np.uint8)
    image[30:30+size,40:40+size] = marker
    if hasattr(cv2.aruco,'ArucoDetector'):
        detector = cv2.aruco.ArucoDetector(dictionary,cv2.aruco.DetectorParameters())
        _,ids,_ = detector.detectMarkers(image)
    else:
        _,ids,_ = cv2.aruco.detectMarkers(image,dictionary)
    assert ids.flatten().tolist() == [marker_id]


def test_frontier_first_defers_wall_scans_until_unknown_area_is_explored():
    cells=np.zeros((100,100),dtype=int)
    cells[65:,:]=-1
    cells[:,0]=100
    cells[30:40,30:40]=100
    grid=Grid(cells,.1,(0.,0.,0.))
    goal,diag=plan_mission_goal(grid,[4.,5.,math.pi/2],.3,[],[],[],frontier_first=True)
    assert goal[3]=='frontier' and diag['exploration_phase']=='frontier'
    cells[65:,:]=0
    goal,diag=plan_mission_goal(grid,[4.,5.,math.pi/2],.3,[],[],[],frontier_first=True)
    assert goal is not None and diag['exploration_phase']=='surface_supplement'


def test_thin_table_leg_is_available_for_supplementary_observation():
    cells=np.zeros((100,100),dtype=int)
    cells[50:52,50:52]=100
    grid=Grid(cells,.05,(0.,0.,0.))
    goals,surfaces,_,available=inspection_candidates(grid,[1.5,2.5],.3,include_thin=True)
    assert goals and len(surfaces)>=4 and available.any()
    assert not inspection_candidates(grid,[1.5,2.5],.3)[0]


def test_opportunistic_box_view_interrupts_frontier_before_leaving_nearby_object():
    cells=np.zeros((120,160),dtype=int)
    cells[100:,:]=-1
    cells[10,:]=100
    cells[60:80,90:110]=100
    grid=Grid(cells,.05,(0.,0.,0.))
    pose=(5.,1.825,0.)
    goal,diag=plan_mission_goal(grid,pose,.30,[],[],[],frontier_first=True,
        opportunistic_box_range=2.5,standoff=1.2,max_range=1.8)
    assert diag['exploration_phase']=='nearby_object'
    assert diag['goal_distance_m']<=2.5
    assert goal[3] in ('look','inspect')


def test_demo_wall_targets_are_outside_trim_and_visible_from_reachable_view():
    scene=load_scene(config_path='resources/demo_boxes_walls.yaml')
    for seed,walls in [(4101,1),(4102,2),(4103,0),(5113,2)]:
        scene['randomization']['wall_marker_count']=walls
        sampled=randomize_scene(scene,seed)
        xmin,xmax,ymin,ymax=scene_bounds(sampled)
        grid=Grid(scene_grid(sampled),.05,(xmin,ymin,0.))
        for target in sampled['targets']:
            assert 'leg' not in target['attached_to']
            normal=np.array([math.cos(target['yaw']),math.sin(target['yaw'])])
            face=np.array([target['x'],target['y']])
            assert grid.line_clear(face-normal,face-normal*.04)
            if target['attached_to'].startswith('wall_'):
                tangent=np.array([-normal[1],normal[0]])
                assert all(grid.line_clear(face-normal,face-normal*.04+tangent*offset)
                           for offset in (-target['size']*.65,0.,target['size']*.65))
                assert xmin+.074<=target['x']<=xmax-.074
                assert ymin+.074<=target['y']<=ymax-.074


@pytest.mark.parametrize('seed,side',[(2,True),(3,False)])
def test_demo_randomizes_hidden_column_markers_on_front_and_side(seed,side):
    template = load_scene(config_path='resources/demo_boxes_walls.yaml')
    scene = randomize_scene(template,seed)
    assert randomize_scene(template,seed) == scene
    columns = [t for t in scene['targets'] if t['attached_to'].startswith('column_')]
    assert len(scene['targets']) == 3 and len(columns) == 1
    target = columns[0]
    inward = np.array([math.cos(target['yaw']),math.sin(target['yaw'])])
    assert bool(abs(inward[0]) > .9) == side
    face = np.array([target['x'],target['y']])
    tangent = np.array([-inward[1],inward[0]])
    view = face-inward
    xmin,_,ymin,_ = scene_bounds(scene)
    grid = Grid(scene_grid(scene),.05,(xmin,ymin,0.))
    start = scene['robot_start_expected']
    _,distances = grid.reachable((start['x'],start['y']),.30)
    assert np.isfinite(distances[grid.index(*view)])
    for name in ('robot_spawn','robot_start_expected'):
        assert target_hidden(scene,scene[name],target,grid)
    for offset in (-target['size']*.65,0.,target['size']*.65):
        assert grid.line_clear(view,face-inward*.04+tangent*offset)
    camera = dict(x=view[0],y=view[1],yaw=target['yaw'])
    assert not target_hidden(scene,camera,target,grid)
    camera['yaw'] += math.pi
    assert target_hidden(scene,camera,target,grid)


@pytest.mark.parametrize('seed',[6102,7102])
def test_demo_randomizes_table_leg_marker_with_a_narrow_paper_margin(seed):
    from osp_project.demo_room import furniture_parts, table_layout
    from experiments import clear_scene_segment
    from sim_world import paper_half_width

    template = load_scene(config_path='resources/demo_nochairs_control.yaml')
    template['randomization'].update(table_leg_marker_probability=1.,
                                     table_leg_marker_size=.10,table_leg_marker_margin=.005)
    scene = randomize_scene(template,seed)
    assert randomize_scene(template,seed) == scene
    marker, = [t for t in scene['targets'] if t['attached_to'].startswith('table_')]
    assert len(scene['targets']) == 3
    assert sum(t['attached_to'].startswith('wall_') for t in scene['targets']) == 1
    assert sum(t['attached_to'] in {o['name'] for o in scene['obstacles']} for t in scene['targets']) == 1
    assert marker['size'] == .10 and marker['paper_margin'] == .005
    assert 2*paper_half_width(marker) == pytest.approx(.11)

    leg, = [p for p in furniture_parts(scene) if p['name'] == marker['attached_to']]
    table, = [t for t in table_layout(scene) if t['name'] == leg['name'].rsplit('_leg_',1)[0]]
    inward = np.array([math.cos(marker['yaw']),math.sin(marker['yaw'])])
    face = np.array([marker['x'],marker['y']])
    assert np.allclose(face,np.array([leg['x'],leg['y']])-inward*leg['sx']/2)
    assert np.dot(face-[table['x'],table['y']],inward) < 0
    view = face-inward*.8
    xmin,_,ymin,_ = scene_bounds(scene)
    grid = Grid(scene_grid(scene),.05,(xmin,ymin,0.))
    for name in ('robot_spawn','robot_start_expected'):
        assert target_hidden(scene,scene[name],marker,grid)
    start = scene['robot_start_expected']
    _,distances = grid.reachable((start['x'],start['y']),.30)
    assert np.isfinite(distances[grid.index(*view)])
    assert not target_hidden(scene,dict(x=view[0],y=view[1],yaw=marker['yaw']),marker,grid)
    other_legs = [p for p in furniture_parts(scene) if '_leg_' in p['name'] and p['name'] != leg['name']]
    tangent = np.array([-inward[1],inward[0]])
    half_paper = paper_half_width(marker)
    for offset in (-half_paper,0.,half_paper):
        assert clear_scene_segment(dict(obstacles=other_legs,partitions=[]),view,face+tangent*offset)


@pytest.mark.parametrize('direction,normal',[('north',[0,1]),('east',[1,0]),
                                              ('south',[0,-1]),('west',[-1,0])])
def test_demo_randomizes_marker_margins_on_requested_table_leg_face(direction,normal):
    template = load_scene(config_path='resources/demo_nochairs_control.yaml')
    template['randomization'].update(table_leg_marker_probability=1.,
                                     table_leg_marker_faces=[direction],
                                     marker_paper_margin_range=[.002,.010])
    scene = randomize_scene(template,6102)
    assert randomize_scene(template,6102) == scene
    marker, = [t for t in scene['targets'] if t['attached_to'].startswith('table_')]
    assert np.allclose(-np.array([math.cos(marker['yaw']),math.sin(marker['yaw'])]),normal)
    margins = [t['paper_margin'] for t in scene['targets']]
    assert all(.002 <= margin <= .010 for margin in margins)
    assert len(set(margins)) == 3
    assert all(target_hidden(scene,scene['robot_start_expected'],t) for t in scene['targets'])


def test_demo_applies_configured_paper_margin_to_column_markers():
    template = load_scene(config_path='resources/demo_nochairs_control.yaml')
    template['randomization'].update(column_marker_probability=1.,marker_paper_margin_range=[.007,.007])
    scene = randomize_scene(template,6102)
    assert any(t['attached_to'].startswith('column_') for t in scene['targets'])
    assert all(t['paper_margin'] == .007 for t in scene['targets'])


def test_observed_surface_endpoint_tolerance_stays_on_visible_side():
    cells=np.zeros((60,60),dtype=int)
    cells[:,30:34]=100
    grid=Grid(cells,.1,(0.,0.,0.))
    target=[3.15,3.]
    assert choose_goal(grid,[1.,3.],.3,target=target) is None
    goal=choose_goal(grid,[1.,3.],.3,target=target,seen_from=[1.,3.])
    assert goal is not None and goal[0]<3.0
    cells[:,20]=100
    assert choose_goal(grid,[1.,3.],.3,target=target,seen_from=[1.,3.]) is None


def test_registry_retains_observer_for_metric_target_approach():
    registry=TargetRegistry(min_hits=3)
    for stamp in (1.,2.,3.):
        registry.add(7,[3.15,3.,0.],stamp,[1.,3.,0.])
    record=registry.records()[0]
    assert record['confirmed'] and record['seen_from']==[1.,3.]
    assert not record['approached']


def test_object_completion_reaches_distant_unseen_faces_after_frontiers_end():
    cells=np.zeros((160,240),dtype=int)
    cells[80:92,160:172]=100
    grid=Grid(cells,.05,(0.,0.,0.))
    pose=(2.,4.3,0.)
    _,ordinary=plan_mission_goal(grid,pose,.3,[],[],[],frontier_first=True,
        opportunistic_box_range=3.,standoff=1.2,max_range=1.8)
    goal,complete=plan_mission_goal(grid,pose,.3,[],[],[],frontier_first=True,
        opportunistic_box_range=3.,object_completion_range=12.,standoff=1.2,max_range=1.8)
    assert ordinary['exploration_phase']=='surface_supplement'
    assert complete['exploration_phase']=='nearby_object'
    assert 3.<complete['goal_distance_m']<=12. and goal is not None


def test_identified_box_loses_priority_to_unidentified_box_without_hiding_its_faces():
    cells=np.zeros((120,160),dtype=int)
    cells[54:66,44:56]=100
    cells[54:66,94:106]=100
    grid=Grid(cells,.05,(0.,0.,0.))
    records=[dict(id=7,x=2.5,y=2.7,confirmed=True,approached=True)]
    goal,_=plan_mission_goal(grid,[3.4,1.5,math.pi/2],.3,records,[],[],
        standoff=1.2,max_range=2.4,paired_box_views=True,nearby_box_inspection=True,
        confirmed_box_discount=.1)
    assert goal is not None
    bearing=math.atan2(3.-goal[1],5.-goal[0])
    assert abs(math.atan2(math.sin(goal[2]-bearing),math.cos(goal[2]-bearing)))<.3
    from core import confirmed_box_weights
    surfaces=np.array([[0.,0.,1.,0.],[.6,0.,-1.,0.],[3.,0.,1.,0.],[3.,1.,1.,0.]])
    groups=[np.array([True,True,False,False]),np.array([False,False,True,True])]
    available=np.array([True,True,True,True])
    weights=confirmed_box_weights(surfaces,groups,available,
        [dict(x=0.,y=0.,confirmed=True),dict(x=3.,y=0.,confirmed=True)],.1)
    assert np.allclose(weights,[.1,.1,1.,1.])  # Same-wall neighbor remains worth observing.
    assert np.all(weights>0)  # A second marker on an identified box is not excluded.


def test_close_transit_does_not_retire_a_face_that_can_crop_large_markers():
    cells=np.zeros((120,120),dtype=int)
    cells[54:66,44:56]=100
    grid=Grid(cells,.05,(0.,0.,0.))
    goals,surfaces,covered,available=inspection_candidates(grid,[2.5,1.5],.3,
        inspected=[(2.5,2.25,math.pi/2)],standoff=1.2,max_range=2.4)
    assert goals and available.any() and not covered.any()


def test_frame_evidence_does_not_credit_new_map_faces_or_opposite_side():
    from core import observed_surface_mask,camera_surface_evidence
    cells=np.zeros((120,120),dtype=int)
    cells[54:66,44:56]=100
    grid=Grid(cells,.05,(0.,0.,0.))
    pose=(2.5,1.5,math.pi/2)
    seen=camera_surface_evidence(grid,[pose]*3,2.4)
    assert len(seen)>0
    goals,surfaces,covered,available=inspection_candidates(grid,pose[:2],.3,
        inspected=[(2.5,1.5,None)],observed_surfaces=seen,max_range=2.4)
    assert goals and np.any(available & ~covered)
    assert not observed_surface_mask(np.array([[2.5,2.7,0.,1.],[4.,4.,0.,-1.]]),seen).any()
    assert not camera_surface_evidence(grid,[pose,pose,(2.5,1.5,-math.pi/2)],2.4).size


def test_surface_patch_rejects_unknown_space_and_partial_leg_occlusion():
    from core import visible_surface_patches
    cells=np.zeros((100,100),dtype=int)
    grid=Grid(cells,.05,(0.,0.,0.))
    surface=np.array([[3.,2.,-1.,0.]])
    pose=(1.5,2.,0.)
    assert visible_surface_patches(grid,surface,pose,2.4)[0]
    cells[41,50]=100  # One edge ray is blocked while the center remains clear.
    assert visible_surfaces(grid,surface,pose,2.4)[0]
    assert not visible_surface_patches(grid,surface,pose,2.4)[0]
    cells[41,50]=0
    cells[40,50]=-1
    assert not visible_surface_patches(grid,surface,pose,2.4)[0]


def test_recently_observed_box_keeps_unseen_reachable_faces_in_priority():
    from core import camera_surface_evidence,surface_samples
    cells=np.zeros((160,160),dtype=int)
    cells[[0,-1],:]=100;cells[:,[0,-1]]=100;cells[70:82,70:82]=100
    grid=Grid(cells,.05,(0.,0.,0.));robot=np.array([3.775,2.3,math.pi/2])
    seen=camera_surface_evidence(grid,[robot]*3,2.4)
    goal,diagnostic=plan_mission_goal(grid,robot,.3,[],[],[],inspected=[robot],
        max_range=2.4,paired_box_views=True,nearby_box_inspection=True,
        observed_surfaces=seen,complete_nearby_object=True)
    assert goal and diagnostic.get('object_completion_priority')
    _,done=plan_mission_goal(grid,robot,.3,[],[],[],inspected=[robot],
        max_range=2.4,paired_box_views=True,nearby_box_inspection=True,
        observed_surfaces=surface_samples(grid),complete_nearby_object=True)
    assert not done.get('object_completion_priority')


def test_observed_wall_interval_survives_sample_shift_without_covering_empty_space():
    from core import camera_surface_evidence,surface_samples,visible_surface_patches,observed_surface_mask
    cells=np.zeros((120,120),dtype=int);cells[20:100,60]=100
    grid=Grid(cells,.05,(0.,0.,0.));pose=(1.6,3.,0.)
    samples=surface_samples(grid)
    visible=samples[visible_surface_patches(grid,samples,pose,2.4)]
    assert len(visible)
    center=min(visible,key=lambda s:abs(s[1]-3.))
    shifted=center.copy();shifted[1]+=.3
    seen=camera_surface_evidence(grid,[pose]*3,2.4)
    assert observed_surface_mask(np.array([shifted]),seen)[0]
    # No actual occupied surface exists beyond the end of this mapped wall.
    assert not np.any((seen[:,1]<.8)|(seen[:,1]>5.2))


def test_known_map_local_wall_views_do_not_starve_distant_unseen_object():
    cells=np.zeros((200,300),dtype=int)
    cells[[0,-1],:]=100;cells[:,[0,-1]]=100;cells[34:46,174:186]=100
    grid=Grid(cells,.05,(0.,0.,0.));robot=np.array([1.5,2.,0.])
    kwargs=dict(local_radius=3.,max_range=2.4,paired_box_views=True,
                nearby_box_inspection=True,observed_surfaces=[])
    _,local=plan_mission_goal(grid,robot,.3,[],[],[],**kwargs)
    assert not local.get('global_object_revisit')
    goal,global_plan=plan_mission_goal(grid,robot,.3,[],[],[],**kwargs,global_object_revisit=True)
    assert goal and global_plan.get('global_object_revisit')
    assert global_plan['goal_distance_m']>3.


def test_measured_target_approach_keeps_proven_ray_and_allows_nearby_view_retry():
    cells=np.zeros((100,100),dtype=int)
    cells[:,60:]=100
    grid=Grid(cells,.1,(0.,0.,0.))
    robot=np.array([3.5,5.])
    target=np.array([5.95,5.])
    first=choose_goal(grid,robot,.3,target=target,seen_from=robot)
    assert first is not None
    delta=np.asarray(first[:2])-target
    assert 1.4<np.linalg.norm(delta)<=1.6
    assert np.dot(delta/np.linalg.norm(delta),(robot-target)/np.linalg.norm(robot-target))>.9
    alternate=choose_goal(grid,robot,.3,target=target,seen_from=robot,view_blocked=[first[:2]])
    assert alternate is not None
    assert .3<np.linalg.norm(np.asarray(alternate[:2])-first[:2])<.65

def test_overdue_face_gets_turn_without_any_completed_face():
    from core import schedule_face_revisit
    faces=np.array([[8.,0.,-1.,0.],[1.,0.,-1.,0.]])
    covered=np.array([False,False]); available=np.array([True,True])
    far=(.1,(6.,0.,0.,'inspect'),0.,1.,6.,np.array([True,False]))
    near=(1.,(1.,0.,0.,'inspect'),0.,1.,1.,np.array([False,True]))
    # The far face has been pending longer; the near face becomes eligible later.
    _,state,_=schedule_face_revisit(faces,covered,[True,False],[far],far,None,0.,600.)
    original=json.loads(json.dumps(state))
    for now in (30.,60.,100.):
        chosen,state,diag=schedule_face_revisit(faces,covered,available,[near,far],near,state,now,600.-now)
    assert chosen is far and diag['selected_id']==0
    assert original['faces'][0]['age']==0 # caller snapshots were not mutated
    assert not covered.any()


def test_face_evidence_not_goal_arrival_controls_completion_and_cooldown():
    from core import schedule_face_revisit
    faces=np.array([[2.,0.,-1.,0.]])
    ranked=[(1.,(1.,0.,0.,'inspect'),0.,1.,1.,np.array([True]))]
    _,state,_=schedule_face_revisit(faces,[False],[True],ranked,ranked[0],None,0.,600.,10.,1)
    _,state,d=schedule_face_revisit(faces,[False],[True],ranked,ranked[0],state,11.,589.,10.,1)
    assert d['selected_id']==0
    _,state,d=schedule_face_revisit(faces,[False],[True],ranked,ranked[0],state,20.,580.,10.,1)
    assert d['faces'][0]['reason']=='cooldown' and state['faces'][0]['age']==20.
    _,state,d=schedule_face_revisit(faces,[True],[True],ranked,ranked[0],state,21.,579.,10.,1)
    assert d['faces'][0]['reason']=='observed' and state['faces'][0]['age']==0.


def test_face_wait_pauses_when_unavailable_and_does_not_age_backwards():
    from core import schedule_face_revisit
    face=np.array([[2.,0.,-1.,0.]])
    _,state,_=schedule_face_revisit(face,[False],[True],[],None,None,0.,600.)
    _,state,_=schedule_face_revisit(face,[False],[False],[],None,state,20.,580.)
    _,state,_=schedule_face_revisit(face,[False],[True],[],None,state,60.,540.)
    assert state['faces'][0]['age']==0.
    _,state,_=schedule_face_revisit(face,[False],[True],[],None,state,70.,530.)
    assert state['faces'][0]['age']==10.
    _,state,_=schedule_face_revisit(face,[False],[True],[],None,state,69.,531.)
    assert state['faces'][0]['age']==10.


def test_face_matching_keeps_neighbours_and_opposite_normals_separate():
    from core import schedule_face_revisit
    faces=np.array([[2.,0.,-1.,0.],[2.,.3,-1.,0.],[2.,0.,1.,0.]])
    _,state,_=schedule_face_revisit(faces,[False]*3,[True]*3,[],None,None,0.,600.)
    shifted=faces.copy();shifted[:,:2]+=.02
    _,state,_=schedule_face_revisit(shifted,[False]*3,[True]*3,[],None,state,20.,580.)
    assert [t['id'] for t in state['faces']]==[0,1,2]
    assert all(t['age']==20. for t in state['faces'])
    new=np.array([[2.,0.,0.,1.]])
    _,state,_=schedule_face_revisit(new,[False],[True],[],None,state,30.,570.)
    assert state['faces'][0]['id']==3 and state['faces'][0]['age']==0.


def test_overdue_face_respects_remaining_time_and_missing_safe_candidate():
    from core import schedule_face_revisit
    face=np.array([[2.,0.,-1.,0.]])
    ranked=[(1.,(1.,0.,0.,'inspect'),0.,1.,5.,np.array([True]))]
    _,state,_=schedule_face_revisit(face,[False],[True],ranked,ranked[0],None,0.,600.,10.,1)
    _,state,d=schedule_face_revisit(face,[False],[True],ranked,ranked[0],state,20.,50.,10.,1)
    assert d['selected_id'] is None and d['faces'][0]['reason']=='time_budget'
    _,_,d=schedule_face_revisit(face,[False],[True],[],None,state,30.,500.,10.,1)
    assert d['faces'][0]['reason']=='no_candidate_or_blocked'


def test_overdue_attempts_are_bounded_and_yield_to_normal_goals():
    from core import schedule_face_revisit
    face=np.array([[2.,0.,-1.,0.]])
    ranked=[(1.,(1.,0.,0.,'inspect'),0.,1.,1.,np.array([True]))]
    _,s,_=schedule_face_revisit(face,[False],[True],ranked,ranked[0],None,0.,600.,10.,1)
    for now in (11.,20.,51.,60.):
        _,s,d=schedule_face_revisit(face,[False],[True],ranked,ranked[0],s,now,600.-now,10.,1)
    assert s['faces'][0]['cooldown']==180. and s['faces'][0]['attempts']==0
    assert d['selected_id'] is None

def test_cost_aware_revisit_avoids_long_low_utility_detours_but_preserves_aging():
    from core import schedule_face_revisit
    faces=np.array([[8.,0.,-1.,0.],[1.,0.,-1.,0.]])
    far=(.2,(6.,0.,0.,'inspect'),0.,1.,6.,np.array([True,False]))
    near=(1.,(1.,0.,0.,'inspect'),0.,1.,1.,np.array([False,True]))
    _,state,_=schedule_face_revisit(faces,[False]*2,[True]*2,[far,near],near,None,0.,600.)
    state['normal_choices']=3
    state['faces'][0]['age']=150.;state['faces'][1]['age']=100.
    chosen,_,_=schedule_face_revisit(faces,[False]*2,[True]*2,[far,near],near,state,1.,599.,cost_aware=True)
    assert chosen is near
    chosen,_,_=schedule_face_revisit(faces,[False]*2,[True]*2,[far,near],near,state,1.,599.,cost_aware=False)
    assert chosen is far
    state['faces'][0]['age']=550.
    chosen,_,_=schedule_face_revisit(faces,[False]*2,[True]*2,[far,near],near,state,1.,599.,cost_aware=True)
    assert chosen is far

def test_object_commitment_starts_with_zero_covered_faces_and_overrides_other_object():
    from core import continue_object_faces
    s=np.array([[0.,1.,0.,1.],[1.,0.,1.,0.],[0.,-1.,0.,-1.],[-1.,0.,-1.,0.]])
    groups=[np.ones(4,dtype=bool)]; covered=np.zeros(4,dtype=bool); available=np.ones(4,dtype=bool)
    a=(1.,(0.,2.,-math.pi/2,'inspect'),0.,1.,1.,np.array([True,False,False,False]))
    b=(.5,(2.,0.,math.pi,'inspect'),0.,1.,2.,np.array([False,True,False,False]))
    other=(10.,(8.,8.,0.,'inspect'),0.,1.,3.,np.zeros(4,dtype=bool))
    _,state,d=continue_object_faces(s,groups,covered,available,[a,b],a,None,0.)
    assert d['started'] and not covered.any()
    chosen,state,d=continue_object_faces(s,groups,covered,available,[a,b,other],other,state,10.)
    assert chosen is b and d['active'] and state['steps']==2
    chosen,_,d=continue_object_faces(s,groups,covered,available,[a,b,other],other,state,20.)
    assert chosen is other and not d['active'] # no untried safe face, do not loop


def test_object_commitment_expires_and_does_not_invent_reachability():
    from core import continue_object_faces
    s=np.array([[0.,1.,0.,1.],[1.,0.,1.,0.]])
    groups=[np.ones(2,dtype=bool)]
    a=(1.,(0.,2.,0.,'inspect'),0.,1.,1.,np.array([True,False]))
    b=(.5,(2.,0.,0.,'inspect'),0.,1.,2.,np.array([False,True]))
    _,state,_=continue_object_faces(s,groups,[False]*2,np.ones(2,dtype=bool),[a,b],a,None,0.)
    chosen,_,d=continue_object_faces(s,groups,[False]*2,np.ones(2,dtype=bool),[a,b],a,state,46.)
    assert chosen is a and not d['active']
    chosen,_,d=continue_object_faces(s,groups,[False]*2,np.array([True,False]),[a],a,state,10.)
    assert chosen is a and not d['active']


def test_object_commitment_does_not_treat_parallel_wall_samples_as_object():
    from core import continue_object_faces
    s=np.array([[0.,1.,0.,1.],[1.,1.,0.,1.]])
    a=(1.,(0.,2.,0.,'inspect'),0.,1.,1.,np.array([True,False]))
    _,state,d=continue_object_faces(s,[np.ones(2,dtype=bool)],[False]*2,np.ones(2,dtype=bool),[a],a,None,0.)
    assert not state and not d.get('started')

def test_object_commitment_yields_after_two_additional_views_or_insufficient_time():
    from core import continue_object_faces
    s=np.array([[0.,1.,0.,1.],[1.,0.,1.,0.],[0.,-1.,0.,-1.],[-1.,0.,-1.,0.]])
    groups=[np.ones(4,dtype=bool)]; c=np.zeros(4,dtype=bool); a=np.ones(4,dtype=bool)
    options=[(4.-i,(float(i),2.,0.,'inspect'),0.,1.,1.,np.arange(4)==i) for i in range(4)]
    _,state,_=continue_object_faces(s,groups,c,a,options,options[0],None,0.)
    for now in (10.,20.):
        _,state,diag=continue_object_faces(s,groups,c,a,options,options[0],state,now)
        assert diag['active']
    selected,state,diag=continue_object_faces(s,groups,c,a,options,options[0],state,30.)
    assert selected is options[0] and not state and not diag['active']
    _,state,_=continue_object_faces(s,groups,c,a,options,options[0],None,0.)
    _,state,diag=continue_object_faces(s,groups,c,a,options,options[0],state,10.,remaining=25.)
    assert not state and not diag['active']

def test_region_sweep_leaves_local_region_for_unserviced_region():
    from core import plan_region_sweep
    faces=np.array([[1.,1.,1.,0.],[9.,1.,1.,0.]])
    near=(10.,(1.,2.,0.,'inspect'),0.,1.,1.,np.array([True,False]))
    far=(.1,(8.,2.,0.,'inspect'),0.,1.,8.,np.array([False,True]))
    first,s,d=plan_region_sweep(faces,[],[near,far],None,0.,600.)
    assert first is near
    chosen,s,d=plan_region_sweep(faces,[],[near,far],s,31.,569.)
    assert chosen is far and d['active_region']=='2,0'
    assert s['regions']['0,0']['visits']==1


def test_region_object_budget_persists_across_region_changes_and_map_jitter():
    from core import plan_region_sweep
    faces=np.array([[1.,1.,1.,0.],[1.,2.,0.,1.]])
    groups=[np.ones(2,dtype=bool)]
    state=None
    for i in range(3):
        goal=(float(i),3.,float(i),'inspect')
        ranked=[(1.,goal,0.,1.,1.,np.array([True,False]))]
        chosen,state,_=plan_region_sweep(faces+i*.01,groups,ranked,state,i*10.,600.-i*10.)
        assert chosen is not None
    ranked=[(1.,(5.,3.,3.,'inspect'),0.,1.,1.,np.array([True,False]))]
    chosen,state,d=plan_region_sweep(faces,groups,ranked,state,35.,565.)
    assert chosen is None and d['rejected']['object_cooldown']==1
    chosen,_,_=plan_region_sweep(faces,groups,ranked,state,151.,449.)
    assert chosen is not None


def test_region_sweep_does_not_mark_attempts_as_camera_observations():
    from core import plan_region_sweep
    s=np.array([[1.,1.,1.,0.]])
    ranked=[(1.,(1.,2.,0.,'inspect'),0.,1.,1.,np.array([True]))]
    _,state,_=plan_region_sweep(s,[],ranked,None,0.,600.)
    copy_state=json.loads(json.dumps(state))
    chosen,_,diag=plan_region_sweep(s,[],ranked,state,10.,590.)
    assert chosen is None and diag['rejected']['view_cooldown']==1
    assert state==copy_state
    chosen,_,_=plan_region_sweep(s,[],ranked,state,100.,500.)
    assert chosen is not None # unfinished observations remain retryable


def test_region_sweep_limits_stay_and_respects_time_budget():
    from core import plan_region_sweep
    faces=np.array([[1.,1.,1.,0.],[9.,1.,1.,0.]])
    s=None
    for i in range(2):
        near=(10.,(1.+i,2.,float(i),'inspect'),0.,1.,1.,np.array([True,False]))
        far=(.1,(8.,2.,0.,'inspect'),0.,1.,8.,np.array([False,True]))
        chosen,s,_=plan_region_sweep(faces,[],[near,far],s,i*5.,600.)
        assert chosen is near
    third=(10.,(3.,2.,2.,'inspect'),0.,1.,1.,np.array([True,False]))
    chosen,_,_=plan_region_sweep(faces,[],[third,far],s,10.,590.)
    assert chosen is far
    chosen,_,d=plan_region_sweep(faces,[],[far],None,580.,20.)
    assert chosen is None and d['rejected']['time_budget']==1


def test_region_object_priority_stays_inside_selected_region_and_preserves_quota():
    from core import plan_region_sweep
    faces=np.array([[1.,1.,1.,0.],[2.,1.,0.,1.],[9.,1.,1.,0.]])
    wall=(10.,(1.,2.,0.,'inspect'),0.,10.,1.,np.array([True,False,False]))
    box=(.1,(2.,2.,0.,'inspect'),0.,1.,2.,np.array([False,True,False]))
    far=(100.,(8.,2.,0.,'inspect'),0.,1.,8.,np.array([False,False,True]))
    priority=np.array([False,True,True])
    selected,state,diag=plan_region_sweep(faces,[],[wall,box,far],None,0.,600.,priority_surfaces=priority)
    assert selected is box and diag['object_priority'] and diag['active_region']=='0,0'
    selected,state,diag=plan_region_sweep(faces,[],[wall,box,far],state,5.,595.,priority_surfaces=priority)
    assert selected is wall and not diag['object_priority'] # repeated box view is still blocked
    selected,_,diag=plan_region_sweep(faces,[],[wall,box,far],state,10.,590.,priority_surfaces=priority)
    assert selected is far and diag['active_region']=='2,0'
    selected,_,diag=plan_region_sweep(faces,[],[wall,box],None,0.,600.,priority_surfaces=np.zeros(3,dtype=bool))
    assert selected is wall and not diag['object_priority'] # confirmed objects do not get priority


def test_region_refresh_new_reachable_side_but_not_existing_side_or_map_jitter():
    from core import plan_region_sweep
    faces=np.array([[1.,1.,1.,0.],[1.,2.,0.,1.],[9.,1.,1.,0.]])
    groups=[np.array([True,True,False])];priority=np.array([True,True,False])
    first=(1.,(2.,1.,0.,'inspect'),0.,1.,1.,np.array([True,False,False]))
    new=(1.,(1.,3.,1.,'inspect'),0.,1.,2.,np.array([False,True,False]))
    far=(5.,(8.,1.,0.,'inspect'),0.,1.,4.,np.array([False,False,True]))
    _,state,_=plan_region_sweep(faces,groups,[first],None,0.,600.,priority_surfaces=priority,refresh_faces=True)
    state['regions']['0,0']['visits']=3;state['active']='elsewhere'
    chosen,state,diag=plan_region_sweep(faces,groups,[new,far],state,40.,560.,priority_surfaces=priority,refresh_faces=True)
    assert chosen is new and diag['refreshed_regions']==['0,0']
    assert state['regions']['0,0']['visits']==1
    state['active']='elsewhere'
    jittered=faces.copy();jittered[:,:2]+=.02
    chosen,_,diag=plan_region_sweep(jittered,groups,[new,far],state,150.,450.,priority_surfaces=priority,refresh_faces=True)
    assert chosen is far and not diag['refreshed_regions']


def test_region_refresh_does_not_reactivate_confirmed_object():
    from core import plan_region_sweep
    faces=np.array([[1.,1.,1.,0.],[1.,2.,0.,1.]])
    goal=(1.,(2.,1.,0.,'inspect'),0.,1.,1.,np.array([True,False]))
    _,_,diag=plan_region_sweep(faces,[np.ones(2,dtype=bool)],[goal],None,0.,600.,
                             priority_surfaces=np.zeros(2,dtype=bool),refresh_faces=True)
    assert not diag['refreshed_regions']


def test_region_face_budget_allows_untried_fourth_side_but_blocks_repeated_side():
    from core import plan_region_sweep
    faces=np.array([[1.,0.,1.,0.],[0.,1.,0.,1.],[-1.,0.,-1.,0.],[0.,-1.,0.,-1.]])
    groups=[np.ones(4,dtype=bool)];priority=np.ones(4,dtype=bool);state=None
    for i in range(4):
        item=(1.,(float(i*2),3.,float(i),'inspect'),0.,1.,1.,np.arange(4)==i)
        selected,state,diag=plan_region_sweep(faces,groups,[item],state,i*10.,600.-i*10.,
                                         priority_surfaces=priority,face_budget=True)
        assert selected is item
        assert diag['face_budget_override']==(i==3)
    repeated=(1.,(10.,3.,0.,'inspect'),0.,1.,1.,np.array([True,False,False,False]))
    selected,_,diag=plan_region_sweep(faces,groups,[repeated],state,40.,560.,
                                    priority_surfaces=priority,face_budget=True)
    assert selected is None and diag['rejected']['object_cooldown']==1
    selected,_,_=plan_region_sweep(faces,groups,[repeated],state,151.,449.,
                                  priority_surfaces=priority,face_budget=True)
    assert selected is repeated # failed observations remain retryable after cooldown


def test_bounded_revisit_preserves_r14_during_warmup_and_recent_marker_progress():
    from core import schedule_face_revisit
    faces=np.array([[0.,0.,1.,0.],[4.,0.,1.,0.]])
    old=(1.,(1.,0.,0.,'inspect'),0.,1.,2.,np.array([True,False]))
    base=(1.5,(4.,1.,0.,'inspect'),0.,1.,1.,np.array([False,True]))
    _,state,_=schedule_face_revisit(faces,[False]*2,[True]*2,[old,base],base,None,0.,600.,180.,1,True,True,0.)
    for now in (60.,120.,180.,240.):
        _,state,_=schedule_face_revisit(faces,[False]*2,[True]*2,[old,base],base,state,now,600.-now,180.,1,True,True,now)
    for now,progress,gate in [(299.,299.,'warmup'),(300.,89.,'recent_marker_progress')]:
        selected,state,diag=schedule_face_revisit(faces,[False]*2,[True]*2,[old,base],base,state,now,600.-now,180.,1,True,True,progress)
        assert selected is base and diag['gate']==gate and diag['override_count']==0
    selected,_,diag=schedule_face_revisit(faces,[False]*2,[True]*2,[old,base],base,state,301.,299.,180.,1,True,True,90.)
    assert selected is old and diag['override_count']==1
    assert diag['baseline_goal']==list(base[1]) and diag['reserved_seconds']==50.


def test_bounded_revisit_rejects_long_detour_and_low_utility_without_replacing_r14():
    from core import schedule_face_revisit
    faces=np.array([[0.,0.,1.,0.],[4.,0.,1.,0.]])
    base=(2.,(4.,1.,0.,'inspect'),0.,1.,1.,np.array([False,True]))
    _,state,_=schedule_face_revisit(faces,[False]*2,[True]*2,[base],base,None,0.,600.,180.,1,True,True,0.)
    for now in (60.,120.,180.,240.):
        _,state,_=schedule_face_revisit(faces,[False]*2,[True]*2,[base],base,state,now,600.-now,180.,1,True,True,now)
    for utility,path in [(2.,5.),(2.,3.),(.5,1.)]:
        candidate=(utility,(1.,0.,0.,'inspect'),0.,1.,path,np.array([True,False]))
        chosen,_,diag=schedule_face_revisit(faces,[False]*2,[True]*2,[candidate,base],base,state,300.,300.,180.,1,True,True,300.)
        assert chosen is base and diag['override_count']==0
        assert any(f['reason']=='detour_or_reserve_limit' for f in diag['faces'])


def test_bounded_revisit_global_count_spacing_and_reserve_survive_face_reassociation():
    from core import schedule_face_revisit
    faces=np.array([[0.,0.,1.,0.],[2.,0.,1.,0.],[4.,0.,1.,0.],[6.,0.,1.,0.]])
    base=(1.,(6.,1.,0.,'inspect'),0.,1.,1.,np.arange(4)==3)
    _,state,_=schedule_face_revisit(faces,[False]*4,[True]*4,[base],base,None,0.,600.,180.,1,True,True,0.)
    for now in (60.,120.,180.,240.):
        _,state,_=schedule_face_revisit(faces,[False]*4,[True]*4,[base],base,state,now,600.-now,180.,1,True,True,now)
    for i,now in enumerate([300.,400.,500.]):
        if i:
            _,state,_=schedule_face_revisit(faces,[False]*4,[True]*4,[base],base,state,now-50.,650.-now,180.,1,True,True,now-50.)
        state['normal_choices']=1
        candidate=(1.,(float(i),1.,0.,'inspect'),0.,1.,1.,np.arange(4)==i)
        chosen,state,diag=schedule_face_revisit(faces+i*.01,[False]*4,[True]*4,[candidate,base],base,state,now,600.-now,180.,1,True,True,now)
        assert chosen is (candidate if i<2 else base)
        assert diag['override_count']==min(i+1,2)
        if i==0:
            _,_,blocked=schedule_face_revisit(faces,[False]*4,[True]*4,[candidate,base],base,state,310.,290.,180.,1,True,True,310.)
            assert blocked['gate']=='spacing'
        if i==1: assert diag['reserved_seconds']==80.
    # Previously reserved time is charged even if the face tracker was lost.
    state['bounded_count']=1;state['bounded_reserved']=85.;state['bounded_last']=0.
    chosen,_,_=schedule_face_revisit(faces,[False]*4,[True]*4,[candidate,base],base,state,510.,90.,180.,1,True,True,510.)
    assert chosen is base


def test_bounded_revisit_does_not_revisit_identified_object_or_interrupt_pending_object():
    from core import schedule_face_revisit
    faces=np.array([[0.,0.,1.,0.],[4.,0.,1.,0.]])
    old=(1.,(1.,0.,0.,'inspect'),0.,1.,2.,np.array([True,False]))
    base=(1.5,(4.,1.,0.,'inspect'),0.,1.,1.,np.array([False,True]))
    state=None
    for now in (0.,60.,120.,180.,240.):
        _,state,_=schedule_face_revisit(faces,[False]*2,[True]*2,[old,base],base,state,now,600.-now,180.,1,True,True,now)
    chosen,_,diag=schedule_face_revisit(faces,[False]*2,[True]*2,[old,base],base,state,300.,300.,180.,1,True,True,300.,
                                      revisit_allowed=np.array([False,True]))
    assert chosen is base and diag['faces'][0]['reason']=='identified_object'
    chosen,_,diag=schedule_face_revisit(faces,[False]*2,[True]*2,[old,base],base,state,300.,300.,180.,1,True,True,300.,
                                      revisit_allowed=np.ones(2,dtype=bool),protect_baseline=True)
    assert chosen is base and diag['gate']=='baseline_object_priority' and diag['override_count']==0
    chosen,_,diag=schedule_face_revisit(faces,[False]*2,[True]*2,[old,base],base,state,300.,300.,180.,1,True,True,300.,
                                      revisit_allowed=np.ones(2,dtype=bool),protect_baseline=False)
    assert chosen is old and diag['override_count']==1


def test_simple_policy_global_coverage_deadline_and_blocked_retry():
    from core import camera_surface_evidence
    cells=np.zeros((160,160),dtype=int)
    cells[[0,-1],:]=100;cells[:,[0,-1]]=100;cells[70:82,70:82]=100
    grid=Grid(cells,.05,(0.,0.,0.));robot=np.array([3.775,2.3,math.pi/2])
    seen=camera_surface_evidence(grid,[robot]*3,2.4)
    kwargs=dict(max_range=2.4,observed_surfaces=seen,simple_remaining=600.)
    goal,diag=plan_mission_goal(grid,robot,.3,[],[],[],**kwargs)
    assert goal and diag['selection_policy']=='simple_global'
    assert diag['expected_new_surface_samples']>0
    original=seen.copy()
    alternate,other=plan_mission_goal(grid,robot,.3,[],[],[goal[:2]],**kwargs)
    assert alternate and np.linalg.norm(np.array(alternate[:2])-goal[:2])>=.65
    assert np.array_equal(seen,original)
    kwargs['simple_remaining']=5.
    assert plan_mission_goal(grid,robot,.3,[],[],[],**kwargs)[0] is None


def test_simple_policy_bypasses_legacy_overrides(monkeypatch):
    import core
    def forbidden(*args,**kwargs):
        pytest.fail('legacy scheduler called by simple policy')
    monkeypatch.setattr(core,'schedule_face_revisit',forbidden)
    cells=np.zeros((100,100),dtype=int);cells[45:55,45:55]=100
    grid=Grid(cells,.05,(0.,0.,0.))
    goal,diag=plan_mission_goal(grid,np.array([2.5,1.,0.]),.3,[],[],[],
        observed_surfaces=np.empty((0,4)),simple_remaining=600.,
        face_revisit={},nearby_box_inspection=True,complete_nearby_object=True)
    assert goal and diag['selection_policy']=='simple_global'


def test_balanced_score_visits_box_face_then_yields_to_wall(monkeypatch):
    import core
    grid=Grid(np.zeros((160,160),dtype=int),.05,(0.,0.,0.))
    robot=np.array([2.,2.,0.]);wall=(2.,3.,math.pi/2,'inspect');box=(5.,2.,0.,'inspect')
    surfaces=np.array([[float(x),4.,0.,-1.] for x in range(12)]+[[6.,2.,-1.,0.]])
    covered=np.zeros(13,dtype=bool);available=np.ones(13,dtype=bool)
    monkeypatch.setattr(core,'inspection_candidates',lambda *a,**k:([wall,box],surfaces,covered,available))
    monkeypatch.setattr(core,'frontier_candidates',lambda *a,**k:[])
    monkeypatch.setattr(core,'mapping_gain',lambda *a,**k:0.)
    monkeypatch.setattr(core,'surface_weights',lambda *a,**k:np.array([1.]*12+[3.]))
    monkeypatch.setattr(core,'visible_surface_patches',lambda g,s,p,r:np.array([p[0]==wall[0]]*12+[p[0]==box[0]]))
    kwargs=dict(observed_surfaces=np.empty((0,4)),simple_remaining=600.)
    goal,diag=plan_mission_goal(grid,robot,.3,[],[],[],**kwargs)
    assert goal==box  # A farther unseen box face beats many nearby wall samples.
    assert diag['object_faces']==1 and diag['wall_views']==0
    covered[-1]=True
    goal,diag=plan_mission_goal(grid,robot,.3,[],[],[],**kwargs)
    assert goal==wall  # Actual observation removes the object's reward.
    score=diag['utility']
    covered[:11]=True
    goal,diag=plan_mission_goal(grid,robot,.3,[],[],[],**kwargs)
    assert goal==wall and diag['utility']<=score  # Nearby observed wall patches reduce spatial novelty.


def test_balanced_geometry_distinguishes_box_from_wall_fragment():
    cells=np.zeros((160,160),dtype=int)
    cells[40:53,40:53]=100;cells[100,30:120]=100
    grid=Grid(cells,.05,(0.,0.,0.))
    faces=np.array([[2.,2.3,-1.,0.],[3.,5.,0.,-1.]])
    weights=surface_weights(grid,faces,3.,oriented=True)
    assert weights[0]>weights[1] and weights[1]==1.


def test_balanced_geometry_does_not_treat_diagonal_wall_as_box():
    cells=np.zeros((100,100),dtype=int)
    for i in range(25,66):
        cells[i,i]=100
    grid=Grid(cells,.05,(0.,0.,0.))
    face=np.array([[2.025,2.025,-math.sqrt(.5),math.sqrt(.5)]])
    assert surface_weights(grid,face,3.,oriented=True)[0]==1.


def test_grouped_scoring_discounts_repeated_row_without_penalizing_unseen_box_or_wall_return():
    from core import grouped_face_rewards
    cells = np.zeros((150,180),dtype=int)
    for c in range(19,108,9):
        cells[30:38,c:c+6] = 100
    cells[100:113,105:118] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    faces = np.array([[3.30,1.85,0.,1.],[3.74,1.85,0.,1.],
                      [5.575,5.025,0.,-1.],[7.,6.,1.,0.]])
    compact = np.array([True,True,True,False])
    returns = np.array([False,False,False,True])
    initial,priority,bands = grouped_face_rewards(grid,faces,compact,returns,np.ones(4),[])
    repeated,other_priority,_ = grouped_face_rewards(grid,faces,compact,returns,np.ones(4),[[faces[0]]])
    assert bands.tolist()==[True,True,False,False]
    assert all(repeated[:2]<initial[:2])
    assert priority.tolist()==[0.,0.,6.,7.]
    assert np.array_equal(priority,other_priority)


def test_grouped_scoring_keeps_supported_box_face_separate_from_nearby_chair_row():
    from core import grouped_face_rewards, surface_samples
    cells = np.zeros((140,180),dtype=int)
    for col in range(22,155,9):
        cells[60:65,col:col+3] = 100
        cells[60:65,col+4:col+6] = 100
    cells[73,85:98] = 100
    cells[73:86,85] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    boxes = []
    surface_samples(grid,boxes)
    faces = np.array([[4.575,3.675,0.,-1.],[4.125,3.225,0.,1.]])
    compact = np.ones(2,dtype=bool)
    returns = np.zeros(2,dtype=bool)
    novelty = np.ones(2)

    _,_,original_bands = grouped_face_rewards(grid,faces,compact,returns,novelty,[])
    first,credit,bands = grouped_face_rewards(grid,faces,compact,returns,novelty,[],boxes=boxes)
    repeated,repeat_credit,_ = grouped_face_rewards(
        grid,faces,compact,returns,novelty,[[faces[1]]],boxes=boxes)
    assert original_bands.tolist()==[True,True]
    assert bands.tolist()==[False,True]
    assert credit.tolist()==repeat_credit.tolist()==[6.,0.]
    assert repeated[1]<first[1]

    # A sparse perpendicular edge does not establish a solid box.
    cells[74:85,85] = 0
    _,_,sparse_bands = grouped_face_rewards(grid,faces,compact,returns,novelty,[],boxes=boxes)
    assert sparse_bands.tolist()==[True,True]


def test_wall_return_sampling_includes_the_short_sides_of_an_attached_pillar():
    from core import wall_return_faces
    cells = np.zeros((160,160),dtype=int)
    cells[134:,:] = -1
    cells[133,8:153] = 100
    cells[120:134,72:85] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    faces = wall_return_faces(grid)
    assert any(abs(x-4.225)<.13 and 6.10<y<6.60 and nx>.8 for x,y,nx,_ in faces)


def test_wall_novelty_prefers_unobserved_region_without_extra_scheduler(monkeypatch):
    import core
    grid=Grid(np.zeros((200,200),dtype=int),.05,(0.,0.,0.));robot=np.array([2.,2.,0.])
    near=(3.5,2.,0.,'inspect');far=(8.,2.,0.,'inspect')
    surfaces=np.array([[4.,2.,-1.,0.],[9.,2.,-1.,0.],[4.,2.1,-1.,0.]])
    covered=np.array([False,False,True]);available=np.ones(3,dtype=bool)
    monkeypatch.setattr(core,'inspection_candidates',lambda *a,**k:([near,far],surfaces,covered,available))
    monkeypatch.setattr(core,'frontier_candidates',lambda *a,**k:[])
    monkeypatch.setattr(core,'mapping_gain',lambda *a,**k:0.)
    monkeypatch.setattr(core,'surface_weights',lambda *a,**k:np.ones(3))
    monkeypatch.setattr(core,'visible_surface_patches',lambda g,s,p,r:np.array([p[0]==3.5,p[0]==8.,False]))
    kwargs=dict(observed_surfaces=np.empty((0,4)),simple_remaining=600.)
    goal,diag=plan_mission_goal(grid,robot,.3,[],[],[],**kwargs)
    assert goal==far and diag['wall_region_novelty']>.9
    covered[1]=True
    assert plan_mission_goal(grid,robot,.3,[],[],[],**kwargs)[0]==near


def test_layout_randomization_is_opt_in_reproducible_and_keeps_boxes_clear():
    template = load_scene(config_path='resources/demo_boxes_walls.yaml')
    baseline = randomize_scene(template,6201)
    assert [(b['x'],b['y'],b['yaw']) for b in baseline['obstacles']] == \
        [(b['x'],b['y'],b['yaw']) for b in template['obstacles']]
    varied = load_scene(config_path='resources/demo_boxes_walls.yaml')
    varied['randomization'].update(relocate_obstacles=True,obstacle_yaw_jitter=.6,extra_obstacles=3,marker_scale=.6)
    a,b = randomize_scene(varied,6201),randomize_scene(varied,6201)
    assert a['obstacles'] == b['obstacles'] and len(a['obstacles']) == len(template['obstacles'])+3
    assert {t['size'] for t in a['targets']} == {.12,.18,.15}
    centres = np.array([[o['x'],o['y']] for o in a['obstacles']])
    gaps = np.linalg.norm(centres[:,None]-centres[None],axis=2)+np.eye(len(centres))*9
    assert gaps.min() >= 1.6
    xmin,_,ymin,_ = scene_bounds(a)
    static = scene_grid(dict(a,obstacles=[],targets=[]))
    clearance = ndimage.distance_transform_edt(np.pad(static == 0,1))[1:-1,1:-1]*.05
    for body in a['obstacles']:
        row,col = int((body['y']-ymin)/.05),int((body['x']-xmin)/.05)
        assert clearance[row,col] >= math.hypot(body['sx'],body['sy'])/2+.75-.05
    assert all(t['attached_to'].startswith('wall_') or t['attached_to'] in {o['name'] for o in a['obstacles']}
               for t in a['targets'])

def test_marker_edge_metres_separates_a_box_face_from_a_printed_marker():
    from core import marker_edge_metres
    square=lambda side:np.array([[0,0],[side,0],[side,side],[0,side]],dtype=float)+50
    # 14 px at 8 m with fx 190: a 0.6 m box face, not a marker.
    assert marker_edge_metres(square(14),8.,190.)==pytest.approx(.589,abs=1e-3)
    # A 0.2 m marker at 1.8 m, also seen obliquely (narrower, same height).
    assert marker_edge_metres(square(21.1),1.8,190.)==pytest.approx(.2,abs=2e-3)
    oblique=np.array([[0,0],[9,1],[9,20],[0,21.1]],dtype=float)
    assert .18<marker_edge_metres(oblique,1.8,190.)<=.2


@pytest.mark.parametrize('obstruction', ['none', 'chair', 'doorway', 'unknown', 'costmap', 'visited'])
def test_corridor_forward_only_on_clear_unvisited_strip(obstruction):
    from core import corridor_waypoint
    cells = np.zeros((80, 160), dtype=int)
    cells[20, :] = cells[60, :] = 100
    robot = np.array([1.025, 2.025, 0.])
    if obstruction == 'chair':
        cells[38:43, 50:54] = 100
    if obstruction == 'doorway':
        cells[60, 40:75] = 0
    if obstruction == 'unknown':
        cells[20, :] = -1
    grid = Grid(cells, .05, (0., 0., 0.))
    reach = grid.reachable(robot[:2], .3)
    if obstruction == 'costmap':
        reach[0][:, 55] = False
    visited = [np.array([4.525, 2.025])] if obstruction == 'visited' else []
    goal = corridor_waypoint(grid, robot, reach, visited, [], .65)
    if obstruction in ('none', 'doorway'):
        assert goal[3] == 'corridor' and np.allclose(goal[:3], [4.525, 2.025, 0.])
    elif obstruction in ('chair', 'costmap'):
        assert goal[3] == 'corridor' and 1.2 <= goal[0]-robot[0]+1e-6 < 2.
        assert reach[0][grid.index(*goal[:2])]
        assert goal[0] < (2.25 if obstruction == 'chair' else 2.75)
    else:
        assert goal is None


def test_hardware_corridor_yields_to_marker_goal():
    cells = np.zeros((80, 160), dtype=int)
    cells[20, :] = cells[60, :] = 100
    grid = Grid(cells, .05, (0., 0., 0.))
    robot = np.array([1.025, 2.025, 0.])
    settings = dict(simple_remaining=600., corridor_forward=True)
    forward, _ = plan_mission_goal(grid, robot, .3, [], [], [], **settings)
    assert forward[3] == 'corridor'
    marker = dict(id=7, x=2., y=3.025, confirmed=False, approached=False,
                  seen_from=robot[:2])
    goal, diag = plan_mission_goal(grid, robot, .3, [marker], [], [], **settings)
    assert goal[3] == 'approach' and diag['approach_target'] == 7

def test_passed_box_look_once_then_resume_after_turn():
    cells = np.zeros((100,180), dtype=int)
    cells[10,:] = cells[80,:] = 100
    cells[46:59,57:70] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    robot = np.array([4.8,2.0,0.])
    transit = [(2.2,2.,0.), (3.2,2.,0.), (4.1,2.,0.)]
    settings = dict(simple_remaining=600., corridor_forward=True, transit_views=transit,
                    observed_surfaces=np.empty((0,4)),max_range=2.4)
    def plan(pose, **extra):
        return plan_mission_goal(grid,pose,.3,[],[],[],**(settings | extra))
    goal,diag = plan(robot)
    assert goal[3]=='look' and diag['selection_policy']=='passed_box_look'
    face = diag['goal_surfaces'][0]
    assert face[2] > .65
    attempt = (*diag['box_center'], *face)
    after_turn = np.array([*robot[:2],goal[2]])
    for kwargs in [dict(attempted_backs=[attempt]), dict(observed_surfaces=np.array([face])),
                   dict(allow_look=False)]:
        following,_ = plan(after_turn, **kwargs)
        assert following[3]=='corridor' and following[0]>robot[0]
    assert plan(robot,transit_views=[(4.0,2.,0.)])[1]['selection_policy']!='passed_box_look'


def test_corridor_stages_for_downstream_box_view_before_out_of_range():
    cells = np.zeros((100,180),dtype=int)
    cells[10,:] = cells[80,:] = 100
    cells[46:59,57:70] = 100
    grid = Grid(cells,.05,(0.,0.,0.))
    robot = np.array([2.1,2.,0.])
    goal, diag = plan_mission_goal(grid,robot,.3,[],[],[],simple_remaining=600.,
                                  corridor_forward=True,max_range=2.4)
    assert goal[3]=='corridor' and 'downstream_view_of' in diag
    assert 3.5 < goal[0] < robot[0]+3.5
    view, diag = plan_mission_goal(grid,np.array(goal[:3]),.3,[],[],[],
                                  simple_remaining=600.,corridor_forward=True,
                                  max_range=2.4,transit_views=[robot])
    assert view[3]=='look' and diag['selection_policy']=='passed_box_look'


@pytest.mark.parametrize('value,reason',[(99,'nav2_start_occupied'),(100,'nav2_start_occupied'),(-1,'nav2_start_unknown')])
def test_costmap_start_problem_is_not_reported_as_every_goal_unreachable(value,reason):
    cells=np.zeros((80,80),dtype=int)
    grid=Grid(cells,.05,(0.,0.,0.))
    costmap=Grid(cells.copy(),.05,(0.,0.,0.))
    robot=np.array([2.,2.,0.])
    costmap.cells[costmap.index(*robot[:2])]=value
    goal,diag=plan_mission_goal(grid,robot,.3,[],[],[],simple_remaining=600.,detour_costmap=costmap)
    assert goal is None and diag['rejection_reason']==reason
    assert diag['reachable_cells']>100 and 'nav2_filtered_goal_cells' not in diag
