"""Fresh online SLAM + stock Jazzy Nav2 + custom mission, without AMCL."""
from pathlib import Path
import math

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml

from osp_project.experiments import SIMULATION_MISSION_OVERRIDES
from osp_project.navigation_map import MAP_TOPIC


NUMERIC_ENV = {'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}


def configure_motion_limits(nav, tuning):
    """Apply matching controller/smoother limits and independent Spin limits."""
    vx = float(tuning.get('max_linear_speed', .20))
    wz = float(tuning.get('max_angular_speed', .55))
    # Keep the linear command within the Create 3's 0.306 m/s safety limit.
    if not 0 < vx <= .306 or not 0 < wz <= .85:
        raise ValueError('Navigation test limits: 0 < linear <= 0.306, 0 < angular <= 0.85')
    acceleration = {}
    for key in ('max_linear_acceleration', 'max_linear_deceleration', 'max_angular_acceleration'):
        if key in tuning:
            value = float(tuning[key])
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be finite and positive')
            acceleration[key] = value
    spin_speed = float(tuning.get('spin_max_angular_speed', min(wz, .6)))
    spin_accel = float(tuning.get('spin_angular_acceleration', .8))
    if not 0 < spin_speed <= wz:
        raise ValueError('spin_max_angular_speed must be positive and <= max_angular_speed')
    if not math.isfinite(spin_accel) or spin_accel <= 0:
        raise ValueError('spin_angular_acceleration must be finite and positive')
    controller = nav['controller_server']['ros__parameters']['FollowPath']
    controller.update(vx_max=vx, vx_min=0.0, wz_max=wz, visualize=False)
    for key, target, sign in (
            ('max_linear_acceleration', 'ax_max', 1.),
            ('max_linear_deceleration', 'ax_min', -1.),
            ('max_angular_acceleration', 'az_max', 1.)):
        if key in acceleration:
            controller[target] = sign*acceleration[key]
    behavior = nav['behavior_server']['ros__parameters']
    behavior.update(max_rotational_vel=spin_speed, min_rotational_vel=min(.15, spin_speed),
                    rotational_acc_lim=spin_accel)
    if 'velocity_smoother' in nav:
        smooth = nav['velocity_smoother']['ros__parameters']
        smooth.update(max_velocity=[vx, 0., wz], min_velocity=[0., 0., -wz])
        for key, field, axis, sign in (
                ('max_linear_acceleration', 'max_accel', 0, 1.),
                ('max_linear_deceleration', 'max_decel', 0, -1.),
                ('max_angular_acceleration', 'max_accel', 2, 1.),
                ('max_angular_acceleration', 'max_decel', 2, -1.)):
            if key in acceleration:
                smooth[field] = list(smooth[field])
                smooth[field][axis] = sign*acceleration[key]


def configure_transform_wait(nav, timeout):
    """Wait for delayed TF samples at the requested time in Nav2 consumers."""
    if not 0 < timeout <= .5:
        raise ValueError('transform_wait_timeout must be in (0, 0.5]')
    nav['controller_server']['ros__parameters']['FollowPath']['transform_tolerance'] = timeout
    for name in ('bt_navigator','behavior_server','collision_monitor'):
        nav[name]['ros__parameters']['transform_tolerance'] = timeout
    # Loaded laptops can take longer than the vendor's 20 ms to acknowledge a goal.
    nav['bt_navigator']['ros__parameters']['default_server_timeout'] = 100
    for name in ('local_costmap','global_costmap'):
        nav[name][name]['ros__parameters']['transform_tolerance'] = timeout


def add_depth_obstacles(nav,topic):
    # The depth layer can clear its own observations without clearing LiDAR marks.
    for name in ('local_costmap','global_costmap'):
        costmap = nav[name][name]['ros__parameters']
        costmap['plugins'].insert(costmap['plugins'].index('inflation_layer'),'depth_voxel_layer')
        costmap['depth_voxel_layer'] = dict(
            plugin='nav2_costmap_2d::VoxelLayer', origin_z=0.0, z_resolution=.04, z_voxels=16,
            min_obstacle_height=.05, max_obstacle_height=.55, mark_threshold=0,
            observation_sources='depth',
            depth=dict(topic=topic,data_type='PointCloud2',marking=True,clearing=True,
                       min_obstacle_height=.05,max_obstacle_height=.55,
                       obstacle_max_range=2.5,raytrace_max_range=3.0))
    monitor = nav['collision_monitor']['ros__parameters']
    monitor['observation_sources'].append('depth')
    monitor['depth'] = dict(type='pointcloud',topic=topic,min_height=.05,max_height=.55)
    monitor['FootprintApproach']['min_points'] = 3


def launch_setup(context):
    own = Path(get_package_share_directory('osp_project'))/'resources'
    vendor = Path(get_package_share_directory('turtlebot4_navigation'))
    output = Path(LaunchConfiguration('output_directory').perform(context)).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    config = LaunchConfiguration('config').perform(context)
    config_text = Path(config).read_text(encoding='utf-8')
    settings = yaml.safe_load(config_text)
    sim = LaunchConfiguration('use_sim_time')
    mission = settings['mission']['ros__parameters']
    if sim.perform(context) == 'true':
        mission.update(SIMULATION_MISSION_OVERRIDES)
        mission['rgb_position_recheck'] = False
        mission['rgb_approach_guard'] = False
        perception = settings.setdefault('perception',{}).setdefault('ros__parameters',{})
        perception['track_partial_margin'] = False
        config_text = yaml.safe_dump(settings,sort_keys=False)
    tuning = settings.get('navigation_tuning',{}).get('ros__parameters',{})
    live_clearing = tuning.get('live_costmap_clearing', False)
    source_map_topic = mission.get('map_topic', '/map')
    if live_clearing:
        mission['map_topic'] = MAP_TOPIC
        config_text = yaml.safe_dump(settings, sort_keys=False)
    # Keep vendor files untouched; save the exact effective config with experiment data.
    nav = yaml.safe_load((vendor/'config'/'nav2.yaml').read_text())
    configure_motion_limits(nav,tuning)
    if 'transform_wait_timeout' in tuning:
        configure_transform_wait(nav,float(tuning['transform_wait_timeout']))
    controller = nav['controller_server']['ros__parameters']['FollowPath']
    # MPPI is numerical trajectory optimization, not a learned model.
    engage = tuning.get('goal_heading_engage_distance',0.)
    if engage:
        if not 0<engage<=.5:
            raise ValueError('goal_heading_engage_distance must be in (0, 0.5]')
        # MPPI turns to the goal heading inside this distance. Without reversing,
        # a turn begun 0.5 m out can leave the goal beside or behind the robot,
        # where it parks until a watchdog fires. Engage inside the mission's
        # settled_arrival_radius so such a park already counts as an arrival.
        controller['GoalAngleCritic']['threshold_to_consider'] = engage
    align = tuning.get('path_align_weight')
    if align is not None:
        if not 0<=align<=14:
            raise ValueError('path_align_weight must be in [0, 14]')
        # PathAlignCritic scores a parked trajectory as lying exactly on the plan.
        # When the plan bends away from the heading of this slow, forward-only
        # robot, every forward sample leaves the plan and the controller settles
        # on zero velocity until a watchdog fires. Replaying recorded freezes into
        # controller_server: the vendor 14 stayed at zero in 3/3, 3 drove off in 3/3.
        controller['PathAlignCritic']['cost_weight'] = float(align)
    # Final yaw is handled by the mission's Spin, after Nav2 releases the goal.
    depth_topic = mission.get('depth_obstacle_topic','')
    if depth_topic:
        add_depth_obstacles(nav,depth_topic)
    if mission.get('stop_on_no_route',False):
        nav['bt_navigator']['ros__parameters']['default_nav_to_pose_bt_xml'] = str(own/'navigate_to_pose_replan.xml')
        nav['planner_server']['ros__parameters']['GridBased']['allow_unknown'] = False
    if mission.get('separate_final_yaw',False):
        nav['controller_server']['ros__parameters']['general_goal_checker'].update(
            xy_goal_tolerance=.30,yaw_goal_tolerance=3.141592653589793)
    if mission.get('nav_goal_position_tolerance',0.) > 0:
        nav['controller_server']['ros__parameters']['general_goal_checker']['xy_goal_tolerance'] = mission['nav_goal_position_tolerance']
        nav['planner_server']['ros__parameters']['GridBased']['tolerance'] = .06
    inflation_radius = float(tuning.get('inflation_radius',.45))
    if not math.isfinite(inflation_radius) or inflation_radius <= 0:
        raise ValueError('inflation_radius must be finite and positive')
    for name in ('local_costmap','global_costmap'):
        params = nav[name][name]['ros__parameters']
        params['inflation_layer']['inflation_radius'] = inflation_radius
        if live_clearing:
            params['static_layer']['map_topic'] = MAP_TOPIC
            laser_layer = 'voxel_layer' if name == 'local_costmap' else 'obstacle_layer'
            params[laser_layer]['scan']['inf_is_valid'] = True
    generated_nav = output/'effective_nav2.yaml'
    generated_nav.write_text(yaml.safe_dump(nav),encoding='utf-8')
    slam = yaml.safe_load((vendor/'config/slam.yaml').read_text())
    slam['slam_toolbox']['ros__parameters'].update(settings.get('slam_tuning',{}).get('ros__parameters',{}))
    slam['slam_toolbox']['ros__parameters']['odom_frame'] = 'mission_odom'
    generated_slam = output/'effective_slam.yaml'
    generated_slam.write_text(yaml.safe_dump(slam),encoding='utf-8')
    effective_mission = output/'effective_mission.yaml'
    effective_mission.write_text(config_text,encoding='utf-8')
    use_sim = {'use_sim_time':ParameterValue(sim,value_type=bool)}
    nodes = [
        Node(package='osp_project',executable='origin_anchor',name='origin_anchor',output='screen',
             parameters=[config,use_sim],condition=IfCondition(LaunchConfiguration('bringup'))),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(vendor/'launch'/'slam.launch.py')),
                                 launch_arguments={'use_sim_time':sim,'sync':'false','params':str(generated_slam)}.items(),
                                 condition=IfCondition(LaunchConfiguration('bringup'))),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(vendor/'launch'/'nav2.launch.py')),
                                 launch_arguments={'use_sim_time':sim,'params_file':str(generated_nav)}.items(),
                                 condition=IfCondition(LaunchConfiguration('bringup'))),
        Node(package='osp_project',executable='perception',name='perception',output='screen',
             parameters=[str(effective_mission),use_sim],additional_env=NUMERIC_ENV),
        Node(package='osp_project',executable='mission',name='mission',output='screen',
             parameters=[str(effective_mission),use_sim],additional_env=NUMERIC_ENV),
        Node(package='osp_project',executable='recorder',name='recorder',output='screen',
             parameters=[config,use_sim,{'output_directory':str(output),
                         'require_depth_evidence':bool(depth_topic)}]),
        Node(package='rviz2',executable='rviz2',arguments=['-d',str(own/'mission.rviz')],
             parameters=[use_sim],condition=IfCondition(LaunchConfiguration('rviz'))),
    ]
    if depth_topic:
        nodes.append(Node(package='osp_project',executable='depth_obstacles',name='depth_obstacles',
                          output='screen',parameters=[config,use_sim,{'cloud_topic':depth_topic}],
                          additional_env=NUMERIC_ENV))
    if live_clearing:
        nodes.append(Node(package='osp_project', executable='navigation_map', output='screen',
            parameters=[use_sim, {'source_map_topic': source_map_topic,
                'scan_topic': mission.get('scan_topic', '/scan'),
                'max_sensor_future_offset': float(mission.get('max_sensor_future_offset', 0.))}],
            condition=IfCondition(LaunchConfiguration('bringup')), additional_env=NUMERIC_ENV))
    return nodes


def generate_launch_description():
    own = Path(get_package_share_directory('osp_project'))/'resources'
    return LaunchDescription([
        DeclareLaunchArgument('config',default_value=str(own/'mission.yaml')),
        DeclareLaunchArgument('output_directory',default_value=str(Path.cwd()/'run')),
        DeclareLaunchArgument('bringup',default_value='true',choices=['true','false']),
        DeclareLaunchArgument('rviz',default_value='true',choices=['true','false']),
        DeclareLaunchArgument('use_sim_time',default_value='false',choices=['true','false']),
        OpaqueFunction(function=launch_setup),
    ])
