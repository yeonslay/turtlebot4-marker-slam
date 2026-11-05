"""Fresh online SLAM + stock Jazzy Nav2 + custom mission, without AMCL."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
import yaml


def launch_setup(context):
    own = Path(get_package_share_directory('osp_project'))/'resources'
    vendor = Path(get_package_share_directory('turtlebot4_navigation'))
    output = Path(LaunchConfiguration('output_directory').perform(context)).expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    config = LaunchConfiguration('config').perform(context)
    settings = yaml.safe_load(Path(config).read_text(encoding='utf-8'))
    tuning = settings.get('navigation_tuning',{}).get('ros__parameters',{})
    vx,wz = tuning.get('max_linear_speed',.20),tuning.get('max_angular_speed',.55)
    if not 0<vx<=.30 or not 0<wz<=.8:
        raise ValueError('Navigation test limits: 0 < linear <= 0.30, 0 < angular <= 0.8')
    # Keep vendor files untouched; save the exact effective config with experiment data.
    nav = yaml.safe_load((vendor/'config'/'nav2.yaml').read_text())
    controller = nav['controller_server']['ros__parameters']['FollowPath']
    # MPPI is numerical trajectory optimization, not a learned model.
    controller.update(vx_max=vx,vx_min=0.0,wz_max=wz,visualize=False)
    # Final yaw is handled by the mission's Spin, after Nav2 releases the goal.
    mission = settings['mission']['ros__parameters']
    if mission.get('separate_final_yaw',False):
        nav['controller_server']['ros__parameters']['general_goal_checker'].update(
            xy_goal_tolerance=.30,yaw_goal_tolerance=3.141592653589793)
    for name in ('local_costmap','global_costmap'):
        params = nav[name][name]['ros__parameters']
        params['inflation_layer']['inflation_radius'] = .45
    behavior = nav['behavior_server']['ros__parameters']
    behavior.update(max_rotational_vel=min(wz,.6),min_rotational_vel=.15,rotational_acc_lim=.8)
    if 'velocity_smoother' in nav:
        smooth = nav['velocity_smoother']['ros__parameters']
        smooth.update(max_velocity=[vx,0.0,wz],min_velocity=[0.0,0.0,-wz])
    generated_nav = output/'effective_nav2.yaml'
    generated_nav.write_text(yaml.safe_dump(nav),encoding='utf-8')
    slam = yaml.safe_load((vendor/'config/slam.yaml').read_text())
    slam['slam_toolbox']['ros__parameters'].update(settings.get('slam_tuning',{}).get('ros__parameters',{}))
    slam['slam_toolbox']['ros__parameters']['odom_frame'] = 'mission_odom'
    generated_slam = output/'effective_slam.yaml'
    generated_slam.write_text(yaml.safe_dump(slam),encoding='utf-8')
    (output/'effective_mission.yaml').write_text(Path(config).read_text(encoding='utf-8'),encoding='utf-8')
    sim = LaunchConfiguration('use_sim_time')
    use_sim = {'use_sim_time':ParameterValue(sim,value_type=bool)}
    return [
        Node(package='osp_project',executable='origin_anchor',name='origin_anchor',output='screen',
             parameters=[use_sim],condition=IfCondition(LaunchConfiguration('bringup'))),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(vendor/'launch'/'slam.launch.py')),
                                 launch_arguments={'use_sim_time':sim,'sync':'false','params':str(generated_slam)}.items(),
                                 condition=IfCondition(LaunchConfiguration('bringup'))),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(vendor/'launch'/'nav2.launch.py')),
                                 launch_arguments={'use_sim_time':sim,'params_file':str(generated_nav)}.items(),
                                 condition=IfCondition(LaunchConfiguration('bringup'))),
        Node(package='osp_project',executable='perception',name='perception',output='screen',
             parameters=[config,use_sim]),
        Node(package='osp_project',executable='mission',name='mission',output='screen',
             parameters=[config,use_sim]),
        Node(package='osp_project',executable='recorder',name='recorder',output='screen',
             parameters=[config,use_sim,{'output_directory':str(output)}]),
        Node(package='rviz2',executable='rviz2',arguments=['-d',str(own/'mission.rviz')],
             parameters=[use_sim],condition=IfCondition(LaunchConfiguration('rviz'))),
    ]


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
