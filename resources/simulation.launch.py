"""Headless GPU rendering plus the official TurtleBot4 simulated robot."""
from pathlib import Path
import json

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, SetRemap


def generate_launch_description():
    turtle = Path(get_package_share_directory('turtlebot4_gz_bringup'))
    descriptions = Path(get_package_share_directory('turtlebot4_description')).parent
    gz = Path(get_package_share_directory('ros_gz_sim'))
    world = Path.cwd()/'run/simulation/room.sdf'
    scene = json.loads(world.with_name('scene.json').read_text())
    spawn = scene.get('robot_spawn',dict(x=0.,y=0.,yaw=0.))
    return LaunchDescription([
        # The Jazzy controller already broadcasts wheel odom -> base_link.
        # Keep the legacy Gazebo ground-truth TF bridge out of the navigation TF tree.
        SetRemap(src='/model/turtlebot4/tf',dst='/sim/ground_truth_tf'),
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH',str(descriptions)),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(gz/'launch/gz_sim.launch.py')),
            launch_arguments={'gz_args':f'-r -s --headless-rendering --render-engine-server ogre2 -v 3 {world}'}.items()),
        Node(package='ros_gz_bridge',executable='parameter_bridge',name='clock_bridge',
             arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock']),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(turtle/'launch/turtlebot4_spawn.launch.py')),
            launch_arguments={'model':'standard','rviz':'false','nav2':'false','slam':'false',
                              'localization':'false','use_sim_time':'true',
                              'x':str(spawn['x']),'y':str(spawn['y']),'yaw':str(spawn['yaw'])}.items()),
    ])
