"""Headless GPU rendering plus the official TurtleBot4 simulated robot."""
from pathlib import Path
import json
import math
import os
import shutil
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import AppendEnvironmentVariable, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, SetRemap


def camera_description_overlay(description, output):
    """Override the simulated OAK-D lens within the TurtleBot launch only."""
    prefix = output/'camera_description'
    package = prefix/'share'/description.name
    shutil.copytree(description, package, dirs_exist_ok=True)
    oakd = package/'urdf/sensors/oakd.urdf.xacro'
    ET.register_namespace('xacro', 'http://ros.org/wiki/xacro')
    document = ET.parse(oakd)
    view = document.find(".//sensor[@name='rgbd_camera']/camera/horizontal_fov")
    if view is None:
        raise RuntimeError(f'Cannot set simulated OAK-D horizontal field of view in {oakd}')
    view.text = str(math.radians(66.0))
    # Optional laptop profile changes sampling frequency only, preserving lens,
    # resolution and collision geometry. Unset variables retain official rates.
    rate = os.environ.get('TB4_SIM_CAMERA_RATE')
    if rate is not None:
        value = float(rate)
        if not 0 < value <= 30:
            raise ValueError('TB4_SIM_CAMERA_RATE must be in (0, 30]')
        document.find(".//sensor[@name='rgbd_camera']/update_rate").text = str(value)
    document.write(oakd, encoding='utf-8', xml_declaration=True)
    rate = os.environ.get('TB4_SIM_LIDAR_RATE')
    if rate is not None:
        value = float(rate)
        if not 0 < value <= 62:
            raise ValueError('TB4_SIM_LIDAR_RATE must be in (0, 62]')
        lidar = package/'urdf/sensors/rplidar.urdf.xacro'
        document = ET.parse(lidar)
        sensor = next(e for e in document.iter() if 'update_rate' in e.attrib)
        sensor.set('update_rate', str(value))
        document.write(lidar, encoding='utf-8', xml_declaration=True)
    resource = prefix/'share/ament_index/resource_index/packages'/description.name
    resource.parent.mkdir(parents=True, exist_ok=True)
    resource.touch()
    return prefix


def auxiliary_description_overlay(prefix):
    """Optionally cap Create3 GPU ray sensors for an integrated-GPU laptop."""
    rate = os.environ.get('TB4_SIM_AUX_RATE')
    if rate is None:
        # A previous laptop run may have left a generated overlay resource.
        (prefix/'share/ament_index/resource_index/packages/irobot_create_description').unlink(missing_ok=True)
        return
    value = float(rate)
    if not 0 < value <= 62:
        raise ValueError('TB4_SIM_AUX_RATE must be in (0, 62]')
    source = Path(get_package_share_directory('irobot_create_description'))
    target = prefix/'share'/source.name
    shutil.copytree(source,target,dirs_exist_ok=True)
    ir = target/'urdf/sensors/ir_intensity.urdf.xacro'
    ir.write_text(ir.read_text().replace('update_rate:=62.0',f'update_rate:={value}'))
    cliff = target/'urdf/sensors/cliff_sensor.urdf.xacro'
    doc = ET.parse(cliff)
    next(e for e in doc.iter() if e.attrib.get('name')=='update_rate').set('value',str(value))
    doc.write(cliff,encoding='utf-8',xml_declaration=True)
    resource = prefix/'share/ament_index/resource_index/packages'/source.name
    resource.touch()


def generate_launch_description():
    turtle = Path(get_package_share_directory('turtlebot4_gz_bringup'))
    description = Path(get_package_share_directory('turtlebot4_description'))
    gz = Path(get_package_share_directory('ros_gz_sim'))
    world = Path.cwd()/'run/simulation/room.sdf'
    scene = json.loads(world.with_name('scene.json').read_text())
    spawn = scene.get('robot_spawn',dict(x=0.,y=0.,yaw=0.))
    overlay = camera_description_overlay(description, world.parent)
    auxiliary_description_overlay(overlay)
    return LaunchDescription([
        # The Jazzy controller already broadcasts wheel odom -> base_link.
        # Keep the legacy Gazebo ground-truth TF bridge out of the navigation TF tree.
        SetRemap(src='/model/turtlebot4/tf',dst='/sim/ground_truth_tf'),
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH',str(description.parent)),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(gz/'launch/gz_sim.launch.py')),
            launch_arguments={'gz_args':f'-r -s --headless-rendering --render-engine-server ogre2 -v 3 {world}'}.items()),
        Node(package='ros_gz_bridge',executable='parameter_bridge',name='clock_bridge',
             arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock']),
        AppendEnvironmentVariable('AMENT_PREFIX_PATH', str(overlay), prepend=True),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(str(turtle/'launch/turtlebot4_spawn.launch.py')),
            launch_arguments={'model':'standard','rviz':'false','nav2':'false','slam':'false',
                              'localization':'false','use_sim_time':'true',
                              'x':str(spawn['x']),'y':str(spawn['y']),'yaw':str(spawn['yaw'])}.items()),
    ])
