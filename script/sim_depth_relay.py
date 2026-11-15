"""Expose Gazebo's OAK-D depth under the topic names the hardware preset expects.

Simulation only. The simulated camera publishes depth registered to the RGB
preview; the real robot publishes /oakd/stereo/*. Relaying lets the hardware
preset (depth obstacle layer, collision monitor source, drive evidence) run
unchanged in simulation. Simulated depth is noise-free, so this validates the
wiring and the routing logic, not real stereo noise.
"""
import rclpy
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


def main():
    rclpy.init()
    node = rclpy.create_node('osp_sim_stereo_topic_relay')
    depth = node.create_publisher(Image, '/oakd/stereo/image_raw', QoSProfile(depth=2))
    info = node.create_publisher(CameraInfo, '/oakd/stereo/camera_info', qos_profile_sensor_data)
    node.create_subscription(Image, '/oakd/rgb/preview/depth', depth.publish, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, '/oakd/rgb/preview/camera_info', info.publish, qos_profile_sensor_data)
    node.get_logger().info('Relaying Gazebo depth and calibration to the hardware preset topics')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
