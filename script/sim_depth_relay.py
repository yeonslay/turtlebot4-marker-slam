"""Expose Gazebo's OAK-D depth under the topic names the hardware preset expects.

Simulation only. The simulated camera publishes depth registered to the RGB
preview; the real robot publishes /oakd/stereo/*. Relaying lets the hardware
preset (depth obstacle layer, collision monitor source, drive evidence) run
unchanged in simulation. Simulated depth is noise-free, so this validates the
wiring and the routing logic, not real stereo noise.
"""
import argparse

import numpy as np
import rclpy
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image


def degrade(message, rng, range_noise, outliers, dropouts):
    """Stress model, not a calibrated OAK-D model: range noise growing with z^2
    (1.5 cm at 1 m, 6 cm at 2 m), a few gross outliers and missing pixels."""
    dtype, scale = {'32FC1': ('<f4', 1.), '16UC1': ('<u2', .001)}[message.encoding]
    z = np.frombuffer(message.data, dtype=dtype).astype(np.float64)*scale
    valid = np.isfinite(z) & (z > 0)
    z[valid] += rng.normal(0., range_noise*z[valid]**2)
    wrong = rng.random(z.size) < outliers
    z[wrong] = rng.uniform(.3, 3., int(wrong.sum()))
    z[rng.random(z.size) < dropouts] = 0.
    message.data = (np.maximum(z, 0.)/scale).astype(dtype).tobytes()
    return message


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--noise', action='store_true',
                        help='shorthand for --range-noise 0.015 --outliers 0.003 --dropouts 0.02')
    parser.add_argument('--range-noise', type=float, default=0., help='sigma = value * z^2 metres')
    parser.add_argument('--outliers', type=float, default=0., help='fraction of pixels given a random depth')
    parser.add_argument('--dropouts', type=float, default=0., help='fraction of pixels with no depth')
    args = parser.parse_args()
    if args.noise:
        args.range_noise, args.outliers, args.dropouts = .015, .003, .02
    noisy = bool(args.range_noise or args.outliers or args.dropouts)
    rclpy.init()
    node = rclpy.create_node('osp_sim_stereo_topic_relay')
    depth = node.create_publisher(Image, '/oakd/stereo/image_raw', QoSProfile(depth=2))
    info = node.create_publisher(CameraInfo, '/oakd/stereo/camera_info', qos_profile_sensor_data)
    rng = np.random.default_rng(0)
    forward = (lambda message: depth.publish(degrade(message, rng, args.range_noise, args.outliers, args.dropouts))
               ) if noisy else depth.publish
    node.create_subscription(Image, '/oakd/rgb/preview/depth', forward, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, '/oakd/rgb/preview/camera_info', info.publish, qos_profile_sensor_data)
    node.get_logger().info('Relaying Gazebo depth to the hardware preset topics '
                           f'(range_noise={args.range_noise}, outliers={args.outliers}, dropouts={args.dropouts})')
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
