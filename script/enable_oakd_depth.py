"""Configure OAK-D stereo or the RGB preview while the robot is stopped."""

import argparse
import math

import rclpy
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
from rclpy.parameter import Parameter, parameter_value_to_python
from rclpy.utilities import remove_ros_args
from std_srvs.srv import Trigger


STEREO = {
    'stereo.i_enable_lazy_publisher': False, 'stereo.i_align_depth': False,
    'left.i_fps': 10., 'right.i_fps': 10.,
    'left.i_resolution': '400P', 'right.i_resolution': '400P',
    'stereo.i_width': 640, 'stereo.i_height': 400,
}


def configure(node, *, rgb_fps=None, rgb_preview_size=None):
    def call(service, service_type, request):
        client = node.create_client(service_type, '/oakd/' + service)
        try:
            if not client.wait_for_service(timeout_sec=12):
                raise RuntimeError(f'OAK-D service unavailable: {service}')
            future = client.call_async(request)
            rclpy.spin_until_future_complete(node, future, timeout_sec=20)
            if not future.done():
                raise RuntimeError(f'OAK-D service timed out: {service}')
            return future.result()
        finally:
            node.destroy_client(client)

    def get(names):
        response = call('get_parameters', GetParameters, GetParameters.Request(names=list(names)))
        return {key: parameter_value_to_python(value) for key, value in zip(names, response.values)}

    def trigger(name):
        result = call(name, Trigger, Trigger.Request())
        if not result.success:
            raise RuntimeError(f'OAK-D {name} failed: {result.message}')

    def apply(values):
        trigger('stop_camera')
        try:
            params = [Parameter(name, value=value).to_parameter_msg() for name, value in values.items()]
            result = call('set_parameters_atomically', SetParametersAtomically,
                          SetParametersAtomically.Request(parameters=params))
            if not result.result.successful:
                raise RuntimeError(f'OAK-D rejected settings: {result.result.reason}')
        finally:
            trigger('start_camera')

    rgb_settings = {}
    if rgb_fps is not None:
        rgb_settings['rgb.i_fps'] = rgb_fps
    if rgb_preview_size is not None:
        rgb_settings.update({f'rgb.i_preview_{dimension}': rgb_preview_size
                             for dimension in ('size', 'width', 'height')})
    if rgb_settings:
        current = get(rgb_settings)
        missing = [name for name in rgb_settings if current.get(name) is None]
        if missing:
            raise RuntimeError(f'OAK-D does not expose {", ".join(missing)}')
        changes = {name: value for name, value in rgb_settings.items() if current[name] != value}
        if changes:
            apply(changes)
            if get(rgb_settings) != rgb_settings:
                raise RuntimeError(f'OAK-D did not retain the configured RGB settings: {rgb_settings}')
        print(f'OAK-D RGB settings verified: {rgb_settings}')
        return

    mode = 'camera.i_pipeline_type'
    if get([mode]).get(mode) != 'RGBD':
        apply({mode: 'RGBD'})
    if get(STEREO) != STEREO:
        apply(STEREO)
    print('OAK-D RGBD configured at 640x400 stereo depth. Verify the live stream before starting.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rgb-fps', type=float, help='Set only the RGB frame rate instead of enabling stereo')
    parser.add_argument('--rgb-preview-size', type=int, help='Set the square RGB preview width and height')
    args = parser.parse_args(remove_ros_args()[1:])
    if args.rgb_fps is not None and (not math.isfinite(args.rgb_fps) or args.rgb_fps <= 0):
        parser.error('--rgb-fps must be positive and finite')
    if args.rgb_preview_size is not None and args.rgb_preview_size <= 0:
        parser.error('--rgb-preview-size must be positive')
    rclpy.init()
    node = rclpy.create_node('r32_configure_oakd')
    try:
        configure(node, rgb_fps=args.rgb_fps, rgb_preview_size=args.rgb_preview_size)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
