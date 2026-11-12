"""Enable the r32 stereo stream after a TurtleBot4 reboot, with the robot stopped."""

import rclpy
from rcl_interfaces.srv import GetParameters, SetParametersAtomically
from rclpy.parameter import Parameter, parameter_value_to_python
from std_srvs.srv import Trigger


STEREO = {
    'stereo.i_enable_lazy_publisher': False, 'stereo.i_align_depth': False,
    'left.i_fps': 10., 'right.i_fps': 10.,
    'left.i_resolution': '400P', 'right.i_resolution': '400P',
    'stereo.i_width': 640, 'stereo.i_height': 400,
}


def configure(node):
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

    mode = 'camera.i_pipeline_type'
    if get([mode]).get(mode) != 'RGBD':
        apply({mode: 'RGBD'})
    if get(STEREO) != STEREO:
        apply(STEREO)
    print('OAK-D RGBD configured at 640x400 stereo depth. Verify the live stream before starting.')


if __name__ == '__main__':
    rclpy.init()
    node = rclpy.create_node('r32_enable_oakd_depth')
    try:
        configure(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
