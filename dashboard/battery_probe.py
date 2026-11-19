"""Read battery and dock sensors locally on the robot for a dashboard SSH fallback."""
import json
import time

import rclpy
from irobot_create_msgs.msg import DockStatus
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState

rclpy.init()
node = rclpy.create_node('dashboard_battery_probe')
data = {}


def battery(message):
    data['battery'] = dict(percentage=message.percentage, voltage=message.voltage,
                          current=message.current, status=message.power_supply_status,
                          age=max(0., time.time()-message.header.stamp.sec-message.header.stamp.nanosec/1e9))


def dock(message):
    data['dock'] = dict(docked=message.is_docked,
                       age=max(0., time.time()-message.header.stamp.sec-message.header.stamp.nanosec/1e9))


node.create_subscription(BatteryState, '/_do_not_use/battery_state', battery, qos_profile_sensor_data)
node.create_subscription(DockStatus, '/_do_not_use/dock_status', dock, qos_profile_sensor_data)
deadline = time.monotonic()+12
while time.monotonic() < deadline and ('battery' not in data or 'dock' not in data):
    rclpy.spin_once(node, timeout_sec=.2)
print(json.dumps(data), flush=True)
node.destroy_node()
rclpy.shutdown()
