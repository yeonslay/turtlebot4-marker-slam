"""RViz markers, raw evidence log and periodic/final consistent snapshots."""
import json
from pathlib import Path
import time

import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from osp_project.mission import grid_from_msg
from osp_project.storage import atomic_write, save_snapshot


class Recorder(Node):
    def __init__(self):
        super().__init__('recorder')
        self.declare_parameter('output_directory','run')
        self.declare_parameter('snapshot_interval',30.0)
        self.declare_parameter('map_topic','/map')
        self.declare_parameter('record_drive_evidence',False)
        self.declare_parameter('require_depth_evidence',True)
        self.drive_evidence = None
        if self.get_parameter('record_drive_evidence').value:
            from osp_project.drive_evidence import DriveEvidence
            self.drive_evidence = DriveEvidence(self,self.get_parameter('require_depth_evidence').value)
        self.root = Path(self.get_parameter('output_directory').value).expanduser().resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        # Fail at startup, before movement is allowed, if the directory is unwritable.
        probe = self.root/'.write_probe'
        probe.write_text('ok')
        probe.unlink()
        self.directory = None
        self.grid,self.status = None,None
        self.last_save = 0.0
        self.saved_signature = None
        self.last_plan_sequence = None
        latched = QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.markers = self.create_publisher(MarkerArray,'/osp/markers',latched)
        self.ready = self.create_publisher(String,'/osp/recorder_ready',10)
        self.create_subscription(OccupancyGrid,self.get_parameter('map_topic').value,self.on_map,latched)
        self.create_subscription(String,'/osp/status',self.on_status,latched)
        self.create_subscription(String,'/osp/observations',self.on_observations,10)
        self.create_timer(.5,self.tick)

    def on_map(self,msg):
        if msg.header.frame_id == 'map':
            self.grid = grid_from_msg(msg)

    def on_observations(self,msg):
        if self.directory is not None and self.status['state'] != 'FINISHED':
            with (self.directory/'observations.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(msg.data+'\n')

    def on_status(self,msg):
        status = json.loads(msg.data)
        if status['run_id'] is None:
            return
        if self.directory is None:
            self.directory = self.root/status['run_id']
            self.directory.mkdir(exist_ok=True)
            for name in ('effective_nav2.yaml','effective_slam.yaml','effective_mission.yaml'):
                source = self.root/name
                if source.is_file():
                    atomic_write(self.directory/name,source.read_bytes())
            self.get_logger().info(f'Results: {self.directory}')
        previous_state = None if self.status is None else self.status['state']
        self.status = status
        if self.drive_evidence is not None:
            self.drive_evidence.on_status(self.directory,msg,status['state'])
        planning=status.get('planning',{})
        sequence=planning.get('plan_sequence')
        if sequence is not None and sequence!=self.last_plan_sequence:
            with (self.directory/'planning.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(dict(elapsed=status['elapsed'],**planning))+'\n')
            self.last_plan_sequence=sequence
        if previous_state != status['state']:
            with (self.directory/'events.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(status)+'\n')
        self.publish_markers()
        signature = (status['state'] in ('FINISHING','FINISHED'),status['stop_confirmed'],
                     tuple((r['id'],r['confirmed'],r['approached']) for r in status['targets']))
        if signature != self.saved_signature:
            self.save()
            self.saved_signature = signature

    def publish_markers(self):
        array = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        array.markers.append(clear)
        for record in self.status['targets']:
            if not record['confirmed']:
                continue
            for label in (False,True):
                marker = Marker()
                marker.header.frame_id = 'map'
                marker.header.stamp = self.get_clock().now().to_msg()
                marker.ns = 'id' if label else 'target'
                marker.id = record['id']
                marker.type = Marker.TEXT_VIEW_FACING if label else Marker.SPHERE
                marker.action = Marker.ADD
                marker.pose.position.x,marker.pose.position.y = record['x'],record['y']
                marker.pose.position.z = .45 if label else .1
                marker.pose.orientation.w = 1.0
                marker.scale.x = marker.scale.y = .18
                marker.scale.z = .25 if label else .18
                marker.color.a = 1.0
                marker.color.g = 1.0
                marker.color.r = 0.0 if record['approached'] else 1.0
                marker.text = str(record['id'])
                array.markers.append(marker)
        self.markers.publish(array)

    def save(self):
        snapshot = save_snapshot(self.directory,self.grid,self.status['targets'],self.status)
        self.last_save = time.monotonic()
        atomic_write(self.directory/'status.json',json.dumps(self.status,indent=2).encode())
        self.get_logger().info(f'Saved {snapshot}')

    def tick(self):
        if self.drive_evidence is not None and self.drive_evidence.failed:
            self.ready.publish(String(data='failed'))
        elif self.drive_evidence is None or self.drive_evidence.ready():
            self.ready.publish(String(data='ready'))
        if self.status is not None and self.status['state'] != 'FINISHED':
            if time.monotonic()-self.last_save >= self.get_parameter('snapshot_interval').value:
                self.save()


def main(args=None):
    rclpy.init(args=args)
    node = Recorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node.drive_evidence is not None:
            node.drive_evidence.close()
        node.destroy_node()
        rclpy.try_shutdown()
