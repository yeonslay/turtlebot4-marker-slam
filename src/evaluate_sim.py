"""Evaluate simulator output against test-room truth, never fed to mission logic."""
import json
import math
from pathlib import Path
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from nav_msgs.msg import Odometry, OccupancyGrid
from irobot_create_msgs.msg import HazardDetectionVector
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from osp_project.core import rotation
from osp_project.perception import tf_parts
from osp_project.mission import grid_from_msg, yaw
from osp_project.sim_world import evaluate_map
from osp_project.storage import atomic_write
from osp_project.experiments import fixed_frame_evaluation, saved_result_evaluation


class Evaluation(Node):
    def __init__(self,output='run'):
        super().__init__('osp_sim_evaluation')
        self.status = None
        self.odom,self.truth = None,None
        self.hazard_messages = 0
        self.bumper_events = 0
        self.bumper_active = False
        self.monitor_from_start = False
        self.path_length = 0.0
        self.previous_position = None
        self.world_from_odom = None
        self.world_to_map = None
        self.initial_truth_xy = None
        self.grid = None
        self.scene = json.loads(Path('run/simulation/scene.json').read_text())
        self.output = Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        (self.output/'scene.json').write_text(json.dumps(self.scene,indent=2))
        self.target_times = {}
        self.last_map_sample = -30.
        self.map_progress = (self.output/'map_progress.jsonl').open('w')
        self.trace = (self.output/'simulation_trace.jsonl').open('w')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer,self)
        self.create_subscription(String,'/osp/status',self.on_status,
                                 QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Odometry,'/odom',self.on_odom,qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid,'/map',self.on_map,
                                 QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Odometry,'/sim_ground_truth_pose',self.on_truth,qos_profile_sensor_data)
        self.create_subscription(HazardDetectionVector,'/hazard_detection',self.on_hazards,qos_profile_sensor_data)
        self.create_timer(.2,self.sample)

    def on_status(self,msg):
        self.status = json.loads(msg.data)
        for record in self.status['targets']:
            timing = self.target_times.setdefault(str(record['id']),{})
            if record['confirmed']:
                timing.setdefault('confirmed_seconds',self.status['elapsed'])
                timing.setdefault('confirmed_wall_seconds',self.status.get('elapsed_wall',self.status['elapsed']))
            if record['approached']:
                timing.setdefault('approached_seconds',self.status['elapsed'])
                timing.setdefault('approached_wall_seconds',self.status.get('elapsed_wall',self.status['elapsed']))
        if self.status['state'] == 'READY':
            self.monitor_from_start = True

    def on_odom(self,msg):
        self.odom = msg.pose.pose

    def on_map(self,msg):
        self.grid = grid_from_msg(msg)

    def on_truth(self,msg):
        self.truth = msg.pose.pose

    def on_hazards(self,msg):
        if self.status is None or self.status['state'] in ('READY','FINISHED'):
            return
        self.hazard_messages += 1
        active = any(d.type == d.BUMP for d in msg.detections)
        if active and not self.bumper_active:
            self.bumper_events += 1
        self.bumper_active = active

    def sample(self):
        if self.status is not None and self.status['state'] == 'READY' and self.truth is not None and self.odom is not None:
            if self.world_from_odom is None:
                tq,oq = self.truth.orientation,self.odom.orientation
                matrix = rotation([tq.x,tq.y,tq.z,tq.w]) @ rotation([oq.x,oq.y,oq.z,oq.w]).T
                tp,op = self.truth.position,self.odom.position
                self.world_from_odom = (matrix,np.array([tp.x,tp.y,tp.z])-matrix @ [op.x,op.y,op.z])
            if self.world_to_map is None and self.buffer.can_transform('map','base_link',Time()):
                tf = tf_parts(self.buffer.lookup_transform('map','base_link',Time()))
                q,p = self.truth.orientation,self.truth.position
                matrix = rotation(tf[1]) @ rotation([q.x,q.y,q.z,q.w]).T
                translation = np.asarray(tf[0])-matrix @ [p.x,p.y,p.z]
                self.world_to_map = (matrix[:2,:2],translation[:2])
                self.initial_truth_xy = [p.x,p.y]
        if self.status is None or self.truth is None or self.status['state'] in ('READY','FINISHED'):
            return
        p = self.truth.position
        if self.grid is not None and self.world_to_map is not None and self.status['elapsed']-self.last_map_sample >= 30:
            metrics,_ = evaluate_map(self.grid,self.scene,*self.world_to_map,self.initial_truth_xy)
            self.map_progress.write(json.dumps(dict(elapsed=self.status['elapsed'],**metrics))+'\n')
            self.map_progress.flush()
            self.last_map_sample = self.status['elapsed']
        if self.previous_position is not None:
            self.path_length += math.hypot(p.x-self.previous_position[0],p.y-self.previous_position[1])
        self.previous_position = [p.x,p.y]
        self.trace.write(json.dumps(dict(elapsed=self.status['elapsed'],state=self.status['state'],
            elapsed_wall=self.status.get('elapsed_wall',self.status['elapsed']),
            time_source=self.status.get('time_source','steady'),
            x=p.x,y=p.y,yaw=yaw(self.truth.orientation),bumper_active=self.bumper_active,goal=self.status.get('goal'),
            observed_views=self.status.get('observed_views'),transit_views=self.status.get('transit_views',0),
            camera_observed_surfaces=self.status.get('camera_observed_surfaces',0),
            rgb_candidate=self.status.get('rgb_candidate'),
            rgb_candidate_activations=self.status.get('rgb_candidate_activations',0),
            measurement_pose=self.status.get('measurement_pose'),
            final_measurement=self.status.get('final_measurement'),
            rgb_reacquisitions=self.status.get('rgb_reacquisitions',0),
            rgb_end_reason=self.status.get('rgb_end_reason'),
            planning=self.status.get('planning'),
            confirmed_ids=[r['id'] for r in self.status['targets'] if r['confirmed']]))+'\n')
        self.trace.flush()


def main(output='run',wall_timeout=720.):
    rclpy.init(args=[])
    output = Path(output)
    node = Evaluation(output)
    deadline = time.monotonic()+wall_timeout
    finished_since = None
    while time.monotonic() < deadline:
        rclpy.spin_once(node,timeout_sec=.1)
        if node.status is not None and node.status['state'] == 'FINISHED':
            if finished_since is None:
                finished_since = time.monotonic()
            if time.monotonic()-finished_since >= 8:
                break
    data = dict(status=node.status,position_errors_m={},evaluation='not_ready',target_times=node.target_times)
    node.trace.close()
    node.map_progress.close()
    if node.grid is not None and node.world_to_map is not None:
        data['map_quality'],arrays = evaluate_map(node.grid,node.scene,*node.world_to_map,node.initial_truth_xy)
        data['world_to_map_at_start'] = dict(matrix=node.world_to_map[0].tolist(),translation=node.world_to_map[1].tolist())
        np.savez_compressed(output/'map_evaluation.npz',**arrays)
        plot_map_quality(arrays,node.scene,data['map_quality'],output)
    samples = [json.loads(line) for line in (output/'simulation_trace.jsonl').read_text().splitlines()]
    inspection_goals = {(round(s['goal']['x'],2),round(s['goal']['y'],2),round(s['goal']['yaw'],2))
        for s in samples if s.get('goal') and s['goal']['kind'] in ('inspect','corner')}
    data['unique_inspection_goals'] = len(inspection_goals)
    data['zero_reachable_samples'] = sum(s.get('planning',{}).get('reachable_cells') == 0 for s in samples)
    data['connected_tight_start_samples'] = sum(s.get('planning',{}).get('start_meets_clearance') is False
        and s.get('planning',{}).get('reachable_cells',0) > 0 for s in samples)
    data.update(monitor_from_start=node.monitor_from_start,
                sampled_path_length_m=node.path_length,
                bumper_events=node.bumper_events,hazard_messages=node.hazard_messages)
    if node.status is not None:
        records = [r for r in node.status['targets'] if r['confirmed']]
        scene = node.scene
        data['scenario'] = scene['name']
        data['scene_seed'] = scene.get('seed')
        expected = {t['id']:[t['x']-.004*math.cos(t['yaw']),t['y']-.004*math.sin(t['yaw']),0.]
                    for t in scene['targets']}
        ids_ok = {r['id'] for r in records} == set(expected)
        finished = node.status['state'] == 'FINISHED' and node.status['stop_confirmed']
        approach = ids_ok and all(r['approached'] for r in records)
        data.update(ids_correct=ids_ok,all_approached=approach,stopped=finished)
        if node.odom is not None and node.truth is not None:
            offset = math.hypot(node.odom.position.x-node.truth.position.x,
                                node.odom.position.y-node.truth.position.y)
            data['odom_truth_translation_difference_m'] = offset
            if node.world_from_odom is not None:
                matrix,translation = node.world_from_odom
                op,tp = node.odom.position,node.truth.position
                data['odometry_position_error_m'] = float(np.linalg.norm(
                    (matrix @ [op.x,op.y,op.z]+translation-np.array([tp.x,tp.y,tp.z]))[:2]))
            if node.buffer.can_transform('map','base_link',Time()):
                # Wheel odometry is not world truth. Register the two frames using
                # the stopped robot's actual simulator pose and its SLAM pose.
                tf = tf_parts(node.buffer.lookup_transform('map','base_link',Time()))
                q,p = node.truth.orientation,node.truth.position
                matrix = rotation(tf[1]) @ rotation([q.x,q.y,q.z,q.w]).T
                translation = np.asarray(tf[0])-matrix @ [p.x,p.y,p.z]
                for record in records:
                    if record['id'] in expected:
                        truth = (matrix @ expected[record['id']]+translation)[:2]
                        error = float(np.linalg.norm(truth-[record['x'],record['y']]))
                        data['position_errors_m'][record['id']] = error
        # 0.5m is a project test threshold, NOT an instructor-provided tolerance.
        errors = data['position_errors_m']
        accurate = len(errors) == len(expected) and max(errors.values()) < .5
        data['marker_evaluation'] = 'pass' if ids_ok and finished and approach and accurate else 'fail'
        data['evaluation'] = 'pass' if data['marker_evaluation']=='pass' and data.get('map_quality',{}).get('passed') else 'fail'
        if 'world_to_map_at_start' in data:
            data = fixed_frame_evaluation(data,scene)
        data['saved_result'] = saved_result_evaluation(output,node.status)
        task_pass = ids_ok and finished and approach and data['saved_result']['passed']
        data['task_evaluation'] = 'pass' if task_pass else 'fail'
    plot_trace(output)
    atomic_write(output/'simulation_evaluation.json',json.dumps(data,indent=2).encode())
    print(json.dumps(data,indent=2))
    node.destroy_node()
    rclpy.shutdown()
    return 0 if data.get('task_evaluation') == 'pass' else 1


def plot_trace(output='run'):
    """Plot measured Gazebo trajectory against scene geometry after a trial."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    output = Path(output)
    scene_file = output/'scene.json'
    scene = json.loads((scene_file if scene_file.exists() else Path('run/simulation/scene.json')).read_text())
    samples = [json.loads(line) for line in (output/'simulation_trace.jsonl').read_text().splitlines()]
    width,length = scene['room_size']
    fig,ax = plt.subplots(figsize=(9,11 if length > width else 9))
    ax.set(xlim=(-width/2-.3,width/2+.3),ylim=(-length/2-.3,length/2+.3),
           xlabel='World x (m): east +',ylabel='World y (m): north +',
           title=f"{scene['name']}: measured robot trajectory",aspect='equal')
    ax.plot(np.array([-1,1,1,-1,-1])*width/2,np.array([-1,-1,1,1,-1])*length/2,color='#637580',lw=8)
    for category,color in [('partitions','#b1a181'),('obstacles','#5e89bd')]:
        for body in scene[category]:
            corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[body['sx']/2,body['sy']/2]
            c,s = math.cos(body['yaw']),math.sin(body['yaw'])
            corners = corners @ np.array([[c,s],[-s,c]])+[body['x'],body['y']]
            ax.add_patch(Polygon(corners,color=color))
    for target in scene['targets']:
        ax.scatter(target['x'],target['y'],marker='s',color='#252525',s=90)
        ax.annotate(f"ID {target['id']}",(target['x'],target['y']),xytext=(7,8),textcoords='offset points')
    if samples:
        ax.plot([s['x'] for s in samples],[s['y'] for s in samples],color='#c52c45',lw=2,label='Measured path')
        ax.scatter(samples[0]['x'],samples[0]['y'],color='#288554',s=80,label='Start',zorder=4)
        ax.scatter(samples[-1]['x'],samples[-1]['y'],color='#c52c45',marker='X',s=100,label='Finish',zorder=4)
        ax.legend(loc='lower right')
    ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(output/'simulation_trajectory.png',dpi=160)
    plt.close(fig)


def plot_map_quality(arrays,scene,metrics,output='run'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    width,length = scene['room_size']
    extent = [-width/2,width/2,-length/2,length/2]
    image = np.full((*arrays['truth'].shape,3),.65)
    image[(arrays['estimated']>=0)&(arrays['estimated']<=25)] = [1,1,1]
    image[arrays['estimated']>=65] = [.1,.1,.1]
    fig,axes = plt.subplots(1,2,figsize=(10,10))
    axes[0].imshow(arrays['truth'],origin='lower',extent=extent,cmap='gray_r',vmin=0,vmax=100)
    axes[0].set_title('Simulator reference (evaluation only)')
    axes[1].imshow(image,origin='lower',extent=extent)
    axes[1].set_title('SLAM aligned at start\nGray: unknown, black: occupied')
    for ax in axes:
        ax.set(xlabel='World x (m)',ylabel='World y (m)',aspect='equal')
    fig.suptitle(f"Correct free floor: {metrics['correct_free_floor_fraction']:.3%} | "
                 f"Boundary recall (0.15m): {metrics['boundary_recall_015m']:.1%}")
    fig.tight_layout()
    fig.savefig(Path(output)/'map_completeness.png',dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',default='run')
    parser.add_argument('--wall-timeout',type=float,default=720.)
    args = parser.parse_args()
    raise SystemExit(main(args.output,args.wall_timeout))
