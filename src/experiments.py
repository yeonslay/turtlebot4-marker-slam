"""Reproducible trial configuration, progress and offline evaluation."""
import argparse
import csv
import hashlib
import json
import math
import copy
from pathlib import Path
import random
import shutil

import yaml


SIMULATION_MISSION_OVERRIDES = {'duration': 600.0, 'mission_time_source': 'ros'}
SIMULATION_WALL_TIMEOUT = 1900


def saved_result_evaluation(root,status):
    """Check the delivered map and marker coordinates, without full-map thresholds."""
    if not status or not status.get('run_id'):
        return dict(passed=False,reason='missing_status')
    roots = [Path(root)/name/status['run_id'] for name in ('mission_results','simulation_results','')]
    manifests = [p/'latest.json' for p in roots if (p/'latest.json').is_file()]
    if not manifests:
        return dict(passed=False,reason='missing_snapshot')
    manifest = json.loads(manifests[0].read_text())
    snapshot = manifests[0].parent/manifest['snapshot']
    required = ['map.pgm','map.yaml','markers.csv']
    if not all((snapshot/name).is_file() for name in required):
        return dict(passed=False,reason='missing_map_or_markers')
    metadata = yaml.safe_load((snapshot/'map.yaml').read_text())
    pgm = (snapshot/'map.pgm').read_bytes().split(b'\n',3)
    map_ok = (manifest['frame']=='map' and manifest['map_saved']
              and metadata['resolution']>0 and metadata['image']=='map.pgm'
              and len(pgm)==4 and pgm[0]==b'P5' and pgm[2]==b'255')
    if map_ok:
        width,height = map(int,pgm[1].split())
        map_ok = width>0 and height>0 and len(pgm[3])==width*height and 254 in pgm[3] and 0 in pgm[3]
    with (snapshot/'markers.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {r['id']:r for r in status['targets'] if r['confirmed']}
    markers_ok = len(rows)==len(expected) and {int(r['id']) for r in rows}==set(expected)
    if markers_ok:
        markers_ok = all(math.hypot(float(r['x'])-expected[int(r['id'])]['x'],
                                   float(r['y'])-expected[int(r['id'])]['y'])<1e-5 for r in rows)
    final = manifest['status']['state']=='FINISHED' and manifest['status']['stop_confirmed']
    return dict(passed=bool(map_ok and markers_ok and final),map_saved=bool(map_ok),
                markers_saved=markers_ok,final_snapshot=final,snapshot=str(snapshot))


def fixed_frame_evaluation(data,scene):
    """Use the saved start frame for marker coordinates, just as for the map."""
    result = copy.deepcopy(data)
    alignment = data['world_to_map_at_start']
    matrix,translation = alignment['matrix'],alignment['translation']
    expected = {t['id']:t for t in scene['targets']}
    errors = {}
    for record in data['status']['targets']:
        if not record['confirmed'] or record['id'] not in expected:
            continue
        target = expected[record['id']]
        point = [target['x']-.004*math.cos(target['yaw']),target['y']-.004*math.sin(target['yaw'])]
        truth = [sum(matrix[i][j]*point[j] for j in range(2))+translation[i] for i in range(2)]
        errors[str(record['id'])] = math.hypot(truth[0]-record['x'],truth[1]-record['y'])
    result.setdefault('end_pose_aligned_position_errors_m',data.get('position_errors_m',{}))
    result['position_errors_m'] = errors
    result['marker_alignment'] = 'fixed_at_start'
    accurate = len(errors)==len(expected) and bool(errors) and max(errors.values())<.5
    result['marker_evaluation'] = 'pass' if data['ids_correct'] and data['all_approached'] and data['stopped'] and accurate else 'fail'
    result['evaluation'] = 'pass' if result['marker_evaluation']=='pass' and data.get('map_quality',{}).get('passed') else 'fail'
    return result


def reassess():
    for original in Path('run/tuning_validation').glob('*/simulation_evaluation.json'):
        data = json.loads(original.read_text())
        scene = json.loads((original.parent/'scene.json').read_text())
        revised = fixed_frame_evaluation(data,scene)
        revised['reevaluated_from'] = original.name
        (original.parent/'evaluation_fixed_frame.json').write_text(json.dumps(revised,indent=2))


def prepare(label,seed=None):
    if Path('run/HANDOFF_PAUSE').exists():
        raise SystemExit('Experiments paused for handoff: remove run/HANDOFF_PAUSE when ready to resume.')
    matrix = yaml.safe_load(Path('resources/experiments.yaml').read_text())
    settings = dict(matrix['trials'][label])
    if seed is not None:
        settings['seed'] = seed
        label = f'{label}_s{seed}'
    settings['mission'] = {**settings.get('mission',{}),**SIMULATION_MISSION_OVERRIDES}
    settings['wall_timeout'] = max(SIMULATION_WALL_TIMEOUT,int(settings.get('wall_timeout',SIMULATION_WALL_TIMEOUT)))
    output = Path(matrix['output'])/label
    output.mkdir(parents=True,exist_ok=False)
    simulation = yaml.safe_load(Path(settings.get('simulation_config','resources/simulation.yaml')).read_text())
    scene = simulation['scenes'][simulation['scenario']]
    if scene.get('randomization',{}).get('enabled',False):
        scene['randomization'].update(seed=settings['seed'],wall_marker_count=settings['wall_marker_count'])
        # Optional layout randomization: relocate_obstacles, obstacle_yaw_jitter,
        # extra_obstacles, marker_scale (see sim_world.randomize_layout).
        scene['randomization'].update(settings.get('randomization',{}))
    jitter = settings.get('obstacle_jitter',0.)
    rng = random.Random(settings.get('seed',0))
    for body in scene['obstacles']:
        if jitter:
            body['x'] += rng.uniform(-jitter,jitter)
            body['y'] += rng.uniform(-jitter,jitter)
    # mission_config validates a deployment preset itself (for example the
    # hardware YAML) instead of rebuilding its parameters on top of mission.yaml.
    mission = yaml.safe_load(Path(settings.get('mission_config','resources/mission.yaml')).read_text())
    if 'mission_config' not in settings:
        mission['mission']['ros__parameters']['finish_on_all_approached'] = False
    mission['mission']['ros__parameters'].update(settings['mission'])
    mission.setdefault('navigation_tuning',{'ros__parameters':{}})['ros__parameters'].update(settings.get('navigation',{}))
    mission['slam_tuning'] = {'ros__parameters':settings.get('slam',{})}
    (output/'simulation.yaml').write_text(yaml.safe_dump(simulation,sort_keys=False))
    (output/'mission.yaml').write_text(yaml.safe_dump(mission,sort_keys=False))
    source = output/'source'
    source.mkdir()
    files = [*Path('src').glob('*.py'),*Path('script').glob('*.sh'),Path('resources/mission.launch.py')]
    hashes = {}
    for path in files:
        shutil.copy2(path,source/path.name)
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output/'manifest.json').write_text(json.dumps(dict(label=label,settings=settings,source_sha256=hashes),indent=2))
    print(output)


def progress(label):
    output = Path('run/tuning_validation')/label
    trace = output/'simulation_trace.jsonl'
    if not trace.exists():
        print(label,'waiting for evaluator',flush=True)
        return
    lines = trace.read_text().rsplit('\n',1)[0].splitlines()
    if not lines:
        print(label,'waiting for mission start',flush=True)
        return
    sample = json.loads(lines[-1])
    maps = (output/'map_progress.jsonl').read_text().rsplit('\n',1)[0].splitlines()
    quality = json.loads(maps[-1]) if maps else {}
    status_files = list((output/'mission_results').glob('*/status.json'))
    status = json.loads(status_files[-1].read_text()) if status_files else {}
    print(json.dumps(dict(trial=label,seconds=round(sample['elapsed']),state=sample['state'],
          time_source=sample.get('time_source','steady'),wall_seconds=round(sample.get('elapsed_wall',sample['elapsed'])),
          recoveries=status.get('near_goal_recoveries',0),
          ids=sample.get('confirmed_ids',[]),goal=sample.get('goal'),
          floor_pct=round(100*quality.get('correct_free_floor_fraction',0),2),
          boundary_pct=round(100*quality.get('boundary_recall_015m',0),2))),flush=True)


def report():
    root = Path('run/tuning_validation')
    rows = []
    for result in sorted(root.glob('*/simulation_evaluation.json')):
        revised = result.parent/'evaluation_fixed_frame.json'
        data = json.loads((revised if revised.exists() else result).read_text())
        scene = json.loads((result.parent/'scene.json').read_text())
        actual = {r['id'] for r in data['status']['targets'] if r['confirmed']}
        approached = {r['id'] for r in data['status']['targets'] if r['confirmed'] and r['approached']}
        walls = {r['id'] for r in scene['targets'] if r['attached_to'].startswith('wall_')}
        expected = {r['id'] for r in scene['targets']}
        metrics = data.get('map_quality',{})
        saved = saved_result_evaluation(result.parent,data['status'])
        task_pass = data['ids_correct'] and data['all_approached'] and data['stopped'] and saved['passed']
        log = result.parent/'mission.log'
        errors = data.get('position_errors_m',{})
        rows.append(dict(trial=result.parent.name,run_id=data['status']['run_id'],seed=scene.get('seed'),wall_targets=len(walls),
            found=len(actual&expected),approached=len(approached&expected),false_ids=sorted(actual-expected),
            walls_found=len(actual&walls),floor_pct=round(100*metrics.get('correct_free_floor_fraction',0),3),
            boundary_pct=round(100*metrics.get('boundary_recall_015m',0),3),
            boundary_precision_pct=round(100*metrics.get('boundary_precision_015m',0),3),
            map_pass=metrics.get('passed',False),seconds=round(data['status']['elapsed'],3),
            time_source=data['status'].get('time_source','steady'),
            wall_seconds=round(data['status'].get('elapsed_wall',data['status']['elapsed']),3),
            distance_m=round(data['sampled_path_length_m'],2),bumper_events=data['bumper_events'],
            zero_reachable_samples=data.get('zero_reachable_samples',0),
            near_goal_recoveries=data['status'].get('near_goal_recoveries',0),
            stationary_goal_cancellations=data['status'].get('stationary_goal_cancellations',0),
            progress_failures=log.read_text().count('Failed to make progress') if log.exists() else None,
            max_marker_error_m=round(max(errors.values()),3) if errors else None,
            stopped=data['stopped'],evaluation=data['evaluation'],
            task_evaluation='pass' if task_pass else 'fail',saved_result_pass=saved['passed']))
    (root/'comparison.json').write_text(json.dumps(rows,indent=2))
    if rows:
        with (root/'comparison.csv').open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(rows,indent=2))


def clear_scene_segment(scene,start,end):
    """Offline line-of-sight against oriented obstacle and partition footprints."""
    for body in scene['obstacles']+scene['partitions']:
        c,s = math.cos(body['yaw']),math.sin(body['yaw'])
        dx,dy = start[0]-body['x'],start[1]-body['y']
        vx,vy = end[0]-start[0],end[1]-start[1]
        lower,upper = 0.,1.
        for origin,direction,half in ((c*dx+s*dy,c*vx+s*vy,body['sx']/2),
                                      (-s*dx+c*dy,-s*vx+c*vy,body['sy']/2)):
            if abs(direction)<1e-10:
                if abs(origin)>half:
                    lower,upper = 1.,0.
                    break
            else:
                a,b = sorted(((-half-origin)/direction,(half-origin)/direction))
                lower,upper = max(lower,a),min(upper,b)
        if lower<=upper:
            return False
    return True


def target_face_exposure(samples,scene,max_range):
    """Offline truth-only diagnostics; geometric visibility does not imply detection."""
    exposures = {}
    for tag in scene['targets']:
        nx,ny = -math.cos(tag['yaw']),-math.sin(tag['yaw'])
        nearest,frontal = math.inf,math.inf
        first_range,first_heading = None,None
        first_visible = None
        visible_seconds = 0.
        for index,sample in enumerate(samples):
            x,y = sample['x']-tag['x'],sample['y']-tag['y']
            distance = math.hypot(x,y)
            nearest = min(nearest,distance)
            incidence = (x*nx+y*ny)/max(distance,.001)
            if incidence <= .45:
                continue
            frontal = min(frontal,distance)
            if distance <= .4 or distance >= max_range*incidence:
                continue
            elapsed = round(sample['elapsed'],1)
            if first_range is None:
                first_range = elapsed
            if 'yaw' in sample:
                angle = math.atan2(-y,-x)-sample['yaw']
                if abs(math.atan2(math.sin(angle),math.cos(angle)))<.5:
                    if first_heading is None:
                        first_heading = elapsed
                    if clear_scene_segment(scene,[sample['x'],sample['y']],
                                           [tag['x']+.10*nx,tag['y']+.10*ny]):
                        if first_visible is None:
                            first_visible = elapsed
                        if index+1<len(samples):
                            visible_seconds += max(0.,samples[index+1]['elapsed']-sample['elapsed'])
        exposures[tag['id']] = dict(box=tag['attached_to'],nearest_m=round(nearest,2),
            nearest_frontal_m=round(frontal,2) if math.isfinite(frontal) else None,
            first_front_range_seconds=first_range,first_camera_heading_seconds=first_heading,
            first_unoccluded_view_seconds=first_visible,
            unoccluded_view_seconds=round(visible_seconds,1))
    return exposures


def analyze():
    rows = []
    for trace in sorted(Path('run/tuning_validation').glob('*/simulation_trace.jsonl')):
        if not (trace.parent/'simulation_evaluation.json').exists():
            continue
        samples = [json.loads(line) for line in trace.read_text().splitlines()]
        scene = json.loads((trace.parent/'scene.json').read_text())
        params = yaml.safe_load((trace.parent/'mission.yaml').read_text())['mission']['ros__parameters']
        exposures = target_face_exposure(samples,scene,params.get('camera_observation_range',2.2))
        states,segments = {},[]
        previous_goal = None
        for sample,next_sample in zip(samples,samples[1:]):
            dt = max(0.,next_sample['elapsed']-sample['elapsed'])
            states[sample['state']] = states.get(sample['state'],0.)+dt
            goal = sample.get('goal')
            if goal != previous_goal:
                segments.append(dict(goal=goal,start_seconds=sample['elapsed'],seconds=0.))
                previous_goal = goal
            if segments:
                segments[-1]['seconds'] += dt
        maps = [json.loads(line) for line in (trace.parent/'map_progress.jsonl').read_text().splitlines()]
        rows.append(dict(trial=trace.parent.name,state_seconds={k:round(v,1) for k,v in states.items()},
            long_goal_segments=[dict(s,seconds=round(s['seconds'],1)) for s in segments if s['seconds']>=30.],
            box_corner_goals=sum((s['goal'] or {}).get('kind')=='corner' for s in segments),
            box_priority_goals=len({(s['goal']['x'],s['goal']['y'],s['goal']['yaw'])
                for s in samples if s.get('goal') and s.get('planning',{}).get('box_view_priority')}),
            camera_heading_logged='yaw' in samples[0],
            target_face_exposure=exposures,
            box_face_exposure={k:v for k,v in exposures.items() if not v['box'].startswith('wall_')},
            first_map_pass_seconds=next((round(m['elapsed'],1) for m in maps if m['passed']),None),
            reused_route_goals=len({(round(s['goal']['x'],2),round(s['goal']['y'],2),round(s['goal']['yaw'],2))
                for s in samples if s.get('goal') and s.get('planning',{}).get('route_reused')}),
            last_planning=samples[-1].get('planning',{})))
    Path('run/tuning_validation/failure_analysis.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(rows,indent=2))


def select():
    matrix = yaml.safe_load(Path('resources/experiments.yaml').read_text())
    root = Path(matrix['output'])
    rows = {r['trial']:r for r in json.loads((root/'comparison.json').read_text())}
    groups = {}
    for name,labels in matrix['groups'].items():
        if not all(label in rows for label in labels):
            continue
        data = [rows[label] for label in labels]
        safe = all(r['stopped'] and not r['false_ids'] and r['bumper_events']==0 for r in data)
        score = [sum(r['evaluation']=='pass' for r in data),sum(r['found'] for r in data),
                 sum(r['approached'] for r in data),sum(r['map_pass'] for r in data),
                 -sum(r['progress_failures'] for r in data)]
        groups[name] = dict(trials=labels,eligible=safe,score=score)
    eligible = [name for name,g in groups.items() if g['eligible']]
    best = max(eligible,key=lambda name:groups[name]['score']) if eligible else None
    result = dict(priority=['complete_trials','found','approached','map_pass','negative_progress_failures'],
                  groups=groups,selected=best)
    (root/'optimization_selection.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','progress','report','reassess','analyze','select'])
    parser.add_argument('label',nargs='?')
    parser.add_argument('--seed',type=int,help='Override the prepare seed and suffix the run directory')
    args = parser.parse_args()
    if args.seed is not None and (args.command != 'prepare' or args.seed < 0):
        parser.error('--seed requires prepare and a nonnegative integer')
    if args.command == 'prepare':
        prepare(args.label,args.seed)
    elif args.command == 'progress':
        progress(args.label)
    elif args.command == 'reassess':
        reassess()
    elif args.command == 'analyze':
        analyze()
    elif args.command == 'select':
        select()
    else:
        report()
