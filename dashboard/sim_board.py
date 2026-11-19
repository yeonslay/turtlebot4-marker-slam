#!/usr/bin/env python3
"""Live board for simulation trials: one card per run, any number of parallel runs.

Reads only what each trial already writes while it runs, under every given root:
  run/tuning_validation/<label>/simulation_trace.jsonl   ground-truth pose, mission state, goal (5 Hz)
  .../scene.json                                          room, obstacles and true markers of that run
  .../map_progress.jsonl                                  SLAM map quality every 30 s
  .../mission_results/<run>/latest.json + snapshot_*/     mission status and the latest SLAM map
  .../simulation_evaluation.json                          final result, once the trial ends
It needs no ROS and no access to the trial containers, so lanes on separate
networks and ROS domains can be watched together. Python standard library only.
This board is for simulation; dashboard/robot_board.py is the real-robot board.

  python3 dashboard/sim_board.py --root ~/yeon/my_campaign      # http://127.0.0.1:8780
"""
import argparse
import hashlib
import json
import math
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

WEB = Path(__file__).with_name('sim_web')
SKIP = {'mission_results', 'drive_bag', 'captures', 'source', 'marker_visibility', 'build', 'install',
        'log', 'pytest_tmp', 'pytest_cache', '.git', 'node_modules', '__pycache__'}
STALE_SECONDS = 30.


def read_lines(path):
    try:
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    except (OSError, ValueError):
        return []


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def map_metadata(path):
    """resolution and origin from a map_server YAML, without needing PyYAML."""
    try:
        text = path.read_text(encoding='utf-8')
    except OSError:
        return None
    resolution = re.search(r'^resolution:\s*([-0-9.eE]+)', text, re.M)
    origin = re.search(r'^origin:\s*\n\s*-\s*([-0-9.eE]+)\s*\n\s*-\s*([-0-9.eE]+)\s*\n\s*-\s*([-0-9.eE]+)', text, re.M)
    inline = re.search(r'^origin:\s*\[([^\]]+)\]', text, re.M)
    if resolution is None or (origin is None and inline is None):
        return None
    values = origin.groups() if origin else inline.group(1).split(',')[:3]
    return dict(resolution=float(resolution.group(1)), origin=[float(v) for v in values])


def scene_geometry(scene):
    """Walls, boxes and true markers of one run, in world coordinates."""
    width, length = scene['room_size']
    west, east, south, north = -width/2, width/2, -length/2, length/2
    outline = [(west, south)]
    if 'south_recess' in scene:
        recess = scene['south_recess']
        back = south-recess['depth']
        outline += [(recess['x_min'], south), (recess['x_min'], back), (recess['x_max'], back), (recess['x_max'], south)]
    outline += [(east, south), (east, north), (west, north)]
    boxes = [dict(name=b.get('name', ''), x=b['x'], y=b['y'], sx=b['sx'], sy=b['sy'], yaw=b.get('yaw', 0.))
             for b in list(scene.get('partitions', []))+list(scene.get('obstacles', []))]
    furniture = scene.get('furniture_layout', {})
    for kind in ('tables', 'chairs'):
        boxes.extend(dict(name=b['name'], x=b['x'], y=b['y'], sx=b['sx'], sy=b['sy'],
                          yaw=b['yaw'], kind=kind) for b in furniture.get(kind, []))
    markers = [dict(id=t['id'], x=t['x'], y=t['y'], yaw=t.get('yaw', 0.), size=t.get('size'),
                    on=t.get('attached_to', '')) for t in scene.get('targets', []) if 'x' in t]
    low_y = min(p[1] for p in outline)
    return dict(outline=outline, boxes=boxes, markers=markers,
                bounds=[west, east, low_y, north], seed=scene.get('seed'))


class Run:
    """Incremental reader of one trial directory."""

    def __init__(self, path, root):
        self.path, self.root = Path(path), Path(root)
        self.id = hashlib.sha1(str(self.path.resolve()).encode()).hexdigest()[:10]
        self.label = self.path.name
        try:
            self.where = self.path.parent.relative_to(self.root).as_posix()
        except ValueError:
            self.where = self.path.parent.as_posix()
        self.lock = threading.Lock()
        self.reset()
        self.duration = 600.
        text = ''
        for name in ('mission.yaml',):
            try:
                text = (self.path/name).read_text(encoding='utf-8')
            except OSError:
                pass
        match = re.search(r'^\s*duration:\s*([0-9.]+)', text, re.M)
        if match:
            self.duration = float(match.group(1))
        self.geometry = None

    def reset(self):
        self.offset, self.partial = 0, b''
        self.points = []      # (t, x, y) every 5 cm or 2 s of mission time
        self.goals = []       # (t, kind, x, y, yaw) in the map frame, one per goal change
        self.events = []      # (t, state) state changes
        self.rate = []        # (elapsed, elapsed_wall) for the real-time factor
        self.first = self.last = None
        self.path_m, self.bumper_events, self.bumper = 0., 0, False
        self.previous_xy = None
        self.confirmed_at = {}
        self.modified = 0.

    def refresh(self):
        trace = self.path/'simulation_trace.jsonl'
        try:
            stat = trace.stat()
        except OSError:
            return
        with self.lock:
            if stat.st_size < self.offset:
                self.reset()
            if stat.st_size > self.offset:
                with trace.open('rb') as stream:
                    stream.seek(self.offset)
                    data = stream.read()
                self.offset += len(data)
                lines = (self.partial+data).split(b'\n')
                self.partial = lines.pop()
                for line in lines:
                    try:
                        self.ingest(json.loads(line))
                    except (ValueError, KeyError, TypeError):
                        continue
            self.modified = stat.st_mtime

    def ingest(self, sample):
        if self.first is None:
            self.first = sample
        t = float(sample['elapsed'])
        xy = (float(sample['x']), float(sample['y']))
        if self.previous_xy is not None:
            self.path_m += math.hypot(xy[0]-self.previous_xy[0], xy[1]-self.previous_xy[1])
        self.previous_xy = xy
        if (not self.points or math.hypot(xy[0]-self.points[-1][1], xy[1]-self.points[-1][2]) >= .05
                or t-self.points[-1][0] >= 2.):
            self.points.append((round(t, 2), round(xy[0], 3), round(xy[1], 3)))
        if sample.get('bumper_active') and not self.bumper:
            self.bumper_events += 1
        self.bumper = bool(sample.get('bumper_active'))
        goal = sample.get('goal')
        if goal:
            key = (goal['kind'], round(goal['x'], 2), round(goal['y'], 2))
            if not self.goals or self.goals[-1][1:4] != (key[0], key[1], key[2]):
                policy = (sample.get('planning') or {}).get('selection_policy')
                self.goals.append((round(t, 1), goal['kind'], round(goal['x'], 2), round(goal['y'], 2),
                                   round(goal['yaw'], 3), policy))
        if not self.events or self.events[-1][1] != sample.get('state'):
            self.events.append((round(t, 1), sample.get('state')))
        for marker_id in sample.get('confirmed_ids') or ():
            self.confirmed_at.setdefault(marker_id, round(t, 1))
        if sample.get('elapsed_wall') is not None:
            self.rate.append((t, float(sample['elapsed_wall'])))
            if len(self.rate) > 400:
                self.rate = self.rate[-200:]
        self.last = sample

    # -- derived values --------------------------------------------------------
    def world_from_map(self, evaluation):
        """Map frame -> world. Final result has it; before that the map frame is the start pose."""
        # Both forms give world = [[a, c], [b, d]] @ (map - t).
        if evaluation and evaluation.get('world_to_map_at_start'):
            m = evaluation['world_to_map_at_start']['matrix']
            tx, ty = evaluation['world_to_map_at_start']['translation']
            # map = m @ world + t, so world = m.T @ (map - t).
            return dict(a=m[0][0], b=m[0][1], c=m[1][0], d=m[1][1], tx=tx, ty=ty, kind='measured')
        if self.first is None:
            return None
        c, s = math.cos(self.first['yaw']), math.sin(self.first['yaw'])
        # SLAM starts its map frame at the robot's start pose: world = start + R(yaw0) @ map.
        x0, y0 = self.first['x'], self.first['y']
        return dict(a=c, b=s, c=-s, d=c, tx=-(c*x0+s*y0), ty=-(-s*x0+c*y0), kind='start_pose')

    @staticmethod
    def to_world(transform, x, y):
        if transform is None:
            return None
        dx, dy = x-transform['tx'], y-transform['ty']
        return (transform['a']*dx+transform['c']*dy, transform['b']*dx+transform['d']*dy)

    def real_time_factor(self):
        if len(self.rate) < 2:
            return None
        t1, w1 = self.rate[-1]
        for t0, w0 in reversed(self.rate):
            if w1-w0 >= 20.:
                break
        return round((t1-t0)/(w1-w0), 2) if w1-w0 > 1. else None

    def latest_status(self):
        newest = None
        for latest in (self.path/'mission_results').glob('*/latest.json'):
            try:
                modified = latest.stat().st_mtime
            except OSError:
                continue
            if newest is None or modified > newest[0]:
                newest = (modified, latest)
        if newest is None:
            return None, None
        manifest = read_json(newest[1])
        if not manifest:
            return None, None
        snapshot = newest[1].parent/manifest.get('snapshot', '')
        return manifest, snapshot if (snapshot/'map.pgm').is_file() else None

    def scene(self):
        if self.geometry is None:
            scene = read_json(self.path/'scene.json')
            if scene and 'room_size' in scene:
                self.geometry = scene_geometry(scene)
        return self.geometry

    def summary(self, now, detail=False):
        self.refresh()
        evaluation = read_json(self.path/'simulation_evaluation.json')
        manifest, snapshot = self.latest_status()
        status = (manifest or {}).get('status') or {}
        with self.lock:
            last = self.last or {}
            transform = self.world_from_map(evaluation)
            age = now-self.modified if self.modified else None
            state = last.get('state')
            if evaluation:
                phase = 'finished'
            elif self.last is None:
                phase = 'waiting'
            elif state in ('FINISHING', 'FINISHED'):
                phase = 'finished'
            elif age is not None and age > STALE_SECONDS:
                phase = 'stalled'
            else:
                phase = 'running'
            goal = last.get('goal')
            goal_world = None
            if goal and transform:
                gx, gy = self.to_world(transform, goal['x'], goal['y'])
                heading = goal['yaw']+math.atan2(transform['b'], transform['a'])
                goal_world = dict(x=round(gx, 3), y=round(gy, 3), yaw=round(heading, 3), kind=goal['kind'])
            targets = {r['id']: r for r in status.get('targets', [])}
            confirmed = sorted(set(last.get('confirmed_ids') or ()) | {i for i, r in targets.items() if r['confirmed']})
            approached = sorted(i for i, r in targets.items() if r['confirmed'] and r['approached'])
            planning = last.get('planning') or {}
            points = self.points if detail else self.points[::max(1, len(self.points)//400)]
            result = dict(
                id=self.id, label=self.label, where=self.where, phase=phase, state=state,
                reason=status.get('reason'), updated_age=None if age is None else round(age, 1),
                sim_time=round(float(last.get('elapsed', 0.)), 1), wall_time=round(float(last.get('elapsed_wall') or 0.), 1),
                duration=self.duration, rtf=self.real_time_factor(), path_m=round(self.path_m, 1),
                bumper_events=self.bumper_events, confirmed=confirmed, approached=approached,
                confirmed_at={str(k): v for k, v in self.confirmed_at.items()},
                pose=None if not self.last else dict(x=round(last['x'], 3), y=round(last['y'], 3), yaw=round(last['yaw'], 3)),
                start=None if not self.first else dict(x=round(self.first['x'], 3), y=round(self.first['y'], 3),
                                                       yaw=round(self.first['yaw'], 3)),
                goal=goal_world, goal_count=len(self.goals),
                policy=planning.get('selection_policy'), rgb_candidate=last.get('rgb_candidate'),
                rgb_activations=last.get('rgb_candidate_activations'),
                camera_faces=last.get('camera_observed_surfaces'),
                path=[[p[1], p[2], p[0]] for p in points],
                snapshot=None if snapshot is None else snapshot.name,
                frame=transform, scene_ready=self.scene() is not None)
            if phase == 'waiting':
                # run_trial.sh keeps calling /osp/start; its last answer says what is missing.
                try:
                    text = (self.path/'start.log').read_text(encoding='utf-8', errors='replace')
                    found = re.findall(r"message='([^']*)'", text)
                    result['waiting_reason'] = found[-1] if found else None
                except OSError:
                    result['waiting_reason'] = None
                try:
                    result['waiting_for'] = round(now-(self.path/'manifest.json').stat().st_mtime)
                except OSError:
                    result['waiting_for'] = None
                try:
                    # Each start attempt rewrites start.log; once it stops changing, the harness gave up.
                    if now-(self.path/'start.log').stat().st_mtime > 2*STALE_SECONDS:
                        result['phase'] = 'stalled'
                        result['start_abandoned'] = True
                except OSError:
                    pass
            if evaluation:
                result['final'] = dict(evaluation=evaluation.get('evaluation'),
                                       markers=evaluation.get('marker_evaluation'),
                                       position_errors_m=evaluation.get('position_errors_m'),
                                       map_passed=(evaluation.get('map_quality') or {}).get('passed'))
            if detail:
                result['goals'] = []
                for t, kind, gx, gy, gyaw, policy in self.goals:
                    world = self.to_world(transform, gx, gy) if transform else None
                    if world:
                        result['goals'].append(dict(t=t, kind=kind, policy=policy, x=round(world[0], 3), y=round(world[1], 3),
                                                    yaw=round(gyaw+math.atan2(transform['b'], transform['a']), 3)))
                result['events'] = [dict(t=t, state=s) for t, s in self.events[-60:]]
                result['planning'] = planning
                result['map_progress'] = [dict(t=round(r.get('elapsed', 0.), 1),
                                               floor=r.get('observed_floor_fraction'),
                                               boundary=r.get('boundary_recall_015m'))
                                          for r in read_lines(self.path/'map_progress.jsonl')]
                result['targets'] = [dict(id=r['id'], x=r['x'], y=r['y'], confirmed=r['confirmed'],
                                          approached=r['approached'], hits=r.get('hits')) for r in targets.values()]
        return result


class Board:
    def __init__(self, roots, recent_hours=12.):
        self.roots = [Path(r).expanduser() for r in roots]
        self.recent = recent_hours*3600.
        self.runs = {}
        self.scanned = 0.
        self.lock = threading.Lock()

    def discover(self):
        found = {}
        for root in self.roots:
            if not root.is_dir():
                continue
            for directory, subdirs, files in os.walk(root):
                subdirs[:] = [d for d in subdirs if d not in SKIP and not d.startswith('snapshot_')
                              and not d.endswith('_startfail')]
                # manifest.json appears when a trial is prepared, before the simulator starts.
                if 'simulation_trace.jsonl' in files or 'manifest.json' in files:
                    found[str(Path(directory).resolve())] = (Path(directory), root)
                    subdirs[:] = []
        with self.lock:
            for key, (path, root) in found.items():
                if key not in {str(r.path.resolve()) for r in self.runs.values()}:
                    run = Run(path, root)
                    self.runs[run.id] = run
            self.scanned = time.time()

    def list(self, include_old=False):
        if time.time()-self.scanned > 5.:
            self.discover()
        now = time.time()
        cards = []
        for run in list(self.runs.values()):
            card = run.summary(now)
            recent = card['updated_age'] is not None and card['updated_age'] < self.recent
            if include_old or card['phase'] in ('running', 'waiting', 'stalled') or recent:
                cards.append(card)
        order = dict(running=0, stalled=1, waiting=2, finished=3)
        cards.sort(key=lambda c: (order.get(c['phase'], 9), c['where'], c['label']))
        return dict(now=now, roots=[str(r) for r in self.roots], runs=cards)

    def get(self, run_id):
        with self.lock:
            return self.runs.get(run_id)


def make_handler(board):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, code, body, kind='application/json', headers=None):
            data = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False).encode()
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            query = parse_qs(url.query)
            run = board.get(query.get('id', [''])[0])
            if url.path in ('/', '/index.html'):
                return self.file('index.html', 'text/html; charset=utf-8')
            if url.path in ('/app.js', '/style.css'):
                return self.file(url.path[1:], 'text/javascript' if url.path.endswith('.js') else 'text/css')
            if url.path == '/api/runs':
                return self.send(200, board.list(query.get('all', ['0'])[0] == '1'))
            if run is None:
                return self.send(404, dict(error='unknown run'))
            if url.path == '/api/run':
                return self.send(200, run.summary(time.time(), detail=True))
            if url.path == '/api/scene':
                geometry = run.scene()
                return self.send(200 if geometry else 404, geometry or dict(error='no scene.json yet'))
            if url.path == '/api/map':
                manifest, snapshot = run.latest_status()
                meta = None if snapshot is None else map_metadata(snapshot/'map.yaml')
                if snapshot is None or meta is None:
                    return self.send(404, dict(error='no SLAM snapshot yet'))
                return self.send(200, (snapshot/'map.pgm').read_bytes(), 'application/octet-stream',
                                 {'X-Map-Resolution': str(meta['resolution']),
                                  'X-Map-Origin': ','.join(str(v) for v in meta['origin']),
                                  'X-Map-Snapshot': snapshot.name})
            return self.send(404, dict(error='not found'))

        def file(self, name, kind):
            try:
                self.send(200, (WEB/name).read_bytes(), kind)
            except OSError:
                self.send(404, dict(error='missing ' + name))

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', action='append', help='Folder to search for trials (repeatable). '
                        'Default: run/tuning_validation of this repository')
    parser.add_argument('--host', default='127.0.0.1', help='0.0.0.0 only on a trusted LAN')
    parser.add_argument('--port', type=int, default=8780)
    parser.add_argument('--recent-hours', type=float, default=12.,
                        help='Also list finished trials updated within this many hours')
    args = parser.parse_args()
    roots = args.root or [str(Path(__file__).resolve().parent.parent/'run'/'tuning_validation')]
    board = Board(roots, args.recent_hours)
    board.discover()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(board))
    print(f'Simulation board: http://{args.host}:{args.port}  roots: {", ".join(roots)}  '
          f'trials found: {len(board.runs)}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
