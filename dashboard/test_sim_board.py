"""Simulation board tests on synthetic trial folders: no ROS, no simulator, no trial run."""
import json
import math
import os
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

import sim_board


SCENE = dict(room_size=[20., 12.], south_recess=dict(x_min=-2., x_max=6., depth=.8),
             partitions=[], obstacles=[dict(name='box', x=2., y=1., sx=.6, sy=.6, yaw=.3)],
             targets=[dict(id=7, x=10., y=-4., yaw=0., size=.2, attached_to='wall_east'),
                      dict(id=15, x=2.3, y=1., yaw=math.pi, size=.3, attached_to='box')], seed=6303)


def sample(t, x, y, yaw=0., state='NAVIGATE', goal=None, confirmed=(), bumper=False):
    return dict(elapsed=t, state=state, elapsed_wall=2.5*t, time_source='ros', x=x, y=y, yaw=yaw,
                bumper_active=bumper, goal=goal, camera_observed_surfaces=3, rgb_candidate=None,
                rgb_candidate_activations=0, planning=dict(selection_policy='simple_global'),
                confirmed_ids=list(confirmed))


def make_trial(root, lane, label, samples, yaw0=math.pi/2):
    trial = root/lane/'new'/'run'/'tuning_validation'/label
    trial.mkdir(parents=True)
    (trial/'scene.json').write_text(json.dumps(SCENE))
    (trial/'mission.yaml').write_text('mission:\n  ros__parameters:\n    duration: 600.0\n')
    with (trial/'simulation_trace.jsonl').open('w') as stream:
        for s in samples:
            stream.write(json.dumps(s)+'\n')
    return trial


def append(trial, samples, partial=''):
    with (trial/'simulation_trace.jsonl').open('a') as stream:
        for s in samples:
            stream.write(json.dumps(s)+'\n')
        stream.write(partial)


def test_finds_every_parallel_lane_and_skips_heavy_folders(tmp_path):
    for lane in ('lane1', 'lane2', 'lane3'):
        trial = make_trial(tmp_path, lane, f'cov_{lane}', [sample(0., 0., -5.)])
        (trial/'mission_results'/'r1'/'drive_bag').mkdir(parents=True)
    make_trial(tmp_path, 'lane4', 'old_startfail', [sample(0., 0., 0.)]).rename(
        tmp_path/'lane4'/'new'/'run'/'tuning_validation'/'x_startfail')
    prepared = tmp_path/'lane5'/'new'/'run'/'tuning_validation'/'not_started'
    prepared.mkdir(parents=True)
    (prepared/'manifest.json').write_text('{}')
    board = sim_board.Board([tmp_path])
    board.discover()
    labels = sorted(r.label for r in board.runs.values())
    assert labels == ['cov_lane1', 'cov_lane2', 'cov_lane3', 'not_started']
    cards = [c for c in board.list()['runs'] if c['label'] != 'not_started']
    (prepared/'start.log').write_text(
        "response:\nstd_srvs.srv.Trigger_Response(success=False, message='nav2_actions_not_ready')\n")
    waiting = [c for c in board.list()['runs'] if c['label'] == 'not_started']
    assert waiting[0]['phase'] == 'waiting' and waiting[0]['waiting_reason'] == 'nav2_actions_not_ready'
    old = time.time()-120
    os.utime(prepared/'start.log', (old, old))
    gave_up = [c for c in board.list()['runs'] if c['label'] == 'not_started'][0]
    assert gave_up['phase'] == 'stalled' and gave_up['start_abandoned']
    assert len(cards) == 3 and {c['where'] for c in cards} == {'lane1/new/run/tuning_validation',
        'lane2/new/run/tuning_validation', 'lane3/new/run/tuning_validation'}


def test_scene_includes_generated_chair_and_table_layout():
    body = dict(name='chair_01',x=1.,y=2.,sx=.44,sy=.44,yaw=.2)
    scene = dict(SCENE,furniture_layout=dict(chairs=[body],tables=[dict(body,name='table_01')]))
    boxes = sim_board.scene_geometry(scene)['boxes']
    assert {b['kind'] for b in boxes if 'kind' in b}=={'chairs','tables'}
    assert next(b for b in boxes if b['name']=='chair_01')['yaw']==.2


def test_reads_a_growing_trace_incrementally_including_a_half_written_line(tmp_path):
    trial = make_trial(tmp_path, 'lane1', 't', [sample(0., 0., -5., yaw=math.pi/2)])
    run = sim_board.Run(trial, tmp_path)
    card = run.summary(time.time())
    assert card['phase'] == 'running' and card['sim_time'] == 0.
    line = json.dumps(sample(10., 0., -4.))
    append(trial, [sample(5., 0., -4.5)], partial=line[:20])
    card = run.summary(time.time())
    assert card['sim_time'] == 5. and card['path_m'] == pytest.approx(.5)
    append(trial, [], partial=line[20:]+'\n')
    card = run.summary(time.time())
    assert card['sim_time'] == 10. and card['path_m'] == pytest.approx(1.)
    assert card['wall_time'] == 25. and card['duration'] == 600.


def test_goal_in_the_map_frame_is_drawn_in_world_coordinates(tmp_path):
    # SLAM starts its map at the start pose: facing +y, a goal 1 m ahead in the map is 1 m north.
    goal = dict(x=1., y=0., yaw=0., kind='inspect')
    trial = make_trial(tmp_path, 'lane1', 't', [sample(0., 2., -5., yaw=math.pi/2),
                                                 sample(1., 2., -5., yaw=math.pi/2, goal=goal)])
    card = sim_board.Run(trial, tmp_path).summary(time.time())
    assert card['frame']['kind'] == 'start_pose'
    assert card['goal']['x'] == pytest.approx(2.) and card['goal']['y'] == pytest.approx(-4.)
    assert card['goal']['yaw'] == pytest.approx(math.pi/2, abs=1e-3)
    # Once the trial is evaluated, the measured transform replaces the estimate.
    m = [[0., 1.], [-1., 0.]]  # world -> map rotation by -90 degrees
    t = [-(m[0][0]*2.+m[0][1]*-5.), -(m[1][0]*2.+m[1][1]*-5.)]
    (trial/'simulation_evaluation.json').write_text(json.dumps(dict(
        evaluation='pass', marker_evaluation='pass', world_to_map_at_start=dict(matrix=m, translation=t))))
    card = sim_board.Run(trial, tmp_path).summary(time.time())
    assert card['phase'] == 'finished' and card['frame']['kind'] == 'measured'
    assert card['goal']['x'] == pytest.approx(2.) and card['goal']['y'] == pytest.approx(-4.)
    assert card['final']['evaluation'] == 'pass'


def test_phase_markers_and_bumper_contacts(tmp_path):
    trial = make_trial(tmp_path, 'lane1', 't', [sample(0., 0., -5.), sample(1., 0., -5., bumper=True),
                                                 sample(2., 0., -5., bumper=True), sample(3., 0., -5., confirmed=[7]),
                                                 sample(4., 0., -5., bumper=True, confirmed=[7])])
    results = trial/'mission_results'/'run1'
    snapshot = results/'snapshot_1'
    snapshot.mkdir(parents=True)
    (snapshot/'map.pgm').write_bytes(b'P5\n2 1\n255\n\x00\xfe')
    (snapshot/'map.yaml').write_text('image: map.pgm\nmode: trinary\nnegate: 0\noccupied_thresh: 0.65\n'
                                     'origin:\n- -1.5\n- 2.25\n- 0.0\nresolution: 0.05\n')
    (results/'latest.json').write_text(json.dumps(dict(snapshot='snapshot_1', status=dict(
        reason='running', targets=[dict(id=7, x=1., y=2., confirmed=True, approached=True)]))))
    run = sim_board.Run(trial, tmp_path)
    card = run.summary(time.time())
    assert card['bumper_events'] == 2 and card['confirmed'] == [7] and card['approached'] == [7]
    assert card['confirmed_at'] == {'7': 3.} and card['snapshot'] == 'snapshot_1'
    os.utime(trial/'simulation_trace.jsonl', (time.time()-120, time.time()-120))
    assert run.summary(time.time())['phase'] == 'stalled'
    assert sim_board.map_metadata(snapshot/'map.yaml') == dict(resolution=.05, origin=[-1.5, 2.25, 0.])


def test_http_api_serves_cards_scene_detail_and_map(tmp_path):
    trial = make_trial(tmp_path, 'lane1', 't', [sample(0., 0., -5.), sample(1., .1, -5.)])
    snapshot = trial/'mission_results'/'run1'/'snapshot_9'
    snapshot.mkdir(parents=True)
    (snapshot/'map.pgm').write_bytes(b'P5\n2 1\n255\n\x00\xfe')
    (snapshot/'map.yaml').write_text('origin: [-1.0, 2.0, 0.0]\nresolution: 0.05\n')
    (trial/'mission_results'/'run1'/'latest.json').write_text(json.dumps(dict(snapshot='snapshot_9', status={})))
    (trial/'map_progress.jsonl').write_text(json.dumps(dict(elapsed=30., observed_floor_fraction=.5,
                                                            boundary_recall_015m=.4))+'\n')
    board = sim_board.Board([tmp_path])
    board.discover()
    server = ThreadingHTTPServer(('127.0.0.1', 0), sim_board.make_handler(board))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{server.server_address[1]}'
    try:
        runs = json.load(urllib.request.urlopen(base+'/api/runs'))['runs']
        run_id = runs[0]['id']
        scene = json.load(urllib.request.urlopen(f'{base}/api/scene?id={run_id}'))
        assert [m['id'] for m in scene['markers']] == [7, 15] and scene['bounds'] == [-10., 10., -6.8, 6.]
        detail = json.load(urllib.request.urlopen(f'{base}/api/run?id={run_id}'))
        assert detail['map_progress'] == [dict(t=30., floor=.5, boundary=.4)]
        response = urllib.request.urlopen(f'{base}/api/map?id={run_id}')
        assert response.headers['X-Map-Origin'] == '-1.0,2.0,0.0' and response.read().startswith(b'P5')
        page = urllib.request.urlopen(base+'/').read().decode()
        assert '시뮬레이션 실험 보드' in page
    finally:
        server.shutdown()
