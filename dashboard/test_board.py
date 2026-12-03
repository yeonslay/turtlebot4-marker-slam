"""Robot board tests without ROS. Fake controls only; nothing here can move a robot."""
from http.server import ThreadingHTTPServer
import json
import math
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from board_core import (goal_summary, map_cell, marker_summary, mission_control_step, mission_display, scan_summary,
                        status_digest, topic, transform_point, valid_request)
from board_render import (BLUE, COST_HIGH, COST_INSCRIBED, COST_LETHAL, COST_LOW, FREE, MARKER, ROBOT,
                          render_map, render_scan)
from robot_board import BoardControl, make_handler


@pytest.mark.parametrize('status,label,kind', [
    ({'state': 'FINISHED', 'reason': 'targets_complete'}, '마커 임무 완료', 'good'),
    ({'state': 'FINISHED', 'reason': 'time_limit'}, '시간 초과', 'warn'),
    ({'state': 'FINISHED', 'reason': 'operator_stop'}, '사용자 정지', 'warn'),
    ({'state': 'FINISHED', 'reason': 'bumper_contact'}, '안전 정지', 'bad'),
    ({'state': 'FINISHED', 'reason': 'no_safe_route'}, '종료 · 미완료', 'warn'),
    ({'state': 'FINISHING', 'reason': 'targets_complete'}, '마커 임무 완료 · 정지 확인 중', 'good'),
    ({'state': 'READY', 'readiness': None}, '시작 대기', 'good'),
    ({'state': 'READY', 'readiness': 'scan_missing_or_stale'}, '시작 대기', 'warn'),
    ({'state': 'NAVIGATE'}, '이동 중', ''),
    ({}, '상태 대기', '')])
def test_only_a_completed_marker_task_is_shown_as_success(status, label, kind):
    display = mission_display(status)
    assert display['label'] == label and display['kind'] == kind


def test_readiness_and_sensor_pause_are_spelled_out():
    assert mission_display({'state': 'READY', 'readiness': 'scan_missing_or_stale'})['detail'] == '준비 안 됨: 수신 끊김: scan'
    assert mission_display({'state': 'READY', 'readiness': None})['detail'] == '시작 가능'
    paused = mission_display({'state': 'EXPLORE', 'health_problem': 'nav2_costmap_missing_or_stale'})
    assert paused['kind'] == 'warn' and 'nav2_costmap' in paused['detail']


@pytest.mark.parametrize('status,ages,docked,wired,service,last,action', [
    ({}, {}, None, False, 'inactive', None, 'connect'),
    ({}, {}, None, True, 'inactive', None, 'connect'),
    ({}, {'scan': .1}, None, True, 'inactive', None, 'prepare'),
    ({}, {}, None, True, 'inactive', {'action': 'connect', 'time': 99, 'success': True}, 'prepare'),
    ({}, {}, True, True, 'inactive', None, None),
    ({}, {}, False, True, 'activating', None, None),
    ({}, {}, False, True, 'active', {'action': 'prepare', 'time': 99, 'success': True}, None),
    ({}, {}, False, True, 'active', None, 'connect'),
    ({'state': 'READY'}, {'mission_status': 0.2}, False, True, None, None, 'start'),
    ({'state': 'READY', 'readiness': 'map_missing_or_stale'}, {'mission_status': 0.2}, False, True, None,
     {'action': 'prepare', 'time': 85, 'success': True}, None),
    ({'state': 'READY', 'readiness': 'camera_localization_missing_or_stale'},
     {'mission_status': 0.2}, False, True, None, None, 'connect'),
    ({'state': 'READY', 'readiness': 'start_pose_not_at_origin'}, {'mission_status': 0.2}, False, True, None, None, 'prepare'),
    ({'state': 'READY', 'readiness': 'robot_not_stationary'}, {'mission_status': 0.2}, False, True, None, None, None),
    ({'state': 'NAVIGATE'}, {'mission_status': 0.2}, False, True, None, None, 'stop'),
    ({'state': 'NAVIGATE'}, {'mission_status': 30}, False, False, 'active', None, 'stop'),
    ({'state': 'NAVIGATE'}, {'mission_status': 30}, False, False, 'failed', None, 'connect'),
    ({'state': 'FINISHING'}, {'mission_status': 0.2}, False, True, None, None, None),
    ({'state': 'FINISHING'}, {'mission_status': 0.2}, False, False, None, None, 'connect'),
    ({'state': 'FINISHED'}, {'mission_status': 0.2, 'scan': 0.2}, False, True, None, None, 'prepare'),
])
def test_board_offers_one_step_for_the_current_robot_state(status, ages, docked, wired, service, last, action):
    data = dict(status=status, ages_s=ages, battery={'docked': docked}, mode='hardware', server_time=100)
    offered, guide = mission_control_step(data, wired=wired, service_state=service, last=last)
    assert offered == action and guide


def test_marker_summary_needs_confirmation_before_approach():
    status = {'targets': [{'id': 7, 'x': 1., 'y': 2., 'confirmed': True, 'approached': True},
                          {'id': 15, 'x': 3., 'y': 4., 'confirmed': True, 'approached': False},
                          {'id': 32, 'x': 5., 'y': 6., 'confirmed': False, 'approached': True}]}
    summary = marker_summary(status)
    assert summary['seen'] == [7, 15, 32] and summary['confirmed'] == [7, 15] and summary['approached'] == [7]
    assert [p['id'] for p in summary['points']] == [7, 15, 32]
    assert marker_summary({}) == {'seen': [], 'confirmed': [], 'approached': [], 'points': []}


def test_goal_distance_and_no_goal_outside_a_run():
    status = {'state': 'NAVIGATE', 'goal': {'x': 3., 'y': 4., 'yaw': 0., 'kind': 'frontier'}}
    goal = goal_summary(status, (0., 0., 0.))
    assert goal['label'] == '미지 영역 경계' and goal['distance_m'] == pytest.approx(5.)
    assert goal_summary(status, None)['distance_m'] is None
    assert goal_summary(dict(status, state='FINISHED'), (0., 0., 0.)) is None


def test_status_digest_drops_the_coverage_arrays():
    digest = status_digest({'state': 'EXPLORE', 'camera_surface_observations': [[0, 0, 1, 0]] * 5000,
                            'planning': {'goal_surfaces': [[1, 2, 3, 4]]}, 'rear_turns': 1})
    assert digest == {'state': 'EXPLORE', 'rear_turns': 1}


def test_robot_cell_follows_the_rotated_map_origin():
    grid = np.zeros((4, 4), dtype=np.int16)
    grid[1, 2] = 100
    assert map_cell(grid, .1, (1., 2., math.pi/2), (.85, 2.25))['reason'] == 'occupied'
    assert map_cell(grid, .1, (0., 0., 0.), (.05, .05))['reason'] == 'free'
    grid[0, 0] = -1
    assert map_cell(grid, .1, (0., 0., 0.), (.05, .05))['reason'] == 'unknown'
    assert map_cell(grid, .1, (0., 0., 0.), (5., 5.))['reason'] == 'outside_map'
    assert map_cell(grid, .1, (0., 0., 0.), None)['reason'] == 'map_or_pose_unavailable'


def test_costmap_cells_keep_their_cost_semantics_and_use_the_layer_frame():
    grid = np.array([[-1, 0, 61, 99, 100]], dtype=np.int16)
    map_to_odom = (4., 1., math.pi/2)
    origin = (4., 1., math.pi/2)
    for column, reason in enumerate(('unknown', 'free', 'inflated', 'inscribed', 'lethal')):
        local_point = transform_point((column+.5, .5), map_to_odom)
        assert local_point == pytest.approx((3.5, 1.5+column))
        cell = map_cell(grid, 1., origin, local_point, costmap=True)
        assert cell == {'x': column, 'y': 0, 'value': int(grid[0, column]), 'reason': reason}


def test_scan_summary_counts_only_valid_returns():
    scan = SimpleNamespace(ranges=[.2, .3, float('inf'), .05, 20.], range_min=.15, range_max=12.,
                           header=SimpleNamespace(frame_id='rplidar_link'))
    summary = scan_summary(scan)
    assert summary['valid_returns'] == 2 and summary['min_range_m'] == .2 and summary['within_25cm_from_laser'] == 1
    assert scan_summary(None) == {'available': False}


def test_namespace_and_absolute_topics():
    assert topic('tb4', 'osp/status') == '/tb4/osp/status'
    assert topic('', 'osp/status') == '/osp/status'
    assert topic('tb4', '/scan') == '/scan'


def headers(token='secret', host='127.0.0.1:8766', origin='http://127.0.0.1:8766'):
    return {'Host': host, 'Origin': origin, 'Content-Type': 'application/json', 'X-OSP-Control-Token': token}


def test_only_same_origin_json_with_the_token_can_command():
    assert valid_request(headers(), 'secret')
    assert not valid_request(headers(token='wrong'), 'secret')
    assert not valid_request(headers(token='비밀'), 'secret')
    assert not valid_request(headers(origin='https://elsewhere.example'), 'secret')
    assert not valid_request(headers(host='rebind.example', origin='http://rebind.example'), 'secret')
    assert not valid_request({'Host': '127.0.0.1:8766'}, 'secret')


@pytest.fixture
def board():
    control = SimpleNamespace(token='secret', request=Mock(return_value={'enabled': True, 'last': None}))
    monitor = SimpleNamespace(snapshot=lambda: {'status': {'state': 'READY'}}, lock=threading.RLock(),
                              map_png=None, global_costmap_png=b'global', local_costmap_png=None,
                              camera_jpeg=b'jpeg', scan_png=None)
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(monitor, control))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield 'http://127.0.0.1:' + str(server.server_port), control
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


def post(url, path, body=b'{}', token='secret', origin=None):
    return Request(url + path, data=body, headers={'Origin': origin or url, 'Content-Type': 'application/json',
                                                   'X-OSP-Control-Token': token})


def test_page_state_and_images_are_served(board):
    url, _ = board
    for path in ('/', '/app.js', '/style.css'):
        with urlopen(url + path) as result:
            assert result.status == 200 and result.read()
    with urlopen(url + '/api/state') as result:
        assert json.load(result) == {'status': {'state': 'READY'}}
    with urlopen(url + '/api/camera.jpg') as result:
        assert result.read() == b'jpeg' and result.headers['Content-Type'] == 'image/jpeg'
    with urlopen(url + '/api/global_costmap.png?t=1') as result:
        assert result.read() == b'global' and result.headers['Content-Type'] == 'image/png'
    for path in ('/api/map.png', '/api/local_costmap.png'):
        with pytest.raises(HTTPError) as error:
            urlopen(url + path)
        assert error.value.code == 503


def test_get_and_cross_origin_requests_never_command(board):
    url, control = board
    for request in (Request(url + '/api/control/start'), post(url, '/api/control/start', origin='https://elsewhere.example'),
                    post(url, '/api/control/start', token='wrong')):
        with pytest.raises(HTTPError):
            urlopen(request)
    control.request.assert_not_called()


@pytest.mark.parametrize('action', ['stop', 'connect', 'prepare'])
def test_authorized_post_dispatches_exactly_one_action(board, action):
    url, control = board
    with urlopen(post(url, f'/api/control/{action}')) as result:
        assert result.status == 202
    control.request.assert_called_once_with(action)


def test_wrong_body_and_unknown_action_never_dispatch(board):
    url, control = board
    for path, body in (('/api/control/start', b'{"x":1}'), ('/api/control/reboot', b'{}')):
        with pytest.raises(HTTPError):
            urlopen(post(url, path, body))
    control.request.assert_not_called()


def test_refused_command_is_reported_as_conflict(board):
    url, control = board
    control.request.side_effect = RuntimeError('busy')
    with pytest.raises(HTTPError) as error:
        urlopen(post(url, '/api/control/start'))
    assert error.value.code == 409 and json.load(error.value) == {'error': 'busy'}


def test_read_only_board_refuses_every_command():
    monitor = SimpleNamespace(snapshot=lambda: {}, lock=threading.RLock())
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(monitor, None))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = 'http://127.0.0.1:' + str(server.server_port)
    try:
        with pytest.raises(HTTPError) as error:
            urlopen(post(url, '/api/control/start'))
        assert error.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def fake_control(ready=True, success=True):
    control = BoardControl.__new__(BoardControl)
    future = SimpleNamespace(done=lambda: True,
                             result=lambda: SimpleNamespace(success=success, message='Started 600-second autonomous mission.'))
    client = SimpleNamespace(wait_for_service=lambda timeout_sec: ready, call_async=Mock(return_value=future))
    control.prepare_script = None
    control.Trigger = SimpleNamespace(Request=lambda: 'request')
    control.names = {'start': '/osp/start', 'stop': '/osp/stop'}
    control.clients = {'start': client, 'stop': client}
    control.token, control.lock, control.busy, control.last = 'secret', threading.Lock(), None, None
    return control, client


def test_control_calls_the_mission_service_and_keeps_its_answer():
    control, client = fake_control()
    result = control.request('start')
    client.call_async.assert_called_once_with('request')
    assert result['last']['action'] == 'start' and result['last']['success'] and result['busy'] is None


def test_control_without_the_mission_or_while_busy_refuses():
    control, _ = fake_control(ready=False)
    with pytest.raises(RuntimeError, match='/osp/start'):
        control.request('start')
    assert control.busy is None
    control, client = fake_control()
    control.busy = 'stop'
    with pytest.raises(RuntimeError):
        control.request('start')
    client.call_async.assert_not_called()


def test_map_drawing_puts_the_robot_and_markers_on_their_cells():
    grid = np.zeros((40, 40), dtype=np.int16)
    grid[:, :5] = 100
    image = render_map(grid, .1, (0., 0., 0.), plan=[(1., 1.), (3., 3.)], robot=(2., 2., 0.),
                       markers=[{'id': 7, 'x': 3., 'y': 1., 'confirmed': True, 'approached': True}],
                       goal={'x': 3., 'y': 3., 'yaw': 0.})
    assert image.shape == (720, 720, 3)
    scale = 680/40
    left = top = 20
    def pixel(x, y):
        return round(left+x/.1*scale), round(top+(40-y/.1)*scale)
    rx, ry = pixel(2., 2.)
    assert tuple(image[ry, rx]) == ROBOT
    assert (image == np.array(MARKER['approached'], np.uint8)).all(axis=2).any()


def test_costmap_palette_draws_all_codes_and_clips_an_out_of_range_goal():
    grid = np.array([[-1, 0, 1, 98, 99, 100]], dtype=np.int16)
    image = render_map(grid, 1., (0., 0., 0.), goal={'x': -.1, 'y': .5}, costmap=True)
    mid = image.shape[0]//2
    assert tuple(image[mid, 12]) == BLUE
    colors = [tuple(image[mid, 20+int((column+.5)*680/6)]) for column in range(6)]
    assert colors == [BLUE, FREE, COST_LOW, COST_HIGH, COST_INSCRIBED, COST_LETHAL]


def test_scan_view_draws_near_returns_only():
    image = render_scan([.3, 2., float('nan')], -.1, .1, .15, 12., (0., 0., 0.))
    assert image.shape == (640, 640, 3)


def test_prepare_runs_local_terminal_when_idle_or_before_ros_start(monkeypatch):
    import time
    control, client = fake_control()
    control.prepare_script = 'prepare_wired.sh'
    control.node = SimpleNamespace(lock=threading.Lock(), status={'state': 'NAVIGATE'},
                                   timestamps={'mission_status': time.time()})
    terminal = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr('robot_board.subprocess.run', terminal)
    with pytest.raises(RuntimeError):
        control.request('prepare')
    terminal.assert_not_called()
    control.node.status['state'] = 'READY'
    assert control.request('prepare')['last']['success']
    assert terminal.call_args.args[0][-2:] == ['prepare_wired.sh', 'prepare']
    control.node.status.clear()
    control.node.timestamps.clear()
    assert control.request('prepare')['last']['success']
    assert terminal.call_count == 2
    client.call_async.assert_not_called()


def test_reconnect_uses_its_own_terminal_action_without_starting_a_mission(monkeypatch):
    control, client = fake_control()
    control.prepare_script = 'prepare_wired.sh'
    terminal = Mock(return_value=SimpleNamespace(returncode=0))
    monkeypatch.setattr('robot_board.subprocess.run', terminal)
    assert control.request('connect')['last']['success']
    assert terminal.call_args.args[0][-2:] == ['prepare_wired.sh', 'connect']
    client.call_async.assert_not_called()


def test_battery_prefers_fresh_robot_value_over_old_bridge_and_marks_stale():
    from board_core import battery_summary
    old = dict(stamp=10., received=20., percentage=16, current=.6, voltage=14.8,
               status=0, source='/battery_state')
    raw = dict(old, stamp=25., received=25., percentage=52, source='/_do_not_use/battery_state')
    samples = {'bridge':old, 'raw':raw}
    docks = {'raw':dict(stamp=25., received=25., docked=True)}
    fresh = battery_summary(samples,docks,26.)
    assert fresh['percentage']==52 and fresh['source']==raw['source']
    assert fresh['state']=='충전 중 (전류 기준)' and not fresh['stale']
    assert battery_summary(samples,docks,41.)['stale']
    assert battery_summary({}, {},26.)['percentage'] is None
    assert battery_summary(samples,{},26.)['state']=='충전 상태 미확인'
