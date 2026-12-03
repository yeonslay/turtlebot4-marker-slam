"""ROS-independent pieces of the live robot board: labels, summaries, request checks.

Adapted from the robot board in github.com/peter010905/simul (dashboard/) for
this project's mission status (/osp/status) and start/stop services.
"""
import hmac
import ipaddress
import math
from urllib.parse import urlsplit

STATE_LABELS = {
    'READY': '시작 대기', 'EXPLORE': '다음 목표 고르는 중', 'PLANNING': '목표 계산 중',
    'NAVIGATE': '이동 중', 'NAV_WAIT': '현재 목표 재시도 대기', 'OBSERVE': '멈춰서 관측 중', 'SCAN': '제자리 회전',
    'CANCELING': '목표 취소 중', 'FINISHING': '종료 처리 중', 'FINISHED': '종료'}
REASON_LABELS = {
    'targets_complete': '마커 3개 확정·접근 완료', 'time_limit': '제한 시간 도달',
    'no_safe_route': '갈 수 있는 목표 없음', 'operator_stop': '사용자 정지',
    'nav2_start_occupied': '로봇 현재 위치가 장애물 안전 영역 안에 있음',
    'nav2_start_unknown': '로봇 현재 위치의 비용 지도 미확인',
    'nav2_start_outside_map': '로봇 현재 위치가 비용 지도 밖임',
    'start_pose_not_at_origin': '출발 위치 기준으로 지도 초기화 필요',
    'robot_not_stationary': '로봇 정지 대기',
    'bumper_contact': '범퍼 접촉', 'cliff_detected': '낭떠러지 감지', 'wheel_stall': '바퀴 걸림',
    'wheel_drop': '바퀴 들림', 'action_acceptance_timeout': 'Nav2가 목표를 받지 않음',
    'action_cancel_timeout': 'Nav2 목표 취소가 끝나지 않음'}
HAZARDS = {'bumper_contact', 'cliff_detected', 'wheel_stall', 'wheel_drop'}
SENSOR_READINESS = {'scan_missing_or_stale', 'odom_missing_or_stale', 'camera_localization_missing_or_stale',
                    'depth_obstacles_missing_or_stale'}
GOAL_LABELS = {
    'frontier': '미지 영역 경계', 'inspect': '면 관측 위치', 'approach': '마커 접근',
    'look': '제자리 관측', 'detour': '짧은 우회', 'rgb_approach': '마커 방향으로 접근',
    'rgb_reacquire': '마커를 본 위치로 복귀', 'coverage': '미관측 공간'}
COLLISION_ACTIONS = {0: '개입 없음', 1: 'STOP', 2: 'SLOWDOWN', 3: 'APPROACH', 4: 'LIMIT'}


def topic(namespace, name):
    if name.startswith('/'):
        return '/' + name.strip('/')
    return '/' + '/'.join(part for part in (namespace.strip('/'), name.strip('/')) if part)


def problem_label(problem):
    if not problem:
        return ''
    if problem in REASON_LABELS:
        return REASON_LABELS[problem]
    if problem.endswith('_missing_or_stale'):
        return '수신 끊김: ' + problem[:-len('_missing_or_stale')]
    if problem == 'nav2_actions_not_ready':
        return 'Nav2 준비 안 됨'
    return problem


def mission_display(status):
    """Headline for the mission card; only targets_complete counts as success."""
    state = status.get('state', '')
    reason = status.get('reason', '')
    if state in ('FINISHING', 'FINISHED'):
        success = reason == 'targets_complete'
        label = ('마커 임무 완료' if success else '시간 초과' if reason == 'time_limit'
                 else '사용자 정지' if reason == 'operator_stop'
                 else '안전 정지' if reason in HAZARDS else '종료 · 미완료')
        if state == 'FINISHING':
            label += ' · 정지 확인 중'
        kind = 'good' if success else 'bad' if reason in HAZARDS else 'warn'
        return {'label': label, 'detail': problem_label(reason) or '종료 사유 없음', 'kind': kind}
    if state == 'READY':
        readiness = status.get('readiness')
        return {'label': '시작 대기', 'kind': 'warn' if readiness else 'good',
                'detail': '시작 가능' if not readiness else '준비 안 됨: ' + problem_label(readiness)}
    if not state:
        return {'label': '상태 대기', 'detail': '', 'kind': ''}
    problem = status.get('health_problem')
    return {'label': STATE_LABELS.get(state, state),
            'detail': '센서 대기: ' + problem_label(problem) if problem else '',
            'kind': 'warn' if problem else ''}


def mission_control_step(data, *, wired=None, service_state=None, last=None):
    """Return the one action to show and the instruction for the current state."""
    status, ages = data['status'], data['ages_s']
    state, readiness = status.get('state'), status.get('readiness')
    limit = 10 if data['mode'] == 'simulation' else 3
    status_age = ages.get('mission_status', math.inf)
    fresh = 0 <= status_age <= limit

    if state and state not in ('READY', 'FINISHED') and (fresh or service_state not in ('inactive', 'failed')):
        if state == 'FINISHING' and fresh:
            if wired is False:
                return 'connect', '정지를 확인하려면 LAN 케이블을 다시 연결해 주세요.'
            return None, '로봇이 완전히 멈췄는지 확인하고 있어요.'
        if wired is False:
            return 'stop', 'LAN 케이블을 다시 연결한 뒤 종료를 눌러 주세요.'
        return 'stop', ('상태 수신이 끊겼어요. 주행을 끝내려면 종료를 눌러 주세요.' if not fresh
                        else '미션 진행 중이에요.')

    if wired is False:
        return 'connect', 'LAN 케이블을 연결한 뒤 눌러 주세요.'
    if wired and data['battery'].get('docked') is True:
        return None, '로봇을 독에서 내려 출발 위치에 놓아 주세요.'
    if fresh and state == 'READY' and not readiness:
        return 'start', '주행 준비가 끝났어요.'
    if wired is None:
        return None, '미션 상태를 기다리고 있어요.'

    last = last or {}
    since_action = data['server_time'] - last.get('time', -math.inf)
    recent = last.get('action') if last.get('success') and 0 <= since_action < 20 else None
    if service_state in ('activating', 'deactivating', 'reloading') or recent == 'prepare':
        return None, '지도와 센서가 준비될 때까지 기다려 주세요.'
    if fresh and state == 'READY':
        if readiness in HAZARDS or readiness == 'robot_not_stationary':
            return None, problem_label(readiness)
        if readiness in SENSOR_READINESS:
            return 'connect', f'{problem_label(readiness)} · 유선 연결과 센서를 확인해 주세요.'
        return 'prepare', f'{problem_label(readiness)} · 출발 위치에서 준비해 주세요.'
    if not fresh and service_state == 'active':
        return 'connect', '미션 상태를 받지 못했어요. 연결을 확인해 주세요.'
    if 0 <= ages.get('scan', math.inf) <= 5 or recent == 'connect':
        return 'prepare', '로봇을 출발 위치에 놓은 뒤 눌러 주세요.'
    return 'connect', '센서가 들어오는지 먼저 확인해 주세요.'


def marker_summary(status):
    """Seen, confirmed and approached IDs from the mission's own registry."""
    records = [r for r in status.get('targets') or [] if isinstance(r, dict) and 'id' in r]
    ids = lambda keep: sorted(int(r['id']) for r in records if keep(r))
    return {'seen': ids(lambda r: True), 'confirmed': ids(lambda r: r.get('confirmed')),
            'approached': ids(lambda r: r.get('confirmed') and r.get('approached')),
            'points': [{'id': int(r['id']), 'x': float(r['x']), 'y': float(r['y']),
                        'confirmed': bool(r.get('confirmed')), 'approached': bool(r.get('approached'))}
                       for r in records if all(isinstance(r.get(k), (int, float)) for k in ('x', 'y'))]}


def goal_summary(status, pose):
    goal = status.get('goal')
    if not isinstance(goal, dict) or status.get('state') in ('READY', 'FINISHING', 'FINISHED'):
        return None
    summary = {'kind': goal.get('kind'), 'label': GOAL_LABELS.get(goal.get('kind'), goal.get('kind')),
               'x': goal.get('x'), 'y': goal.get('y'), 'yaw': goal.get('yaw'), 'distance_m': None}
    if pose is not None and isinstance(goal.get('x'), (int, float)) and isinstance(goal.get('y'), (int, float)):
        summary['distance_m'] = math.hypot(goal['x'] - pose[0], goal['y'] - pose[1])
    return summary


STATUS_FIELDS = ('run_id', 'state', 'reason', 'elapsed', 'remaining', 'time_limit_enabled', 'time_source', 'observed_views',
                 'settled_arrivals', 'translation_stalls', 'rear_turns', 'health_pauses', 'health_problem',
                 'navigation_retries', 'navigation_goals_given_up', 'navigation_retry_reason', 'deferred_targets', 'last_navigation_result', 'readiness', 'stop_confirmed',
                 'rgb_candidate', 'retired_frontiers', 'marker_range_limit')


def status_digest(status):
    """The part of /osp/status the page shows; drops the large coverage arrays."""
    return {key: status.get(key) for key in STATUS_FIELDS if key in status}


def transform_point(point, transform):
    """Apply a planar TF transform to a point in the source frame."""
    x, y, yaw = transform
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c*point[0] - s*point[1], y + s*point[0] + c*point[1]


def map_cell(grid, resolution, origin, robot, *, costmap=False):
    """Occupancy value under base_link, honoring the map origin yaw."""
    if grid is None or robot is None or not math.isfinite(resolution) or resolution <= 0:
        return {'reason': 'map_or_pose_unavailable'}
    height, width = grid.shape
    ox, oy, yaw = origin
    dx, dy = robot[0] - ox, robot[1] - oy
    c, s = math.cos(yaw), math.sin(yaw)
    x = math.floor((c*dx + s*dy) / resolution)
    y = math.floor((-s*dx + c*dy) / resolution)
    if not (0 <= x < width and 0 <= y < height):
        return {'x': x, 'y': y, 'reason': 'outside_map'}
    value = int(grid[y, x])
    if costmap:
        reason = ('unknown' if value < 0 else 'lethal' if value >= 100 else
                  'inscribed' if value == 99 else 'inflated' if value > 0 else 'free')
    else:
        reason = 'unknown' if value < 0 else 'occupied' if value > 50 else 'free'
    return {'x': x, 'y': y, 'value': value, 'reason': reason}


def scan_summary(scan):
    if scan is None:
        return {'available': False}
    finite = [float(r) for r in scan.ranges if math.isfinite(r) and scan.range_min < r < scan.range_max]
    return {'available': True, 'frame': scan.header.frame_id, 'samples': len(scan.ranges),
            'valid_returns': len(finite), 'min_range_m': min(finite) if finite else None,
            'within_25cm_from_laser': sum(r < .25 for r in finite)}


def valid_request(headers, token):
    """A command must come from this board page: same origin, JSON, current token.

    Rejects GET-triggered actions, cross-site form posts and DNS-rebinding host names.
    """
    host, origin = headers.get('Host', ''), headers.get('Origin', '')
    try:
        parsed = urlsplit(origin)
        name = urlsplit('http://' + host).hostname
        if name != 'localhost':
            ipaddress.ip_address(name)
    except (ValueError, TypeError):
        return False
    return (parsed.scheme in ('http', 'https') and parsed.netloc == host
            and headers.get('Content-Type', '').split(';', 1)[0] == 'application/json'
            and hmac.compare_digest(headers.get('X-OSP-Control-Token', '').encode(), token.encode()))


def battery_summary(samples, docks, now):
    """Prefer the newest battery measurement across the bridge and robot topics."""
    if not samples:
        return dict(percentage=None, state='수신 대기', stale=True, age_s=None)
    value = max(samples.values(), key=lambda item: item['stamp'] or item['received'])
    age = max(0., now-value['received'], now-value['stamp'] if value['stamp'] else 0.)
    stale = age > 15.
    dock = max(docks.values(), key=lambda item: item['stamp'] or item['received']) if docks else None
    docked = (dock['docked'] if dock and now-dock['received'] <= 15.
              and (not dock['stamp'] or now-dock['stamp'] <= 15.) else None)
    status, current = value['status'], value['current']
    state = {1:'충전 중', 2:'방전 중', 3:'충전 중지', 4:'완충'}.get(status,'충전 상태 미확인')
    if status == 0 and docked and current is not None and current > .05:
        state = '충전 중 (전류 기준)'
    if stale:
        state = '수신 지연 · 마지막 값'
    return dict(percentage=value['percentage'], voltage=value['voltage'], current=current,
                state=state, stale=stale, age_s=round(age,1), docked=docked, source=value['source'])
