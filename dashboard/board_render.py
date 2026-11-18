"""Map and near-range LiDAR images for the live robot board (OpenCV, BGR)."""
import math

import cv2
import numpy as np

BLUE = (94, 48, 20)       # unknown space and background
FREE = (228, 215, 192)
OCCUPIED = (39, 27, 15)
PLAN = (0, 215, 255)      # Nav2 global plan, yellow
GOAL = (230, 220, 75)     # current mission goal, cyan
TRAIL = (104, 203, 93)    # driven path, green
ROBOT = (90, 90, 255)     # robot, red
MARKER = {'seen': (150, 150, 150), 'confirmed': (20, 160, 255), 'approached': (110, 235, 140)}
SIZE = 720
COST_LOW = (152, 154, 175)
COST_HIGH = (44, 126, 247)
COST_INSCRIBED = (117, 68, 237)
COST_LETHAL = (31, 23, 159)


def render_map(grid, resolution, origin, plan=(), robot=None, trail=(), markers=(), goal=None, *, costmap=False):
    """Draw an occupancy or Nav2 cost grid with overlays in that grid's frame."""
    height, width = grid.shape
    padding = 20
    usable = SIZE-2*padding
    scale = min(usable/width, usable/height)
    size = (max(1, round(width*scale)), max(1, round(height*scale)))
    canvas = np.full((size[1]+2*padding, size[0]+2*padding, 3), BLUE, np.uint8)
    view = canvas[padding:-padding, padding:-padding]
    colors = np.full((*grid.shape, 3), BLUE, np.uint8)
    if costmap:
        colors[grid == 0] = FREE
        inflated = (grid > 0) & (grid < 99)
        weight = (grid[inflated][:, None]-1) / 97.
        colors[inflated] = np.array(COST_LOW) + weight*(np.array(COST_HIGH)-COST_LOW)
        colors[grid == 99] = COST_INSCRIBED
        colors[grid >= 100] = COST_LETHAL
    else:
        colors[(grid >= 0) & (grid <= 50)] = FREE
        colors[grid > 50] = OCCUPIED
    view[:] = cv2.resize(colors[::-1], size, interpolation=cv2.INTER_NEAREST)
    ox, oy, yaw = origin
    c, s = math.cos(yaw), math.sin(yaw)

    def pixel(point):
        dx, dy = point[0]-ox, point[1]-oy
        gx, gy = (c*dx+s*dy)/resolution, (-s*dx+c*dy)/resolution
        return round(gx*size[0]/width), round((height-gy)*size[1]/height)

    def line(points, color, thickness):
        if len(points) > 1:
            cv2.polylines(view, [np.array([pixel(p) for p in points], np.int32)], False, color, thickness, cv2.LINE_AA)

    line(list(trail), TRAIL, 2)
    line(list(plan), PLAN, 3)
    if goal is not None and goal.get('x') is not None:
        point = pixel((goal['x'], goal['y']))
        cv2.circle(view, point, 7, GOAL, 2)
        if goal.get('yaw') is not None:
            tip = pixel((goal['x']+.35*math.cos(goal['yaw']), goal['y']+.35*math.sin(goal['yaw'])))
            cv2.arrowedLine(view, point, tip, GOAL, 2, tipLength=.35)
    for marker in markers:
        kind = 'approached' if marker['approached'] else 'confirmed' if marker['confirmed'] else 'seen'
        point = pixel((marker['x'], marker['y']))
        cv2.circle(view, point, 8, MARKER[kind], 2)
        cv2.putText(view, str(marker['id']), (point[0]+10, point[1]+5), cv2.FONT_HERSHEY_SIMPLEX, .55,
                    MARKER[kind], 2, cv2.LINE_AA)
    if robot is not None:
        point = pixel(robot)
        cv2.circle(view, point, 9, (252, 245, 229), 2, cv2.LINE_AA)
        cv2.circle(view, point, 7, ROBOT, -1)
        cv2.arrowedLine(view, point, pixel((robot[0]+.45*math.cos(robot[2]), robot[1]+.45*math.sin(robot[2]))),
                        ROBOT, 2, tipLength=.3)
    return canvas


def render_scan(ranges, angle_min, angle_increment, range_min, range_max, laser_pose, body_radius=.189,
                view_range=1.5):
    """Returns within view_range of the robot, drawn in base_link (+x right on screen, +y up)."""
    canvas = np.full((640, 640, 3), (48, 35, 25), np.uint8)
    scale = 290/view_range
    cv2.circle(canvas, (320, 320), 290, (70, 60, 50), 1)
    center = (320, 320)
    lx, ly, lyaw = laser_pose
    cv2.circle(canvas, center, round(body_radius*scale), (110, 90, 75), 2)
    cv2.line(canvas, center, (320+round(.25*scale), 320), (100, 80, 80), 1)
    near = 0
    for index, distance in enumerate(ranges):
        if not (math.isfinite(distance) and range_min < distance < min(range_max, view_range)):
            continue
        angle = lyaw+angle_min+index*angle_increment
        x, y = lx+distance*math.cos(angle), ly+distance*math.sin(angle)
        px, py = 320+round(x*scale), 320-round(y*scale)
        if 0 <= px < 640 and 0 <= py < 640:
            near += 1
            cv2.circle(canvas, (px, py), 2, (75, 220, 230), -1)
    cv2.circle(canvas, (320+round(lx*scale), 320-round(ly*scale)), 5, (255, 255, 255), -1)
    cv2.circle(canvas, center, 5, (140, 235, 110), -1)
    cv2.putText(canvas, f'BASE_LINK  +X RIGHT  |  BODY r={body_radius:.3f} m  |  {near} returns < {view_range:.2f} m',
                (20, 30), cv2.FONT_HERSHEY_SIMPLEX, .48, (235, 235, 225), 1, cv2.LINE_AA)
    return canvas
