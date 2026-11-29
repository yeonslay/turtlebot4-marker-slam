"""Generate configured Gazebo test rooms with real geometric ArUco patterns."""
from pathlib import Path
import math
import json
from copy import deepcopy
import secrets

import cv2
import numpy as np
import yaml
from scipy import ndimage
from osp_project.core import Grid


LEG_FACE_DIRECTIONS = ('west','south','east','north')


def load_scene(name=None,config_path='resources/simulation.yaml'):
    config = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
    name = config['scenario'] if name is None else name
    return dict(name=name,**config['scenes'][name])


def scene_bounds(scene):
    width,length = scene['room_size']
    depth = scene.get('south_recess',{}).get('depth',0.)
    return -width/2,width/2,-length/2-depth,length/2


def room_wall_segments(scene):
    """Wall centerlines, ordered counterclockwise from the southwest corner."""
    width,length = scene['room_size']
    west,east,south,north = -width/2,width/2,-length/2,length/2
    if 'south_recess' in scene:
        recess = scene['south_recess']
        left,right,back = recess['x_min'],recess['x_max'],south-recess['depth']
        segments = [('south_west',(west,south),(left,south)),
                    ('south_recess_west',(left,south),(left,back)),
                    ('south_recess',(left,back),(right,back)),
                    ('south_recess_east',(right,back),(right,south)),
                    ('south_east',(right,south),(east,south))]
    else:
        segments = [('south',(west,south),(east,south))]
    return segments + [('east',(east,south),(east,north)),('north',(east,north),(west,north)),
                       ('west',(west,north),(west,south))]


def scene_grid(scene,resolution=.05):
    """Collision footprint for offline reachability/occlusion checks, not robot input."""
    xmin,xmax,ymin,ymax = scene_bounds(scene)
    x,y = np.meshgrid(np.arange(xmin+resolution/2,xmax,resolution),
                      np.arange(ymin+resolution/2,ymax,resolution))
    south_face = -ymax+.05
    if 'south_recess' in scene:
        recess = scene['south_recess']
        between_returns = (x > recess['x_min']+.05) & (x < recess['x_max']-.05)
        south_face = np.where(between_returns,ymin+.05,south_face)
    occupied = (np.abs(x) >= xmax-.05) | (y >= ymax-.05) | (y <= south_face)
    bodies = list(scene['partitions'])+list(scene['obstacles'])
    if scene.get('furniture'):
        from osp_project.demo_room import furniture_parts
        # Robot-height collision footprint: tabletops do not become solid columns.
        for part in furniture_parts(scene):
            pitch = part.get('pitch',0.)
            vertical = abs(part['height']*math.cos(pitch))+abs(part['sx']*math.sin(pitch))
            if part['z']-vertical/2 < .40:
                bodies.append(dict(part,sx=abs(part['height']*math.sin(pitch))+abs(part['sx']*math.cos(pitch))))
    for target in scene['targets']:
        if 'attached_to' in target or 'x' not in target:
            continue
        angle = target['yaw']
        bodies.append(dict(x=target['x']+.1*math.cos(angle),y=target['y']+.1*math.sin(angle),
                           sx=.2,sy=.8,yaw=angle))
    for body in bodies:
        c,s = math.cos(body['yaw']),math.sin(body['yaw'])
        dx,dy = x-body['x'],y-body['y']
        # Thin chair legs must survive the offline 5 cm truth raster, including
        # between cell centres. Gazebo collision geometry retains the exact size.
        margin = resolution/2*(abs(c)+abs(s)) if body.get('conservative_raster') else 0.
        occupied |= (np.abs(c*dx+s*dy) <= body['sx']/2+margin) & (np.abs(-s*dx+c*dy) <= body['sy']/2+margin)
    return occupied.astype(np.int16)*100


def paper_half_width(target):
    if 'paper_margin' in target:
        return target['size']/2+target['paper_margin']
    return target['size']*.65


def target_hidden(scene,pose,target,grid=None):
    """Simulator-only visibility test, including the paper's horizontal extent."""
    normal = np.array([math.cos(target['yaw']),math.sin(target['yaw'])])
    position = np.array([pose['x'],pose['y']])
    face = np.array([target['x'],target['y']])
    mount = target['attached_to']
    fitted_marker = mount.startswith(('column_','table_'))
    half_paper = paper_half_width(target)
    if not mount.startswith('wall_'):
        behind = np.dot(position-face,normal) >= scene['randomization']['hidden_margin']
        if behind or not fitted_marker:
            return bool(behind)
    if 'yaw' in pose and (fitted_marker or scene.get('randomization',{}).get('parked_chairs',False)):
        delta = face-position
        bearing = math.atan2(delta[1],delta[0])-pose['yaw']
        heading_error = abs(math.atan2(math.sin(bearing),math.cos(bearing)))
        angular_radius = math.asin(min(1.,half_paper/max(np.linalg.norm(delta),.001)))
        # Allow a 10-degree margin for the 66-degree camera and start pose error.
        if heading_error > math.radians(43.)+angular_radius:
            return True
    if grid is None:
        xmin,_,ymin,_ = scene_bounds(scene)
        grid = Grid(scene_grid(scene),.05,(xmin,ymin,0.))
    tangent = np.array([-normal[1],normal[0]])
    endpoint_offset = .04 if fitted_marker else .02
    return all(not grid.line_clear(position,face-normal*endpoint_offset+tangent*offset)
               for offset in (-half_paper,0.,half_paper))


def clear_frontal_view(target,grid,labels,component):
    """Reserve an unoccluded, reachable paper view in scenes with parked chairs."""
    face = np.array([target['x'],target['y']])
    normal = np.array([math.cos(target['yaw']),math.sin(target['yaw'])])
    tangent = np.array([-normal[1],normal[0]])
    rim = paper_half_width(target)
    for distance in (.75,1.,1.25):
        view = face-distance*normal
        row,col = grid.index(*view)
        if not grid.inside(row,col) or labels[row,col] != component:
            return False
        if not all(grid.line_clear(view,face-.04*normal+side*tangent) for side in (-rim,0.,rim)):
            return False
    if target['attached_to'].startswith('wall_'):
        # Check the strip from the wall to the viewing positions at robot height.
        # A clear ray through a gap in a chair frame is not sufficient.
        for forward in np.arange(.105,1.33,.025):
            for lateral in np.linspace(-.34,.34,29):
                row,col = grid.index(*(face-forward*normal+lateral*tangent))
                if not grid.inside(row,col) or grid.cells[row,col] != 0:
                    return False
    return True


def sample_body_marker_faces(body,target,rng,*,centered=False):
    for side in range(4):
        yaw = body['yaw']+side*math.pi/2
        inward = np.array([math.cos(yaw),math.sin(yaw)])
        tangent = np.array([-inward[1],inward[0]])
        depth,breadth = (body['sx'],body['sy']) if side % 2 == 0 else (body['sy'],body['sx'])
        slide = breadth/2-paper_half_width(target)-.08
        if slide < 0 and not centered:
            continue
        offset = 0. if centered else rng.uniform(-slide,slide)
        face = np.array([body['x'],body['y']])-inward*depth/2+tangent*offset
        yield dict(target,x=float(face[0]),y=float(face[1]),yaw=float(yaw),attached_to=body['name']),face,inward,tangent


def column_marker_candidates(scene,columns,target,targets,poses,grid,labels,component,rng):
    half_paper = paper_half_width(target)
    candidates = []
    for column in columns:
        if not half_paper < target.get('z',.35) < column['height']-half_paper:
            continue
        for candidate,face,inward,tangent in sample_body_marker_faces(column,target,rng):
            if scene.get('appearance') == 'demo_room':
                # On a flush column face the wall skirt can cover the paper.
                face = face-inward*.025
                candidate.update(x=float(face[0]),y=float(face[1]))
            if any(np.linalg.norm(face-[t['x'],t['y']])<.75 for t in targets):
                continue
            view = face-inward
            row,col = grid.index(*view)
            if not grid.inside(row,col) or labels[row,col] != component:
                continue
            if not all(grid.line_clear(view,face-inward*.04+tangent*offset)
                       for offset in (-half_paper,0.,half_paper)):
                continue
            if all(target_hidden(scene,pose,candidate,grid) for pose in poses):
                candidates.append(candidate)
    return candidates


def table_leg_marker_candidates(scene,legs,target,targets,poses,grid,labels,component,rng):
    """Centre the paper on a permitted leg face with a reachable frontal view."""
    half_paper = paper_half_width(target)
    height = target.get('z',.35)
    viewing_distance = .8
    allowed_faces = scene['randomization'].get('table_leg_marker_faces')
    leg_bounds = [(part['name'],np.array([part['x'],part['y']]),math.hypot(part['sx'],part['sy'])/2)
                  for part,_ in legs]
    candidates = []
    for leg,table_center in legs:
        if abs(height-leg['z'])+half_paper >= leg['height']/2:
            continue
        for candidate,face,inward,tangent in sample_body_marker_faces(leg,target,rng,centered=True):
            face_direction = LEG_FACE_DIRECTIONS[round(candidate['yaw']/(math.pi/2))%4]
            if allowed_faces is None and np.dot(face-table_center,inward) >= 0:
                continue
            if allowed_faces is not None and face_direction not in allowed_faces:
                continue
            if any(np.linalg.norm(face-[t['x'],t['y']])<.75 for t in targets):
                continue
            # The grid skips the endpoint cell. Check adjacent legs in the
            # viewing strip explicitly, including legs on joined tables.
            if any(name != leg['name'] and -viewing_distance-radius <= (center-face) @ inward <= radius
                   and abs((center-face) @ tangent) <= half_paper+radius
                   for name,center,radius in leg_bounds):
                continue
            # A narrow leg yields more consecutive laser points at this range.
            view = face-inward*viewing_distance
            row,col = grid.index(*view)
            if not grid.inside(row,col) or labels[row,col] != component:
                continue
            if not all(grid.line_clear(view,face-inward*.04+tangent*offset)
                       for offset in (-half_paper,0.,half_paper)):
                continue
            if all(target_hidden(scene,pose,candidate,grid) for pose in poses):
                candidates.append(candidate)
    return candidates


def randomize_layout(scene,rng):
    """Optionally vary box placement and marker dimensions. Simulator-only.

    Off unless the randomization block asks for it, so existing seeds replay.
    Relocated boxes keep 0.75 m free around them and 1.6 m between centres, so
    every face stays reachable and no aisle is sealed.
    """
    cfg = scene['randomization']
    scale = cfg.get('marker_scale',1.)
    if scale != 1.:
        for target in scene['targets']:
            target['size'] = round(target['size']*scale,3)
    margin_range = cfg.get('marker_paper_margin_range')
    if margin_range is not None:
        if not isinstance(margin_range,(list,tuple)) or len(margin_range) != 2:
            raise ValueError('marker_paper_margin_range requires two values in metres')
        minimum,maximum = map(float,margin_range)
        if not 0. <= minimum <= maximum or not math.isfinite(maximum):
            raise ValueError('marker_paper_margin_range must be finite, nonnegative and ordered')
        for target,margin in zip(scene['targets'],rng.uniform(minimum,maximum,len(scene['targets']))):
            target['paper_margin'] = float(margin)
    relocate,extra = cfg.get('relocate_obstacles',False),int(cfg.get('extra_obstacles',0))
    yaw_jitter = cfg.get('obstacle_yaw_jitter',0.)
    if not (relocate or extra or yaw_jitter):
        return
    xmin,_,ymin,_ = scene_bounds(scene)
    resolution = .05
    static = scene_grid(dict(scene,obstacles=[],targets=[]),resolution)
    clearance = ndimage.distance_transform_edt(np.pad(static == 0,1))[1:-1,1:-1]*resolution
    bodies = [dict(body) for body in scene['obstacles']]
    originals = len(bodies)
    bodies += [dict(bodies[i % originals],name=f'distractor_{i}') for i in range(extra)]
    placed = [] if relocate else [np.array([b['x'],b['y']]) for b in bodies[:originals]]
    for index,body in enumerate(bodies):
        if yaw_jitter:
            body['yaw'] = float(body['yaw']+rng.uniform(-yaw_jitter,yaw_jitter))
        if not relocate and index < originals:
            continue
        options = np.argwhere(clearance >= math.hypot(body['sx'],body['sy'])/2+.75)
        for _ in range(500):
            row,col = options[rng.integers(len(options))]
            point = np.array([xmin+(col+.5)*resolution,ymin+(row+.5)*resolution])
            if all(np.linalg.norm(point-other) >= 1.6 for other in placed):
                break
        else:
            raise ValueError('Could not place a randomized obstacle with the required clearance')
        placed.append(point)
        body.update(x=float(point[0]),y=float(point[1]))
    scene['obstacles'] = bodies


def randomize_scene(template,seed):
    """Sample a start and hidden wall, box, column or table-leg targets."""
    scene = deepcopy(template)
    rng = np.random.default_rng(seed)
    scene['seed'] = int(seed)
    cfg = scene['randomization']
    randomize_layout(scene,rng)
    parked = cfg.get('parked_chairs',False)
    if parked:
        from osp_project.demo_room import place_wall_chairs
        scene['furniture']['chairs']['wall_placements'] = place_wall_chairs(scene,rng)
        scene['description'] = 'Perimeter chair storage with 40 seated people and a clear four-sided aisle'
        scene['reconstruction_notes'] = ['92 chairs at the walls, 40 occupied. The central tables have no chairs.',
                                         'The east and west walls have at most one row. The perimeter aisle is open.']
    wall_count = cfg.get('wall_marker_count',0)
    if not 0 <= wall_count < len(scene['targets']):
        raise ValueError('wall_marker_count must retain at least one non-wall target')
    column_probability = float(cfg.get('column_marker_probability',0.))
    if not 0. <= column_probability <= 1.:
        raise ValueError('column_marker_probability must be between 0 and 1')
    columns = [body for body in scene['partitions'] if body['name'].startswith('column_')]
    if column_probability and not columns:
        raise ValueError('column_marker_probability requires at least one column')
    leg_probability = float(cfg.get('table_leg_marker_probability',0.))
    if not 0. <= leg_probability <= 1.:
        raise ValueError('table_leg_marker_probability must be between 0 and 1')
    if leg_probability and (scene.get('appearance') != 'demo_room' or not scene.get('furniture')):
        raise ValueError('table_leg_marker_probability requires a furnished demo room')
    if leg_probability:
        leg_marker_size = float(cfg.get('table_leg_marker_size',.10))
        if not math.isfinite(leg_marker_size) or leg_marker_size <= 0.:
            raise ValueError('table_leg_marker_size must be finite and positive')
        leg_marker_margin = cfg.get('table_leg_marker_margin')
        if leg_marker_margin is not None:
            leg_marker_margin = float(leg_marker_margin)
            if not math.isfinite(leg_marker_margin) or leg_marker_margin < 0.:
                raise ValueError('table_leg_marker_margin must be finite and nonnegative')
        allowed_faces = cfg.get('table_leg_marker_faces')
        if allowed_faces is not None and (not isinstance(allowed_faces,(list,tuple)) or not allowed_faces
                                         or any(face not in LEG_FACE_DIRECTIONS for face in allowed_faces)):
            raise ValueError('table_leg_marker_faces must list north, east, south or west')
    use_leg = bool(leg_probability and rng.random() < leg_probability)
    use_column = bool(not use_leg and column_probability and rng.random() < column_probability)
    legs = []
    if use_leg:
        from osp_project.demo_room import furniture_parts, table_layout
        centers = {t['name']: np.array([t['x'],t['y']]) for t in table_layout(scene)}
        legs = [(part,centers[part['name'].rsplit('_leg_',1)[0]]) for part in furniture_parts(scene)
                if part['name'].startswith('table_') and '_leg_' in part['name']]
    box_end = len(scene['targets'])-int(use_leg or use_column)
    width,length = scene['room_size']
    xmin,_,ymin,_ = scene_bounds(scene)
    resolution = .05
    cells = scene_grid(scene,resolution)
    visibility_grid = Grid(cells,resolution,(xmin,ymin,0.))
    clearance = ndimage.distance_transform_edt(np.pad(cells == 0,1))[1:-1,1:-1]*resolution
    labels,_ = ndimage.label(clearance >= .30)
    positions = np.argwhere(clearance >= cfg['spawn_clearance'])
    if len(positions) == 0:
        raise ValueError('No collision-free spawn positions for the configured clearance')
    for _ in range(500):
        row,col = positions[rng.integers(len(positions))]
        spawn = visibility_grid.world(row,col)
        angle = float(rng.uniform(-math.pi,math.pi))
        # The stock Undock action reverses ~0.35m then turns by pi.
        start = spawn-.35*np.array([math.cos(angle),math.sin(angle)])
        start_yaw = math.atan2(-math.sin(angle),-math.cos(angle))
        poses = [dict(x=float(p[0]),y=float(p[1]),yaw=yaw) for p,yaw in ((spawn,angle),(start,start_yaw))]
        component = labels[row,col]
        targets = []
        target_order = rng.permutation(scene['targets'])
        indices = rng.choice(len(scene['obstacles']),box_end-wall_count,replace=False)
        for target,index in zip(target_order[wall_count:box_end],indices):
            body = scene['obstacles'][index]
            candidates = []
            for candidate,face,inward,_ in sample_body_marker_faces(body,target,rng):
                # Behind the printed plane at both endpoints, independently of camera yaw.
                if min(np.dot(spawn-face,inward),np.dot(start-face,inward)) < cfg['hidden_margin']:
                    continue
                view = face-inward
                vr,vc = visibility_grid.index(*view)
                if not visibility_grid.inside(vr,vc):
                    continue
                if labels[vr,vc] != labels[row,col]:
                    continue
                if not visibility_grid.line_clear(view,face-inward*.04):
                    continue
                if parked and not clear_frontal_view(candidate,visibility_grid,labels,component):
                    continue
                candidates.append(candidate)
            if not candidates:
                break
            targets.append(candidates[rng.integers(len(candidates))])
        if len(targets) != len(indices):
            continue
        if use_leg:
            target = dict(target_order[-1],size=leg_marker_size)
            target['paper_margin'] = (target.get('paper_margin',.005) if leg_marker_margin is None
                                      else leg_marker_margin)
            candidates = table_leg_marker_candidates(scene,legs,target,targets,poses,
                                                     visibility_grid,labels,labels[row,col],rng)
            if not candidates:
                continue
            targets.append(candidates[rng.integers(len(candidates))])
        elif use_column:
            candidates = column_marker_candidates(scene,columns,target_order[-1],targets,poses,
                                                  visibility_grid,labels,labels[row,col],rng)
            if parked:
                candidates = [t for t in candidates if clear_frontal_view(t,visibility_grid,labels,component)]
            if not candidates:
                continue
            targets.append(candidates[rng.integers(len(candidates))])
        for target in target_order[:wall_count]:
            candidates = []
            half_paper = paper_half_width(target)
            for name,yaw,center,tangent,span in [
                    ('east',0.,[width/2-.05,0.],[0.,1.],length),
                    ('west',math.pi,[-width/2+.05,0.],[0.,1.],length),
                    ('north',math.pi/2,[0.,length/2-.05],[1.,0.],width),
                    ('south',-math.pi/2,[0.,-length/2+.05],[1.,0.],width)]:
                for slide in rng.uniform(-span/2+.6,span/2-.6,40):
                    face = np.asarray(center)+np.asarray(tangent)*slide
                    if name == 'south' and 'south_recess' in scene:
                        recess = scene['south_recess']
                        margin = half_paper+.05
                        if min(abs(slide-recess['x_min']),abs(slide-recess['x_max'])) <= margin:
                            continue
                        if recess['x_min'] < slide < recess['x_max']:
                            face[1] -= recess['depth']
                    # Demo room has a 13 mm visual skirt in front of the wall.
                    # Mount the paper outside that trim, not inside it.
                    if scene.get('appearance') == 'demo_room':
                        face -= .025*np.array([math.cos(yaw),math.sin(yaw)])
                    candidate = dict(target,x=float(face[0]),y=float(face[1]),yaw=yaw,attached_to='wall_'+name)
                    if any(np.linalg.norm(face-[t['x'],t['y']])<.75 for t in targets):
                        continue
                    view = face-np.array([math.cos(yaw),math.sin(yaw)])
                    vr,vc = visibility_grid.index(*view)
                    if (visibility_grid.inside(vr,vc) and labels[vr,vc] == labels[row,col]
                            and all(visibility_grid.line_clear(view,
                                face-np.array([math.cos(yaw),math.sin(yaw)])*.04+np.asarray(tangent)*offset)
                                for offset in (-half_paper,0.,half_paper))
                            and all(target_hidden(scene,p,candidate,visibility_grid) for p in poses)
                            and (not parked or clear_frontal_view(candidate,visibility_grid,labels,component))):
                        candidates.append(candidate)
            if not candidates:
                break
            targets.append(candidates[rng.integers(len(candidates))])
        if len(targets) == len(scene['targets']):
            scene['targets'] = targets
            scene['robot_spawn'] = dict(x=float(spawn[0]),y=float(spawn[1]),yaw=angle)
            scene['robot_start_expected'] = dict(x=float(start[0]),y=float(start[1]),yaw=start_yaw)
            return scene
    raise ValueError('Could not construct reachable markers hidden from the sampled start')


def evaluate_map(grid,scene,matrix,translation,start):
    """Evaluate raw SLAM against simulator geometry with a fixed initial alignment.

    Unknown cells never count as correct. Inaccessible solid interiors are not
    included in the observable-floor denominator. Boundaries are evaluated separately.
    """
    truth = scene_grid(scene)
    resolution = .05
    xmin,_,ymin,_ = scene_bounds(scene)
    rows,cols = np.indices(truth.shape)
    world = np.column_stack((xmin+(cols.ravel()+.5)*resolution,ymin+(rows.ravel()+.5)*resolution))
    mapped = world @ np.asarray(matrix).T+translation
    ox,oy,angle = grid.origin
    delta = mapped-[ox,oy]
    c,s = math.cos(angle),math.sin(angle)
    cc = np.floor((c*delta[:,0]+s*delta[:,1])/grid.resolution).astype(int)
    rr = np.floor((-s*delta[:,0]+c*delta[:,1])/grid.resolution).astype(int)
    inside = (rr>=0)&(cc>=0)&(rr<grid.cells.shape[0])&(cc<grid.cells.shape[1])
    estimated = np.full(len(world),-1,dtype=int)
    estimated[inside] = grid.cells[rr[inside],cc[inside]]
    estimated = estimated.reshape(truth.shape)
    distance = ndimage.distance_transform_edt(np.pad(truth==0,1))[1:-1,1:-1]*resolution
    labels,_ = ndimage.label(distance >= .23)
    sr,sc = int((start[1]-ymin)/resolution),int((start[0]-xmin)/resolution)
    reachable = (labels == labels[sr,sc]) & (labels > 0)
    boundary = (truth>=65)&ndimage.binary_dilation(truth==0)
    mapped_occupied = grid.cells>=65
    boundary_distance = np.full(len(world),np.inf)
    if mapped_occupied.any():
        distances = ndimage.distance_transform_edt(~mapped_occupied)*grid.resolution
        boundary_distance[inside] = distances[rr[inside],cc[inside]]
    matched = boundary & (boundary_distance.reshape(truth.shape)<=.15)
    known = estimated>=0
    correct_free = known & (estimated<=25)
    actual_boundary_distance = ndimage.distance_transform_edt(~boundary)*resolution
    occupied = estimated>=65
    occupied_edge = occupied & ndimage.binary_dilation(~occupied)
    precision = float(np.mean(actual_boundary_distance[occupied_edge]<=.15)) if occupied_edge.any() else 0.
    denominator = int(reachable.sum())
    coverage = float(np.count_nonzero(known & reachable)/denominator)
    correct = float(np.count_nonzero(correct_free & reachable)/denominator)
    recall = float(matched.sum()/boundary.sum())
    metrics = dict(alignment='fixed_at_start',truth_resolution_m=resolution,
        reachable_floor_area_m2=denominator*resolution**2,
        observed_floor_fraction=coverage,correct_free_floor_fraction=correct,
        boundary_recall_015m=recall,boundary_precision_015m=precision,
        thresholds=dict(correct_free_floor_fraction=.95,boundary_recall_015m=.90,boundary_precision_015m=.90),
        passed=bool(correct>=.95 and recall>=.90 and precision>=.90))
    return metrics,dict(truth=truth,estimated=estimated,reachable=reachable,boundary=boundary,matched=matched)


def box(name,pose,size,color,collision=True):
    geometry = f'<geometry><box><size>{size}</size></box></geometry>'
    return (f'<model name="{name}"><static>true</static><pose>{pose}</pose><link name="link">'
            +(f'<collision name="collision">{geometry}</collision>' if collision else '')
            +f'<visual name="visual">{geometry}<material><ambient>{color}</ambient>'
            +f'<diffuse>{color}</diffuse></material></visual></link></model>')


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',default='resources/simulation.yaml')
    args = parser.parse_args()
    output = Path('run/simulation')
    output.mkdir(parents=True,exist_ok=True)
    scene = load_scene(config_path=args.config)
    if scene.get('randomization',{}).get('enabled',False):
        seed = scene['randomization']['seed']
        scene = randomize_scene(scene,secrets.randbits(32) if seed is None else seed)
    xmin,xmax,ymin,ymax = scene_bounds(scene)
    content = ['''<?xml version="1.0"?><sdf version="1.9"><world name="warehouse">
    <physics name="physics" type="ignored"><max_step_size>0.001</max_step_size><real_time_factor>1</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <scene><ambient>0.8 0.8 0.8 1</ambient><background>0.6 0.6 0.6 1</background><shadows>false</shadows></scene>
    <light type="directional" name="sun"><pose>0 0 10 0 0 0</pose><diffuse>0.8 0.8 0.8 1</diffuse><direction>-0.3 0.2 -1</direction><cast_shadows>false</cast_shadows></light>
    ''']
    height = scene.get('wall_height',1.2)
    content.append(box('floor',f'0 {(ymin+ymax)/2} -.05 0 0 0',f'{xmax-xmin+2} {ymax-ymin+2} .1',
                       scene.get('floor_color','.7 .7 .7 1')))
    for name,(ax,ay),(bx,by) in room_wall_segments(scene):
        pose = f'{(ax+bx)/2} {(ay+by)/2} {height/2} 0 0 0'
        size = f'{abs(bx-ax) or .1} {abs(by-ay) or .1} {height}'
        content.append(box(name,pose,size,scene.get('wall_color','.6 .65 .7 1')))
    for category,color in [('partitions','.65 .55 .40 1'),('obstacles','.2 .4 .8 1')]:
        for body in scene[category]:
            content.append(box(body['name'],f"{body['x']} {body['y']} {body['height']/2} 0 0 {body['yaw']}",
                               f"{body['sx']} {body['sy']} {body['height']}",
                               body.get('color',scene.get('partition_color',color) if category=='partitions' else color)))
    if scene.get('appearance')=='demo_room':
        from osp_project.demo_room import demo_visuals, table_layout, chair_layout
        content.extend(demo_visuals(scene,output))
        if scene.get('furniture'):
            scene['furniture_layout'] = dict(tables=table_layout(scene),chairs=chair_layout(scene))
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    for target in scene['targets']:
        marker_id,x,y,yaw,size = [target[key] for key in ('id','x','y','yaw','size')]
        marker_height = target.get('z', .35)
        cells = dictionary.markerSize+2
        pattern = (cv2.aruco.generateImageMarker(dictionary,marker_id,cells)
                   if hasattr(cv2.aruco,'generateImageMarker') else cv2.aruco.drawMarker(dictionary,marker_id,cells))
        content.append(f'<model name="target_{marker_id}"><static>true</static><pose>{x} {y} 0 0 0 {yaw}</pose>')
        if 'attached_to' not in target:
            content.append(box('support','.10 0 .5 0 0 0','.20 .8 1','.5 .5 .5 1'))
        paper_size = 2*paper_half_width(target)
        content.append(box('paper',f'-.002 0 {marker_height} 0 0 0',f'.002 {paper_size} {paper_size}','1 1 1 1',False))
        for row in range(cells):
            for col in range(cells):
                if pattern[row,col] == 0:
                    # Looking toward +x: image right is -y, image up is +z.
                    cy = size/2-(col+.5)*size/cells
                    cz = marker_height+size/2-(row+.5)*size/cells
                    content.append(box(f'cell_{row}_{col}',f'-.004 {cy} {cz} 0 0 0',
                                       f'.002 {size/cells} {size/cells}','0 0 0 1',False))
        content.append('</model>')
    content.append('</world></sdf>')
    path = output/'room.sdf'
    path.write_text('\n'.join(content),encoding='utf-8')
    (output/'scene.json').write_text(json.dumps(scene,indent=2),encoding='utf-8')
    if 'seed' in scene:
        archive = output/f"seed_{scene['seed']}"
        archive.mkdir(parents=True,exist_ok=True)
        (archive/'scene.json').write_bytes((output/'scene.json').read_bytes())
        (archive/'room.sdf').write_bytes(path.read_bytes())
    print(path.resolve())
    if 'seed' in scene:
        print('Random scene seed:',scene['seed'],'expected start:',scene['robot_start_expected'])


if __name__ == '__main__':
    main()
