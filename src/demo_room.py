"""Procedural Gazebo materials, colliding furniture and decorative room surfaces.

The floor is painted, not a raised race course. Photo/plan pixels are only tracing
coordinates here; this module never reads or modifies the reference photographs.
"""
import math
import json
from pathlib import Path

import cv2
import numpy as np

from osp_project.sim_world import box, room_wall_segments, scene_bounds


def table_layout(scene):
    cfg = scene['furniture']
    xmin,xmax,ymin,ymax = cfg['wood_bounds']
    pitch,width,margin = cfg['seat_pitch'],cfg['table_width'],cfg['edge_margin']
    column_scale = float(cfg.get('column_spacing_scale',1.))
    row_scale = float(cfg.get('row_spacing_scale',1.))
    if column_scale <= 0 or row_scale <= 0:
        raise ValueError('Furniture spacing scales must be positive')
    anchor_x = float(cfg.get('column_spacing_anchor',(xmin+xmax)/2))
    anchor_y = float(cfg.get('row_spacing_anchor',(ymin+ymax)/2))
    edge_offset = width/2+.53  # Preserve the approved table centres.
    positions = np.linspace(xmin+margin+edge_offset,xmax-margin-edge_offset,5)
    positions = anchor_x+(positions-anchor_x)*column_scale
    tables = []
    for row,y in [('north',ymax-margin-3*pitch/2),('south',ymin+margin+3*pitch/2)]:
        y = anchor_y+(y-anchor_y)*row_scale
        for i,x in enumerate(positions):
            tables.append(dict(name=f'table_{row}_{i+1}',row=row,x=float(x),y=y,
                               sx=3*pitch,sy=width,yaw=math.pi/2,seats=3))
    seats = [3,5,3,5]
    gap = xmax-xmin-2*margin-sum(seats)*pitch
    left = xmin+margin+(gap-gap*column_scale)/2+(anchor_x-(xmin+xmax)/2)*(1-column_scale)
    middle_y = anchor_y+((ymin+ymax)/2-anchor_y)*row_scale
    for i,count in enumerate(seats):
        length = count*pitch
        tables.append(dict(name=f'table_middle_{i+1}',row='middle',x=left+length/2,
                           y=middle_y,sx=length,sy=width,yaw=0.,seats=count))
        left += length+(gap*column_scale if i==1 else 0.)
    return tables


def chair_layout(scene):
    """Optional seated or pulled-out chairs; all dimensions are estimates in metres."""
    cfg = scene['furniture'].get('chairs', {})
    if 'wall_placements' in cfg:
        return [dict(name=f'chair_{i+1:02d}',table=None,sx=cfg['width'],sy=cfg['depth'],**seat)
                for i,seat in enumerate(cfg['wall_placements'])]
    tables = {t['name']: t for t in table_layout(scene)}
    chairs = []
    jitter = cfg.get('jitter', {})
    pullout_min,pullout_max = jitter.get('pullout_range',[0.,0.])
    lateral_max,yaw_max = jitter.get('lateral_max',0.),jitter.get('yaw_max',0.)
    if not 0 <= pullout_min <= pullout_max or lateral_max < 0 or not 0 <= yaw_max < math.pi/2:
        raise ValueError('Chair jitter must have nonnegative offsets and an ordered pullout range')
    rng = np.random.default_rng(jitter.get('seed',0))
    bands = jitter.get('pullout_bands',[])
    if any(not 0 <= low <= high for low,high in bands):
        raise ValueError('Chair pullout bands must have nonnegative ordered ranges')
    phases = {}
    placements = cfg.get('placements', [])
    if cfg.get('all_long_sides'):
        overrides = {(p['table'], p['seat'], p.get('side', 1)): p for p in placements}
        placements = [dict(table=name, seat=seat, side=side,
                           **{k:v for k,v in overrides.get((name,seat,side),{}).items()
                              if k not in ('table','seat','side')})
                      for name,table in tables.items() for side in (-1,1) for seat in range(table['seats'])]
    for i, placement in enumerate(placements):
        table = tables[placement['table']]
        seat = placement['seat']
        side = placement.get('side', 1)
        if not isinstance(seat, int) or not 0 <= seat < table['seats'] or side not in (-1, 1):
            raise ValueError('Chair seat must index the table capacity and side must be -1 or 1')
        width, depth = cfg.get('width', .44), cfg.get('depth', .44)
        if bands:
            key=(placement['table'],side)
            if key not in phases:
                phases[key]=int(rng.integers(len(bands)))
            low,high=bands[(seat+phases[key])%len(bands)]
        else:
            low,high=pullout_min,pullout_max
        extra_pullout = float(rng.uniform(low,high))
        extra_lateral = float(rng.uniform(-lateral_max,lateral_max))
        extra_yaw = float(rng.uniform(-yaw_max,yaw_max))
        gap = cfg.get('table_gap', .08)-cfg.get('tuck_under',0.) + placement.get('pullout', 0.)+extra_pullout
        if min(width, depth) <= 0 or gap < -depth+.04:
            raise ValueError('Chair dimensions must be positive and backrest outside table edge')
        angle = table['yaw']
        x = ((seat-(table['seats']-1)/2)*scene['furniture']['seat_pitch']
             +placement.get('lateral_offset',0.)+extra_lateral)
        if jitter.get('respect_table_legs',False):
            relative_yaw = placement.get('yaw_offset',0.)+extra_yaw
            seat_extent = (width*abs(math.cos(relative_yaw))+depth*abs(math.sin(relative_yaw)))/2
            base_extent = (cfg.get('base_width',width)*abs(math.cos(relative_yaw))
                           +cfg.get('base_depth',depth)*abs(math.sin(relative_yaw)))/2
            limit = (table['sx']/2-scene['furniture'].get('table_leg_end_inset',.09)
                     -.055/2-max(seat_extent,base_extent)-.005)
            if limit < 0:
                raise ValueError('Chair does not fit between the table end legs')
            original_x=x
            x = float(np.clip(x,-limit,limit))
            packing_adjustment=x-original_x
        else:
            packing_adjustment=0.
        y = side*(table['sy']/2+depth/2+gap)
        chairs.append(dict(name=f'chair_{i+1:02d}', table=table['name'],
            x=table['x']+math.cos(angle)*x-math.sin(angle)*y,
            y=table['y']+math.sin(angle)*x+math.cos(angle)*y,
            yaw=angle+(math.pi if side == -1 else 0.)+placement.get('yaw_offset', 0.)+extra_yaw,
            sx=width, sy=depth,extra_pullout=extra_pullout,
            lateral_jitter=extra_lateral,yaw_jitter=extra_yaw,
            packing_adjustment=packing_adjustment))
    return chairs


def chair_parts(scene):
    cfg = scene['furniture'].get('chairs', {})
    parts = []
    for chair in chair_layout(scene):
        width, depth, angle = chair['sx'], chair['sy'], chair['yaw']
        local = [('seat', 0., 0., .455, width, depth, .04, '.19 .25 .30 1'),
                 ('back', 0., depth/2-.02, .675, width, .04, .40, '.19 .25 .30 1')]
        if cfg.get('frame') not in ('splayed_casters','crossed_casters'):
            for i, x in enumerate((-width/2+.04, width/2-.04)):
                for j, y in enumerate((-depth/2+.04, depth/2-.04)):
                    local.append((f'leg_{i}_{j}', x, y, .2175, .04, .04, .435, '.12 .13 .14 1'))
        for name, x, y, z, sx, sy, height, color in local:
            parts.append(dict(name=chair['name']+'_'+name,
                x=chair['x']+math.cos(angle)*x-math.sin(angle)*y,
                y=chair['y']+math.sin(angle)*x+math.cos(angle)*y,
                z=z, sx=sx, sy=sy, height=height, yaw=angle, color=color,
                conservative_raster=True))
        if cfg.get('frame') in ('splayed_casters','crossed_casters'):
            # Training chairs have crossing side frames. Keep the lower and
            # upper fore/aft endpoints opposite for that optional geometry.
            # Base span includes the wheels; dimensions remain estimated.
            bx,by = cfg.get('base_width',.60)/2-.025,cfg.get('base_depth',.60)/2-.025
            for i,sign_x in enumerate((-1,1)):
                for j,sign_y in enumerate((-1,1)):
                    bottom = np.array([sign_x*bx,sign_y*by,.06])
                    fore = -sign_y if cfg.get('frame')=='crossed_casters' else sign_y
                    top = np.array([sign_x*(width/2-.04),fore*(depth/2-.04),.435])
                    delta = top-bottom
                    centre = (top+bottom)/2
                    leg_angle = angle+math.atan2(delta[1],delta[0])
                    pitch = math.atan2(np.linalg.norm(delta[:2]),delta[2])
                    for name,point,sx,sy,height,yaw,tilt,color in (
                        (f'leg_{i}_{j}',centre,.035,.035,float(np.linalg.norm(delta)),leg_angle,pitch,'.55 .56 .57 1'),
                        (f'caster_{i}_{j}',np.array([*bottom[:2],.03]),.05,.05,.06,angle,0.,'.08 .09 .10 1')):
                        x,y,z = point
                        parts.append(dict(name=chair['name']+'_'+name,
                            x=chair['x']+math.cos(angle)*x-math.sin(angle)*y,
                            y=chair['y']+math.sin(angle)*x+math.cos(angle)*y,
                            z=float(z),sx=sx,sy=sy,height=height,yaw=yaw,pitch=tilt,color=color,
                            conservative_raster=True))
    return parts


PARKED_CHAIR_LOOP = ((-7.60,-4.43),(6.75,-4.43),(6.75,4.00),(-7.60,4.00),(-7.60,-4.43))


def place_wall_chairs(scene,rng):
    """Fit 92 chairs and 40 seated people around a clear four-sided loop."""
    width,length = scene['room_size']
    cfg = scene['furniture']['chairs']

    def rectangle(body, sx=None, sy=None, offset=0.):
        c,s = abs(math.cos(body['yaw'])),abs(math.sin(body['yaw']))
        w,d = (body['sx'],body['sy']) if sx is None else (sx,sy)
        return (body['x']+offset*math.sin(body['yaw']),body['y']-offset*math.cos(body['yaw']),
                (c*w+s*d)/2,(s*w+c*d)/2)

    def gap(a,b):
        x,y,hx,hy = a
        u,v,hu,hv = b
        return max(abs(x-u)-hx-hu,abs(y-v)-hy-hv)

    def loop_clear(shape):
        x,y,hx,hy = shape
        for (ax,ay),(bx,by) in zip(PARKED_CHAIR_LOOP,PARKED_CHAIR_LOOP[1:]):
            dx = max(min(ax,bx)-(x+hx),x-hx-max(ax,bx),0.)
            dy = max(min(ay,by)-(y+hy),y-hy-max(ay,by),0.)
            if math.hypot(dx,dy) < .40:
                return False
        return True

    fixtures = [rectangle(body) for body in [*scene['partitions'],*scene['obstacles'],*table_layout(scene)]]
    if not all(map(loop_clear,fixtures)):
        raise ValueError('Room furniture overlaps the reserved perimeter aisle')
    # An opening beside the central north column lets the camera inspect its side.
    column = next(body for body in scene['partitions'] if body['name']=='column_nc')
    reserved_view = (column['x']+column['sx']/2+.80,column['y']-.19,.80,.46)
    north,west = int(rng.integers(38,40)),int(rng.integers(13,16))
    # Only the north wall has a second storage row. East/west remain single-file.
    walls = [('north',north,(-9.32,9.32),0.,2),('south',64-north,(-9.32,9.32),math.pi,1),
             ('west',west,(-4.88,4.88),math.pi/2,1),('east',28-west,(-4.88,4.88),-math.pi/2,1)]
    reserved = [*fixtures,reserved_view]
    seats,footprints = [],[]
    for side,count,(low,high),yaw,rows in walls:
        placed = 0
        for row in range(rows):
            inset = .33 + row*.62
            for slide in np.arange(low+cfg['base_width']/2,high-cfg['base_width']/2+1e-6,.61):
                if placed == count:
                    break
                if side == 'north':
                    x,y = slide,length/2-inset
                elif side == 'south':
                    x,y = slide,-length/2+inset
                elif side == 'west':
                    x,y = -width/2+inset,slide
                else:
                    x,y = width/2-.4-inset,slide
                seat = dict(x=float(x),y=float(y),yaw=yaw,wall=side,row=row+1)
                shape = rectangle(seat,cfg['base_width'],cfg['base_depth'])
                if (not loop_clear(shape) or any(gap(shape,box)<.035 for box in reserved)
                        or any(gap(shape,box)<.02 for box in footprints)):
                    continue
                seats.append(seat)
                footprints.append(shape)
                placed += 1
        if placed != count:
            raise ValueError(f'{side} wall fits {placed} of {count} parked chairs')
    priorities = rng.choice([wall[0] for wall in walls],2,replace=False)
    order = sorted(range(len(seats)),key=lambda i:rng.random()/(1.7 if seats[i]['wall'] in priorities else 1.))
    feet = []
    for i in order:
        footprint = rectangle(seats[i],.40,.27,.385)
        if not loop_clear(footprint):
            continue
        others = [*footprints[:i],*footprints[i+1:],*reserved,*feet]
        if any(gap(footprint,body)<.01 for body in others):
            continue
        seats[i]['occupied'] = True
        feet.append(footprint)
        if len(feet) == 40:
            return seats
    raise ValueError(f'Only {len(feet)} parked chairs have clearance for a seated person')


def seated_person_parts(chairs):
    """Approximate stationary seated silhouettes, with shins and shoes at robot height."""
    clothes = ('.29 .36 .48 1','.55 .36 .25 1','.26 .38 .32 1','.45 .42 .38 1')
    skin = ('.73 .57 .44 1','.52 .37 .27 1','.81 .65 .52 1')
    parts = []
    for i,chair in enumerate(chairs):
        if not chair.get('occupied'):
            continue
        shirt,face = clothes[i%len(clothes)],skin[i%len(skin)]
        lower = '.17 .19 .23 1'
        local = [('hips',0.,-.03,.535,.34,.24,.12,lower),
                 ('torso',0.,.015,.80,.37,.21,.43,shirt),
                 ('neck',0.,.005,1.045,.105,.11,.11,face),
                 ('head',0.,-.015,1.18,.16,.17,.20,face)]
        for side in (-1,1):
            local.extend([(f'thigh_{side}',side*.095,-.165,.515,.15,.32,.105,lower),
                          (f'shin_{side}',side*.10,-.298,.258,.115,.115,.43,lower),
                          (f'shoe_{side}',side*.10,-.38,.05,.13,.22,.09,'.12 .11 .10 1'),
                          (f'upper_arm_{side}',side*.207,0.,.774,.095,.11,.29,shirt),
                          (f'forearm_{side}',side*.20,-.105,.616,.087,.235,.082,face)])
        angle = chair['yaw']
        c,s = math.cos(angle),math.sin(angle)
        for name,x,y,z,sx,sy,height,color in local:
            parts.append(dict(name=f"{chair['name']}_person_{name}",
                              x=chair['x']+c*x-s*y,y=chair['y']+s*x+c*y,z=z,
                              sx=sx,sy=sy,height=height,yaw=angle,color=color,conservative_raster=True))
    return parts


def furniture_parts(scene):
    cfg = scene['furniture']
    parts = []
    for table in table_layout(scene):
        length,width,angle = table['sx'],table['sy'],table['yaw']
        basis = np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
        local = [('top',0.,0.,cfg['tabletop_height']-.025,length,width,.05,'.62 .43 .24 1')]
        inset = cfg.get('table_leg_end_inset',.09)
        for i,x in enumerate((-length/2+inset,length/2-inset)):
            for j,y in enumerate((-width/2+.08,width/2-.08)):
                local.append((f'leg_{i}_{j}',x,y,.35,.055,.055,.70,'.09 .10 .10 1'))
        for name,x,y,z,sx,sy,height,color in local:
            point = np.array([table['x'],table['y']])+basis@[x,y]
            parts.append(dict(name=table['name']+'_'+name,x=float(point[0]),y=float(point[1]),
                              z=z,sx=sx,sy=sy,height=height,yaw=angle,color=color))
    parts.extend(chair_parts(scene))
    if 'wall_placements' in cfg.get('chairs',{}):
        parts.extend(seated_person_parts(chair_layout(scene)))
    return parts


def furniture_xml(scene,output=None):
    content = ['<model name="demo_furniture"><static>true</static><link name="furniture">']
    parts = furniture_parts(scene)
    merged = output is not None and scene['furniture'].get('merge_visuals',False)
    for part in parts:
        pose = f"{part['x']} {part['y']} {part['z']} 0 {part.get('pitch',0.)} {part['yaw']}"
        geometry = f"<geometry><box><size>{part['sx']} {part['sy']} {part['height']}</size></box></geometry>"
        content.append(f'<collision name="{part["name"]}"><pose>{pose}</pose>{geometry}</collision>')
        if not merged:
            content.append(f'<visual name="{part["name"]}_visual"><pose>{pose}</pose>{geometry}'
                           f'<material><ambient>{part["color"]}</ambient><diffuse>{part["color"]}</diffuse></material></visual>')
    if merged:
        # Gazebo's SDF material can override embedded Collada materials. Use
        # one batch per colour and set its material explicitly for RGB sensors.
        for i,color in enumerate(dict.fromkeys(p['color'] for p in parts)):
            mesh = Path(output)/f'furniture_{i}.dae'
            furniture_mesh([p for p in parts if p['color']==color],mesh)
            content.append(f'<visual name="furniture_mesh_{i}"><geometry><mesh><uri>{mesh.resolve().as_uri()}</uri>'
                           f'</mesh></geometry><material><ambient>{color}</ambient><diffuse>{color}</diffuse>'
                           '</material></visual>')
    content.append('</link></model>')
    return ''.join(content)


def furniture_mesh(parts,path):
    """Batch static furniture by material, retaining every collision primitive."""
    from xml.sax.saxutils import escape
    groups,normals = {},{}
    corners = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                        [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
    faces = [(0,3,2,1),(4,5,6,7),(0,1,5,4),(3,7,6,2),(0,4,7,3),(1,2,6,5)]
    for p in parts:
        vertices = corners*np.array([p['sx'],p['sy'],p['height']])/2
        a,b = p['yaw'],p.get('pitch',0.)
        rz = np.array([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
        ry = np.array([[math.cos(b),0,math.sin(b)],[0,1,0],[-math.sin(b),0,math.cos(b)]])
        vertices = vertices@(rz@ry).T+[p['x'],p['y'],p['z']]
        group = groups.setdefault(p['color'],[])
        normal_group = normals.setdefault(p['color'],[])
        for i,j,k,l in faces:
            group.extend(vertices[q] for q in (i,j,k,i,k,l))
            normal = np.cross(vertices[j]-vertices[i],vertices[k]-vertices[i])
            normal /= np.linalg.norm(normal)
            normal_group.extend([normal]*6)
    effects,materials,geometries,instances = [],[],[],[]
    for i,(color,vertices) in enumerate(groups.items()):
        values = ' '.join(f'{n:.7g}' for v in vertices for n in v)
        normal_values = ' '.join(f'{n:.7g}' for v in normals[color] for n in v)
        count = len(vertices)
        effects.append(f'<effect id="e{i}"><profile_COMMON><technique sid="common"><lambert>'
                       f'<diffuse><color>{escape(color)}</color></diffuse></lambert></technique></profile_COMMON></effect>')
        materials.append(f'<material id="m{i}" name="material_{i}"><instance_effect url="#e{i}"/></material>')
        geometries.append(f'<geometry id="g{i}"><mesh><source id="p{i}">'
            f'<float_array id="a{i}" count="{count*3}">{values}</float_array><technique_common>'
            f'<accessor source="#a{i}" count="{count}" stride="3"><param name="X" type="float"/>'
            '<param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>'
            f'</source><source id="normal{i}"><float_array id="na{i}" count="{count*3}">{normal_values}</float_array>'
            f'<technique_common><accessor source="#na{i}" count="{count}" stride="3">'
            '<param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>'
            f'</accessor></technique_common></source><vertices id="v{i}"><input semantic="POSITION" source="#p{i}"/></vertices>'
            f'<triangles material="mat{i}" count="{count//3}"><input semantic="VERTEX" source="#v{i}" offset="0"/>'
            f'<input semantic="NORMAL" source="#normal{i}" offset="1"/>'
            f'<p>{" ".join(f"{n} {n}" for n in range(count))}</p></triangles></mesh></geometry>')
        instances.append(f'<node id="n{i}"><instance_geometry url="#g{i}"><bind_material><technique_common>'
                         f'<instance_material symbol="mat{i}" target="#m{i}"/></technique_common>'
                         '</bind_material></instance_geometry></node>')
    Path(path).write_text('<?xml version="1.0"?><COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">'
        '<asset><unit name="metre" meter="1"/><up_axis>Z_UP</up_axis></asset>'
        '<library_effects>'+''.join(effects)+'</library_effects><library_materials>'+''.join(materials)+
        '</library_materials><library_geometries>'+''.join(geometries)+'</library_geometries>'
        '<library_visual_scenes><visual_scene id="Scene">'+''.join(instances)+
        '</visual_scene></library_visual_scenes><scene><instance_visual_scene url="#Scene"/></scene></COLLADA>')


def track_centerline():
    # Trace the asymmetric three-bend return, then the rounded left-hand side.
    segments = [
        ((290,277),(420,277),(560,277),(687,277)),
        ((687,277),(733,277),(735,310),(710,336)),
        ((710,336),(694,351),(691,371),(712,393)),
        ((712,393),(736,416),(721,432),(705,449)),
        ((705,449),(689,470),(696,489),(713,508)),
        ((713,508),(742,541),(718,565),(687,565)),
        ((687,565),(555,565),(420,565),(290,565)),
        ((290,565),(262,565),(246,548),(246,520)),
        ((246,520),(246,455),(246,385),(246,322)),
        ((246,322),(246,295),(262,277),(290,277)),
    ]
    points = []
    for control in segments:
        p = np.asarray(control,dtype=float)
        for t in np.linspace(0,1,100,endpoint=False):
            q = (1-t)**3*p[0]+3*(1-t)**2*t*p[1]+3*(1-t)*t*t*p[2]+t**3*p[3]
            points.append(((q[0]-505.)/30.5,(407.5-q[1])/30.5))
    return np.asarray(points+[points[0]])


def floor_texture(scene,path):
    xmin,xmax,ymin,ymax = scene_bounds(scene)
    scale = 140
    rows,cols = round((ymax-ymin)*scale),round((xmax-xmin)*scale)
    rng = np.random.default_rng(214)
    # Warm, lightly mottled concrete. Deterministic texture, independent of trial seed.
    small = rng.normal(0,1,(40,70)).astype(np.float32)
    mottling = cv2.resize(small,(cols,rows),interpolation=cv2.INTER_CUBIC)*5
    grain = rng.normal(0,1.4,(rows,cols))
    image = np.clip(np.array([157,161,163])+mottling[:,:,None]+grain[:,:,None],0,255).astype(np.uint8)
    yy,xx = np.indices((rows,cols),dtype=np.float32)
    x,y = xx/scale+xmin,ymax-yy/scale
    wood = (x>=-7.52)&(x<=5.61)&(y>=-4.24)&(y<=3.44)
    # Alternating diagonal strips approximate the warm herringbone floor in the photos.
    band = np.floor((y+4.24)/.62).astype(int)
    diagonal = x+np.where(band%2==0,y,-y)
    plank = np.floor(diagonal/.18).astype(int)
    shade = 9*np.sin(plank*1.71+band*.81)+3*np.sin(diagonal*280)
    wood_rgb = np.clip(np.array([92,133,166])+shade[:,:,None]+grain[:,:,None],0,255).astype(np.uint8)
    image[wood] = wood_rgb[wood]
    seams = wood & (((diagonal/.18)%1<.025)|(((y+4.24)/.62)%1<.015))
    image[seams] = (75,108,137)
    world = track_centerline()
    pixels = np.rint(np.column_stack(((world[:,0]-xmin)*scale,
                                     (ymax-world[:,1])*scale))).astype(np.int32)
    cv2.polylines(image,[pixels],True,(236,237,234),round((.845+.03)*scale),cv2.LINE_AA)
    cv2.polylines(image,[pixels],True,(83,86,87),round(.845*scale),cv2.LINE_AA)
    distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(world,axis=0),axis=1))]
    for a,b,s in zip(pixels[:-1],pixels[1:],distance[:-1]):
        if s%.65<.30:
            cv2.line(image,tuple(a),tuple(b),(235,237,235),max(2,round(.015*scale)),cv2.LINE_AA)
    # Small checkered start stripe across the northern straight.
    for i in range(3):
        for j in range(8):
            px = round((5.25+i*.10-xmin)*scale)
            py = round((ymax-(4.28+.4225-j*.1056))*scale)
            color = (230,232,230) if (i+j)%2 else (92,94,93)
            cv2.rectangle(image,(px,py),(px+round(.10*scale),py+round(.1056*scale)),color,-1)
    cv2.imwrite(str(path),image)


def demo_visuals(scene,output):
    width,length = scene['room_size']
    _,_,ymin,ymax = scene_bounds(scene)
    texture = Path(output)/'demo_floor.png'
    floor_texture(scene,texture)
    if scene.get('furniture'):
        chairs = chair_layout(scene)
        (Path(output)/'demo_layout.json').write_text(json.dumps(dict(tables=table_layout(scene),
            chairs=chairs,chair_count=len(chairs),
            short_end_chairs=False,dimensions='metres',assumptions=scene['reconstruction_notes']),indent=2))
    # Texture UVs of a plane cover the full footprint. Collision is the existing flat floor.
    content = [f'''<model name="demo_floor_finish"><static>true</static><link name="link">
      <visual name="paint"><pose>0 {(ymin+ymax)/2} .002 0 0 0</pose>
      <geometry><plane><normal>0 0 1</normal><size>{width} {ymax-ymin}</size></plane></geometry>
      <material><ambient>1 1 1 1</ambient><diffuse>1 1 1 1</diffuse>
      <pbr><metal><albedo_map>{texture.resolve().as_uri()}</albedo_map>
      <metalness>0</metalness><roughness>1</roughness></metal></pbr></material>
      </visual></link></model>''']
    for name,(ax,ay),(bx,by) in room_wall_segments(scene):
        if ay != by:
            continue
        sign = -1 if ax < bx else 1
        left,right = sorted((ax,bx))
        y = ay-sign*.057
        content.append(box(f'wood_skirt_{name}',f'{(left+right)/2} {y} .21 0 0 0',
                           f'{right-left-.1} .012 .42','.40 .30 .19 1',False))
        for i,x in enumerate((-8.0,-5.8,-3.6,.1,2.3,4.5,7.8)):
            if not left+.96 <= x <= right-.96:
                continue
            content.append(box(f'window_{sign}_{i}',f'{x} {y-sign*.01} 1.88 0 0 0',
                               '1.85 .012 1.65','.61 .69 .70 1',False))
            for edge in (-1,0,1):
                content.append(box(f'window_frame_{sign}_{i}_{edge}',
                    f'{x+edge*.925} {y-sign*.025} 1.88 0 0 0','.035 .018 1.70','.87 .88 .87 1',False))
            for z in (1.04,2.72):
                content.append(box(f'window_sill_{sign}_{i}_{z}',
                    f'{x} {y-sign*.03} {z} 0 0 0','1.92 .04 .045','.92 .92 .90 1',False))
    for body in scene['partitions']:
        if body['name'].startswith('column'):
            content.append(box(body['name']+'_wood_base',f"{body['x']} {body['y']} .21 0 0 0",
                f"{body['sx']+.004} {body['sy']+.004} .42",'.43 .32 .20 1',False))
    for sign in (-1,1):
        content.append(box(f'end_skirt_{sign}',f'{sign*(width/2-.057)} 0 .21 0 0 0',
                           f'.012 {length-.1} .42','.40 .30 .19 1',False))
    if scene.get('furniture'):
        content.append(furniture_xml(scene,output))
    return content
