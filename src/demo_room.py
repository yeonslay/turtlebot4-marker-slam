"""Procedural Gazebo materials and non-colliding decoration from the demo references.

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
    edge_offset = width/2+.53  # Preserve the approved table centres.
    positions = np.linspace(xmin+margin+edge_offset,xmax-margin-edge_offset,5)
    tables = []
    for row,y in [('north',ymax-margin-3*pitch/2),('south',ymin+margin+3*pitch/2)]:
        for i,x in enumerate(positions):
            tables.append(dict(name=f'table_{row}_{i+1}',row=row,x=float(x),y=y,
                               sx=3*pitch,sy=width,yaw=math.pi/2,seats=3))
    seats = [3,5,3,5]
    gap = xmax-xmin-2*margin-sum(seats)*pitch
    left = xmin+margin
    for i,count in enumerate(seats):
        length = count*pitch
        tables.append(dict(name=f'table_middle_{i+1}',row='middle',x=left+length/2,
                           y=(ymin+ymax)/2,sx=length,sy=width,yaw=0.,seats=count))
        left += length+(gap if i==1 else 0.)
    return tables


def furniture_parts(scene):
    cfg = scene['furniture']
    parts = []
    for table in table_layout(scene):
        length,width,angle = table['sx'],table['sy'],table['yaw']
        basis = np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
        local = [('top',0.,0.,cfg['tabletop_height']-.025,length,width,.05,'.62 .43 .24 1')]
        for i,x in enumerate((-length/2+.09,length/2-.09)):
            for j,y in enumerate((-width/2+.08,width/2-.08)):
                local.append((f'leg_{i}_{j}',x,y,.35,.055,.055,.70,'.09 .10 .10 1'))
        for name,x,y,z,sx,sy,height,color in local:
            point = np.array([table['x'],table['y']])+basis@[x,y]
            parts.append(dict(name=table['name']+'_'+name,x=float(point[0]),y=float(point[1]),
                              z=z,sx=sx,sy=sy,height=height,yaw=angle,color=color))
    return parts


def furniture_xml(scene):
    content = ['<model name="demo_furniture"><static>true</static><link name="furniture">']
    for part in furniture_parts(scene):
        pose = f"{part['x']} {part['y']} {part['z']} 0 0 {part['yaw']}"
        geometry = f"<geometry><box><size>{part['sx']} {part['sy']} {part['height']}</size></box></geometry>"
        content.append(f'<collision name="{part["name"]}"><pose>{pose}</pose>{geometry}</collision>')
        content.append(f'<visual name="{part["name"]}_visual"><pose>{pose}</pose>{geometry}'
                       f'<material><ambient>{part["color"]}</ambient><diffuse>{part["color"]}</diffuse></material></visual>')
    content.append('</link></model>')
    return ''.join(content)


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
        (Path(output)/'demo_layout.json').write_text(json.dumps(dict(tables=table_layout(scene),
            chair_count=0,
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
        content.append(furniture_xml(scene))
    return content
