"""Atomic, ROS-independent result snapshots using standard map_server formats."""
import csv
import io
import json
from pathlib import Path
import time

import numpy as np
import yaml


def atomic_write(path,data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def save_snapshot(directory,grid,records,status):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    snapshot = directory / ('snapshot_'+str(time.time_ns()))
    snapshot.mkdir()
    confirmed = [r for r in records if r['confirmed']]
    csv_data = io.StringIO(newline='')
    writer = csv.writer(csv_data)
    writer.writerow(['id','x','y'])
    for record in sorted(confirmed,key=lambda r:r['id']):
        writer.writerow([record['id'],f"{record['x']:.6f}",f"{record['y']:.6f}"])
    atomic_write(snapshot/'markers.csv',csv_data.getvalue().encode('utf-8'))
    atomic_write(snapshot/'targets.json',json.dumps(records,indent=2,allow_nan=False).encode())
    if grid is not None:
        pixels = np.full(grid.cells.shape,205,dtype=np.uint8)
        pixels[(grid.cells >= 0) & (grid.cells <= 25)] = 254
        pixels[grid.cells >= 65] = 0
        height,width = pixels.shape
        # OccupancyGrid starts bottom-left; PGM scanlines start at top-left.
        pgm = f'P5\n{width} {height}\n255\n'.encode()+np.flipud(pixels).tobytes()
        atomic_write(snapshot/'map.pgm',pgm)
        metadata = dict(image='map.pgm',mode='trinary',resolution=float(grid.resolution),
                        origin=[float(v) for v in grid.origin],negate=0,
                        occupied_thresh=.65,free_thresh=.25)
        atomic_write(snapshot/'map.yaml',yaml.safe_dump(metadata).encode())
    manifest = dict(status=status,frame='map',confirmed_count=len(confirmed),
                    map_saved=grid is not None,snapshot=snapshot.name)
    atomic_write(snapshot/'result.json',json.dumps(manifest,indent=2).encode())
    # Readers follow latest.json only after the entire snapshot is committed.
    atomic_write(directory/'latest.json',json.dumps(manifest,indent=2).encode())
    return snapshot
