"""The connected town's driving-lane footprint, drawn offline from a run's saved OpenDRIVE map (no CARLA server).

Every driving lane (junction connectors included) is drawn as overlapping tiles along its 0.5 m waypoints, as
integration/india_road_observer.py draws the generated layouts' footprint, on a 0.1 m grid. Used by
setup/build_town_road_dataset.py to count the visible ground plane inside a lane as road: the town's rural road is
unpaved, so its driving surface is the ground plane, not an asphalt piece. Run with .venv-carla.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import carla
import numpy as np
import pygame

CELL = .1
STEP = .5
HALF_TILE = .4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, required=True, help="map.xodr saved by a town run")
    parser.add_argument("--output", type=Path, required=True, help=".npz to write")
    args = parser.parse_args()
    text = args.map.read_text()
    waypoints = [w for w in carla.Map("town", text).generate_waypoints(STEP) if w.lane_type == carla.LaneType.Driving]
    xs = [w.transform.location.x for w in waypoints]
    ys = [w.transform.location.y for w in waypoints]
    origin = (float(np.floor(min(xs))) - 10., float(np.floor(min(ys))) - 10.)
    width = int(np.ceil((max(xs) + 10. - origin[0]) / CELL))
    height = int(np.ceil((max(ys) + 10. - origin[1]) / CELL))
    surface = pygame.Surface((width, height))
    surface.fill((0, 0, 0))
    for w in waypoints:
        location, forward = w.transform.location, w.transform.get_forward_vector()
        side = w.lane_width / 2
        polygon = [[location.x + a * HALF_TILE * forward.x - b * side * forward.y,
                    location.y + a * HALF_TILE * forward.y + b * side * forward.x] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        pygame.draw.polygon(surface, (1, 1, 1), [[round((x - origin[0]) / CELL), round((y - origin[1]) / CELL)] for x, y in polygon])
    driving = pygame.surfarray.array3d(surface)[:, :, 0].T.copy()   # rows: y, columns: x
    np.savez_compressed(args.output, driving=driving, origin_xy_m=np.array(origin), cell_m=np.array(CELL),
                        map_sha256=np.array(hashlib.sha256(args.map.read_bytes()).hexdigest()))
    print(f"{len(waypoints)} driving waypoints; grid {height} x {width} at {CELL} m from {origin}; "
          f"{driving.mean() * 100:.1f}% driving")


if __name__ == "__main__":
    main()
