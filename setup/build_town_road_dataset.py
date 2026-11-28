"""Road-model training pairs from frames the connected-town runs saved (RGB, instance segmentation, depth; 1 Hz).

Labels come from the simulator, never from a model: road is CARLA's road or road-line tag, or one of the town's
asphalt pieces (their instance ids are listed in the run's scenery.json); everything else the segmentation knows
(the ground plane beside the road, medians, buildings, vehicles, people, sky) is non-road. Unlabelled pixels and a
2-pixel band along every road edge are left out of the loss (valid = 0), as the original simulation set left out
its uncertain boundary.

With a footprint in the plan (setup/build_town_footprint.py), the ground plane is road where it lies inside one of
the map's driving lanes, found from the saved depth picture and camera pose, as the original set found its road:
the rural road is unpaved, its driving surface the ground plane itself. Without it, that road is labelled
non-road (the first version of this set, which taught a model to lose the rural road).

Pairs are written in the layout simulation_data.read_pairs reads (splits/pair_splits.csv and
splits/<split>/{images,masks,valid}/), 512x512: RGB resized bilinearly, labels by nearest pixel. Each run goes to one
split only, so no session's frames cross splits. Frames that barely differ from the last one kept (the car waiting)
are skipped.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

SIZE = (512, 512)
ROAD_TAGS = (1, 24)
EDGE_PX = 2
MIN_CHANGE = 1.5     # mean absolute change of a 32x18 grey thumbnail (0-255) from the last frame kept
FOOTPRINT_UNCERTAIN_M = .2   # ground this near a driving lane's edge is left out
GROUND_RANGE_M = 40.         # ground inside a lane farther than this (depth) is left out


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(depth_rgb: np.ndarray, camera_to_world, fov_deg: float, us: np.ndarray, vs: np.ndarray):
    """World x, y and the camera-forward depth of pixels (us, vs), from CARLA's encoded depth picture."""
    d = depth_rgb.astype(np.float64)
    depth = (d[..., 0] + d[..., 1] * 256 + d[..., 2] * 65536) / (256 ** 3 - 1) * 1000.
    height, width = depth.shape
    f = width / 2 / np.tan(np.radians(fov_deg) / 2)
    z = depth[vs, us]
    local = np.stack([z, (us - width / 2) * z / f, -(vs - height / 2) * z / f])   # forward, right, up
    m = np.asarray(camera_to_world, np.float64)
    world = m[:3, :3] @ local + m[:3, 3:4]
    return world[0], world[1], z


def in_footprint(footprint: dict, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(all of, none of) the points 0.2 m around each (x, y) inside the driving lanes."""
    grid, (ox, oy), cell = footprint["driving"], footprint["origin_xy_m"], float(footprint["cell_m"])
    gx, gy = np.rint((x - ox) / cell).astype(np.int64), np.rint((y - oy) / cell).astype(np.int64)
    r = round(FOOTPRINT_UNCERTAIN_M / cell)
    votes = []
    for dx in (-r, 0, r):
        for dy in (-r, 0, r):
            cx, cy = gx + dx, gy + dy
            inside = (cx >= 0) & (cy >= 0) & (cx < grid.shape[1]) & (cy < grid.shape[0])
            votes.append(inside & (grid[cy.clip(0, grid.shape[0] - 1), cx.clip(0, grid.shape[1] - 1)] > 0))
    return np.logical_and.reduce(votes), ~np.logical_or.reduce(votes)


def label_frame(instance: np.ndarray, asphalt: np.ndarray, ground: np.ndarray | None = None,
                depth_rgb: np.ndarray | None = None, camera_to_world=None, fov_deg: float = 95.,
                footprint: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(road 0/1, valid 0/1) at the instance image's own resolution. With the footprint, the depth picture and the
    camera pose, visible ground-plane pixels inside a driving lane are road too (the unpaved rural road); those
    near a lane's edge or over 40 m away are left out."""
    tags = instance[..., 0]
    ids = instance[..., 1].astype(np.int64) + instance[..., 2].astype(np.int64) * 256
    road = np.isin(tags, ROAD_TAGS) | asphalt[ids]
    valid = (tags != 0) | road
    if footprint is not None:
        vs, us = np.nonzero(ground[ids] & ~road)
        if len(vs):
            x, y, z = project(depth_rgb, camera_to_world, fov_deg, us, vs)
            inside, outside = in_footprint(footprint, x, y)
            far = z > GROUND_RANGE_M
            road[vs[inside & ~far], us[inside & ~far]] = True
            valid[vs[(~inside & ~outside) | (far & ~outside)], us[(~inside & ~outside) | (far & ~outside)]] = False
    edge = np.zeros_like(road)
    for d in range(1, EDGE_PX + 1):
        edge[d:] |= road[d:] != road[:-d]
        edge[:-d] |= road[d:] != road[:-d]
        edge[:, d:] |= road[:, d:] != road[:, :-d]
        edge[:, :-d] |= road[:, d:] != road[:, :-d]
    valid &= ~edge
    return (road & valid).astype(np.uint8), valid.astype(np.uint8)


def build(plan: dict, output: Path) -> dict:
    splits = output / "splits"
    if output.exists():
        raise FileExistsError(f"Keep existing datasets; choose a new folder: {output}")
    for split in ("train", "val", "test"):
        for folder in ("images", "masks", "valid"):
            (splits / split / folder).mkdir(parents=True)
    footprint = None
    if plan.get("footprint"):
        with np.load(plan["footprint"]) as data:
            footprint = {k: data[k] for k in data.files}
    rows, counts, checks, pair_id = [], {}, {}, 0
    for entry in plan["runs"]:
        town, split, every = Path(entry["town"]), entry["split"], int(entry.get("every", 3))
        objects = json.loads((town / "scenery.json").read_text())["objects"]
        asphalt, ground = np.zeros(65536, dtype=bool), np.zeros(65536, dtype=bool)
        for o in objects:
            if o.get("kind") in ("asphalt", "ground") and 0 < int(o.get("actor_id", 0)) < 65536:
                (asphalt if o["kind"] == "asphalt" else ground)[int(o["actor_id"])] = True
        fov = float(json.loads((town / "config.json").read_text())["camera_driving"]["camera"]["fov"])
        if footprint is not None and str(footprint["map_sha256"]) != hashlib.sha256((town / "map.xodr").read_bytes()).hexdigest():
            raise ValueError(f"{town.name} was driven on a different map from the footprint's")
        asphalt_in, asphalt_seen = 0, 0
        frames = []
        for line in (town / "camera_frames.jsonl").read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "rgb" in r.get("streams", {}) and "instance_segmentation" in r["streams"] and r.get("weather"):
                frames.append(r)
        last, kept, missing = None, 0, 0
        for r in frames[::every]:
            rgb_path = town / r["streams"]["rgb"]["file"].replace("\\", "/")
            inst_path = town / r["streams"]["instance_segmentation"]["file"].replace("\\", "/")
            if not rgb_path.is_file() or not inst_path.is_file():
                missing += 1   # some older runs' frame files were cleared to save space
                continue
            if sha(rgb_path) != r["streams"]["rgb"]["sha256"] or sha(inst_path) != r["streams"]["instance_segmentation"]["sha256"]:
                raise ValueError(f"Saved frame differs from its record: {rgb_path}")
            rgb = Image.open(rgb_path).convert("RGB")
            thumb = np.asarray(rgb.convert("L").resize((32, 18), Image.Resampling.BILINEAR), dtype=np.float32)
            if last is not None and float(np.abs(thumb - last).mean()) < MIN_CHANGE:
                continue
            last = thumb
            instance = np.asarray(Image.open(inst_path).convert("RGB"))
            if footprint is None:
                road, valid = label_frame(instance, asphalt)
            else:
                depth_path = town / r["streams"]["depth"]["file"].replace("\\", "/")
                if sha(depth_path) != r["streams"]["depth"]["sha256"]:
                    raise ValueError(f"Saved depth differs from its record: {depth_path}")
                depth_rgb = np.asarray(Image.open(depth_path).convert("RGB"))
                pose = r["streams"]["depth"]["camera_to_world"]
                road, valid = label_frame(instance, asphalt, ground, depth_rgb, pose, fov, footprint)
                # The projection's check: near asphalt (within 30 m) should land inside the driving lanes.
                ids = instance[..., 1].astype(np.int64) + instance[..., 2].astype(np.int64) * 256
                vs, us = np.nonzero(asphalt[ids])
                if len(vs):
                    pick = slice(None, None, max(1, len(vs) // 2000))
                    x, y, z = project(depth_rgb, pose, fov, us[pick], vs[pick])
                    near = z < 30.
                    asphalt_seen += int(near.sum())
                    asphalt_in += int((~in_footprint(footprint, x[near], y[near])[1]).sum())
            if valid.sum() == 0:
                continue
            base = splits / split
            rgb.resize(SIZE, Image.Resampling.BILINEAR).save(base / "images" / f"Image_{pair_id}.png")
            Image.fromarray(road).resize(SIZE, Image.Resampling.NEAREST).save(base / "masks" / f"Mask_{pair_id}.png")
            Image.fromarray(valid).resize(SIZE, Image.Resampling.NEAREST).save(base / "valid" / f"Valid_{pair_id}.png")
            rows.append({"id": pair_id, "split": split, "episode_id": town.name, "weather": r["weather"],
                         "district": r.get("district", ""), "source_frame": r["source_frame"]})
            key = f"{split}/{r['weather']}"
            counts[key] = counts.get(key, 0) + 1
            pair_id += 1
            kept += 1
        if asphalt_seen:
            checks[town.name] = round(asphalt_in / asphalt_seen, 4)
        print(f"{split:5s} {town.name}: {kept} pairs" + (f" ({missing} frames' files missing)" if missing else "")
              + (f"; near asphalt projected into the lanes {checks[town.name]:.1%}" if asphalt_seen else ""), flush=True)
    with (splits / "pair_splits.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    labels = ("road = CARLA tag 1/24 or a scenery 'asphalt' instance; other known pixels non-road; "
              f"tag 0 and a {EDGE_PX}-pixel band along road edges ignored (valid = 0)")
    if footprint is not None:
        labels += (f"; the ground plane inside a driving lane of the map (depth and camera pose) is road, within "
                   f"{FOOTPRINT_UNCERTAIN_M} m of a lane's edge or over {GROUND_RANGE_M:.0f} m away ignored")
    report = {"schema": "simulation_town_road_v2" if footprint is not None else "simulation_town_road_v1",
              "pairs": len(rows), "counts": dict(sorted(counts.items())),
              "manifest_sha256": sha(splits / "pair_splits.csv"), "plan": plan, "labels": labels,
              "near_asphalt_projected_into_lanes": checks, "size": list(SIZE), "min_change": MIN_CHANGE}
    (output / "dataset_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="JSON: {'runs': [{'town', 'split', 'every'}]}")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build(json.loads(args.plan.read_text()), args.output)
    print(json.dumps(report["counts"], indent=1))


if __name__ == "__main__":
    main()
