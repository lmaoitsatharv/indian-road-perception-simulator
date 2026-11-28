"""Side-by-side road masks of two checkpoints on saved town frames: the picture, the first model, the second.
Road is green, and road where the simulator's labels say non-road is red. A visual check, no scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_town_road_dataset import label_frame


def overlay(rgb: np.ndarray, pred: np.ndarray, road: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    good = pred & (road == 1)
    bad = pred & (road == 0) & (valid == 1)
    out[good] = .55 * out[good] + .45 * np.array([0, 230, 0])
    out[bad] = .35 * out[bad] + .65 * np.array([255, 0, 0])
    return out.astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--frame", nargs=2, action="append", required=True, metavar=("TOWN", "INDEX"),
                        help="a town run folder and the index of a saved frame (repeat)")
    parser.add_argument("--footprint", type=Path, help="driving-lane footprint (setup/build_town_footprint.py)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import tensorflow as tf
    models = [tf.keras.models.load_model(p, compile=False, safe_mode=True) for p in (args.first, args.second)]
    footprint = None
    if args.footprint:
        with np.load(args.footprint) as data:
            footprint = {k: data[k] for k in data.files}
    rows = []
    for town, index in args.frame:
        town = Path(town)
        objects = json.loads((town / "scenery.json").read_text())["objects"]
        asphalt, ground = np.zeros(65536, dtype=bool), np.zeros(65536, dtype=bool)
        for o in objects:
            if o.get("kind") in ("asphalt", "ground") and 0 < int(o.get("actor_id", 0)) < 65536:
                (asphalt if o["kind"] == "asphalt" else ground)[int(o["actor_id"])] = True
        frames = [json.loads(l) for l in (town / "camera_frames.jsonl").read_text().splitlines() if l.strip()]
        r = frames[int(index)]
        st = r["streams"]
        rgb = Image.open(town / st["rgb"]["file"].replace("\\", "/")).convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        inst = np.asarray(Image.open(town / st["instance_segmentation"]["file"].replace("\\", "/")).convert("RGB"))
        if footprint is None:
            road, valid = label_frame(inst, asphalt)
        else:
            depth = np.asarray(Image.open(town / st["depth"]["file"].replace("\\", "/")).convert("RGB"))
            fov = float(json.loads((town / "config.json").read_text())["camera_driving"]["camera"]["fov"])
            road, valid = label_frame(inst, asphalt, ground, depth, st["depth"]["camera_to_world"], fov, footprint)
        road = np.asarray(Image.fromarray(road).resize((512, 512), Image.Resampling.NEAREST))
        valid = np.asarray(Image.fromarray(valid).resize((512, 512), Image.Resampling.NEAREST))
        x = np.asarray(rgb, np.float32)[None] / 127.5 - 1.
        tiles = [np.asarray(rgb)]
        for m in models:
            tiles.append(overlay(np.asarray(rgb), m(x, training=False).numpy()[0, ..., 0] >= .5, road, valid))
        rows.append(np.concatenate(tiles, axis=1))
        print(town.name, index, r.get("weather"), flush=True)
    Image.fromarray(np.concatenate(rows, axis=0)).resize((1152, 384 * len(rows))).save(args.output)


if __name__ == "__main__":
    main()
