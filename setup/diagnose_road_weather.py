"""How the camera-driving road model handles road and pavement in each weather, on frames saved by town runs.

Each town run saves RGB, instance segmentation (native semantic tag in the red channel, instance id in green+blue)
and its scenery's instance ids. Labels follow setup/prepare_indian_world_labels.py: native tag 1 or the scenery's
asphalt is road, tag 2 or a median is pavement, the scenery's ground is terrain; native tag 0 is ignored. The road
model (the approved camera-driving checkpoint, through its manifest) predicts each frame as the road worker does.

Reported per weather: road IoU, the share of real road found (recall), and the share of pavement and of other
non-road pixels taken for road, over the whole picture and over its lower half (where the kerb is followed).
A development diagnostic on simulator frames; no training and no change to any model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OVERRIDES = {"asphalt": 1, "median": 2, "ground": 10}


def labels(town: Path, row: dict, lut: np.ndarray) -> np.ndarray:
    instance = np.asarray(Image.open(town / row["streams"]["instance_segmentation"]["file"].replace("\\", "/")).convert("RGB"))
    tags = instance[..., 0].astype(np.uint8)
    ids = instance[..., 1].astype(np.uint16) + instance[..., 2].astype(np.uint16) * 256
    label = tags.copy()
    mapped = lut[ids]
    owned = mapped != 255
    label[owned] = mapped[owned]
    label[tags == 0] = 255
    return label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--town", type=Path, action="append", required=True, help="a town run folder (repeat)")
    parser.add_argument("--manifest", type=Path, required=True, help="road_manifest.json of a camera-driving run")
    parser.add_argument("--every", type=int, default=3, help="use every n-th saved frame")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from idd_driving_inference import DrivingRoadSegmenter
    model = DrivingRoadSegmenter(args.manifest)
    model.warmup()
    totals = {}
    for town in args.town:
        objects = json.loads((town / "scenery.json").read_text())["objects"]
        lut = np.full(65536, 255, dtype=np.uint8)
        for o in objects:
            if o.get("kind") in OVERRIDES and 0 < int(o.get("actor_id", 0)) < 65536:
                lut[int(o["actor_id"])] = OVERRIDES[o["kind"]]
        rows = [json.loads(line) for line in (town / "camera_frames.jsonl").read_text().splitlines() if line.strip()]
        for row in rows[::args.every]:
            rgb = np.asarray(Image.open(town / row["streams"]["rgb"]["file"].replace("\\", "/")).convert("RGB"))
            small = np.array(Image.fromarray(rgb).resize((512, 512), Image.Resampling.BILINEAR))
            pred = model.predict_rgb(small).mask.astype(bool)
            label = np.asarray(Image.fromarray(labels(town, row, lut)).resize((512, 512), Image.Resampling.NEAREST))
            for part, rows_ in (("whole", slice(0, 512)), ("lower_half", slice(256, 512))):
                p, l = pred[rows_], label[rows_]
                key = (row.get("weather", "unknown"), part)
                t = totals.setdefault(key, {"frames": 0, "road": 0, "road_found": 0, "predicted_road": 0, "pavement": 0,
                                           "pavement_as_road": 0, "other": 0, "other_as_road": 0})
                known = l != 255
                road, pavement = l == 1, l == 2
                other = known & ~road & ~pavement
                t["frames"] += part == "whole"
                t["road"] += int(road.sum())
                t["road_found"] += int((p & road).sum())
                t["predicted_road"] += int((p & known).sum())
                t["pavement"] += int(pavement.sum())
                t["pavement_as_road"] += int((p & pavement).sum())
                t["other"] += int(other.sum())
                t["other_as_road"] += int((p & other).sum())
        print(f"done {town.name}: {len(rows[::args.every])} frames", flush=True)
    report = []
    for (weather, part), t in sorted(totals.items()):
        union = t["road"] + t["predicted_road"] - t["road_found"]
        report.append({"weather": weather, "part": part, "frames": t["frames"] if part == "whole" else None,
                       "road_iou": t["road_found"] / max(union, 1), "road_recall": t["road_found"] / max(t["road"], 1),
                       "pavement_taken_for_road": t["pavement_as_road"] / max(t["pavement"], 1),
                       "other_taken_for_road": t["other_as_road"] / max(t["other"], 1), "pixels": t})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schema": "road_weather_diagnostic_v1", "towns": [str(t) for t in args.town],
                                       "manifest": str(args.manifest), "every": args.every, "results": report}, indent=1))
    for r in report:
        print(f"{r['weather']:9s} {r['part']:10s} IoU {r['road_iou']:.3f} recall {r['road_recall']:.3f} "
              f"pavement->road {r['pavement_taken_for_road']:.3f} other->road {r['other_taken_for_road']:.3f}", flush=True)


if __name__ == "__main__":
    main()
