"""Fine-tune the camera-driving road model on the connected town (development candidate; nothing is deployed).

Starts from the confirmed simulation checkpoint (runs/simulation_frozen_20261022_01/best.keras) and trains on pairs
from setup/build_town_road_dataset.py, mixed with a share of the original simulation training set so the four
generated layouts are not forgotten. Encoder blocks 13-16 and the decoder train; every BatchNorm keeps its
statistics (batch 4 is too small to re-estimate them). The best epoch by road IoU on the town's validation runs is
kept.

After training, the base model and the candidate are scored the same way on the town's validation and test runs,
weather by weather, and on the original validation split: road IoU, the share of real road found, and the share of
non-road taken for road (valid pixels only, threshold 0.5). Runs in the WSL GPU environment, like
train_simulation.py. The candidate cannot drive: camera driving loads only a checkpoint named by a confirmation
record, and this script writes none.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import tensorflow as tf

from simulation_data import make_dataset, read_pairs
from simulation_model import compile_simulation_model, pack_targets

ROOT = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def weathers(splits: Path) -> dict[int, str]:
    with (splits / "pair_splits.csv").open(newline="", encoding="utf-8-sig") as stream:
        return {int(row["id"]): row.get("weather", "") for row in csv.DictReader(stream)}


def prepare(model: tf.keras.Model, first_block: int) -> tf.keras.Model:
    encoder = model.get_layer("mobilenetv2_encoder")
    encoder.trainable = True
    for layer in encoder.layers:
        layer.trainable = (layer.name.startswith(tuple(f"block_{i}_" for i in range(first_block, 17)))
                           and not isinstance(layer, tf.keras.layers.BatchNormalization))
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return model


def score(model: tf.keras.Model, records: list[dict]) -> dict:
    """Valid-pixel counts at threshold 0.5, over the whole picture and its lower half (the near road, where the
    kerb is followed)."""
    counts = {part: dict.fromkeys(("tp", "fp", "fn", "tn"), 0) for part in ("whole", "lower_half")}
    for image, road, valid in make_dataset(records, batch_size=4):
        predicted = model(image, training=False).numpy()[..., 0] >= .5
        truth = road.numpy()[..., 0] >= .5
        keep = valid.numpy()[..., 0] >= .5
        for part, rows in (("whole", slice(0, None)), ("lower_half", slice(256, None))):
            p, t, k, c = predicted[:, rows], truth[:, rows], keep[:, rows], counts[part]
            c["tp"] += int((p & t & k).sum())
            c["fp"] += int((p & ~t & k).sum())
            c["fn"] += int((~p & t & k).sum())
            c["tn"] += int((~p & ~t & k).sum())
    out = {"pairs": len(records)}
    for part, c in counts.items():
        prefix = "" if part == "whole" else "lower_"
        out[prefix + "road_iou"] = c["tp"] / max(c["tp"] + c["fp"] + c["fn"], 1)
        out[prefix + "road_found"] = c["tp"] / max(c["tp"] + c["fn"], 1)
        out[prefix + "nonroad_taken_for_road"] = c["fp"] / max(c["fp"] + c["tn"], 1)
        out[prefix + "pixels"] = c
    return out


def evaluate(model, town_pairs, town_weather, original_val) -> dict:
    out = {}
    for split in ("val", "test"):
        groups: dict[str, list] = {}
        for r in town_pairs[split]:
            groups.setdefault(town_weather[r["id"]], []).append(r)
        for weather, records in sorted(groups.items()):
            out[f"town_{split}/{weather}"] = score(model, records)
        out[f"town_{split}/all"] = score(model, town_pairs[split])
    out["original_val"] = score(model, original_val)
    return out


class Progress(tf.keras.callbacks.Callback):
    def __init__(self, path: Path):
        super().__init__()
        self.path, self.started = path, time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.path.write_text(json.dumps({"epoch": epoch + 1, "updated_utc": utc(),
                                         "elapsed_s": round(time.perf_counter() - self.started, 1),
                                         "metrics": {k: float(v) for k, v in (logs or {}).items()}}, indent=1))
        print(f"epoch {epoch + 1}: " + ", ".join(f"{k} {float(v):.4f}" for k, v in (logs or {}).items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--town", type=Path, required=True, help="dataset folder from build_town_road_dataset.py")
    parser.add_argument("--original", type=Path, required=True, help="the original simulation dataset folder")
    parser.add_argument("--base", type=Path, default=ROOT / "runs/simulation_frozen_20261022_01/best.keras")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--first-block", type=int, default=13)
    parser.add_argument("--rehearsal", type=int, default=1000, help="original training pairs mixed in")
    parser.add_argument("--original-val", type=int, default=200, help="original validation pairs scored")
    parser.add_argument("--evaluate-only", action="store_true", help="score the base model only")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        raise FileExistsError(f"Keep earlier runs; choose a new folder: {run_dir}")
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    tf.keras.utils.set_random_seed(42)
    town_pairs = read_pairs(args.town / "splits")
    town_weather = weathers(args.town / "splits")
    original = read_pairs(args.original / "splits")
    rng = random.Random(42)
    rehearsal = rng.sample(original["train"], min(args.rehearsal, len(original["train"])))
    original_val = rng.sample(original["val"], min(args.original_val, len(original["val"])))
    run_dir.mkdir(parents=True)
    config = {"started_utc": utc(), "base": str(args.base), "base_sha256": sha(args.base),
              "town_dataset": str(args.town), "town_manifest_sha256": sha(args.town / "splits/pair_splits.csv"),
              "original_dataset": str(args.original), "town_pairs": {k: len(v) for k, v in town_pairs.items()},
              "rehearsal_pairs": len(rehearsal), "original_val_pairs": len(original_val),
              "epochs": args.epochs, "learning_rate": args.learning_rate, "first_encoder_block": args.first_block,
              "batch_size": 4, "batchnorm": "all frozen", "augmentation": "paired horizontal flip",
              "selection": "best town validation road IoU", "deployed": False}
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=1))
    base = tf.keras.models.load_model(args.base, compile=False, safe_mode=True)
    print("scoring the base model", flush=True)
    results = {"base": evaluate(base, town_pairs, town_weather, original_val)}
    (run_dir / "results.json").write_text(json.dumps(results, indent=1))
    if args.evaluate_only:
        return
    model = compile_simulation_model(prepare(base, args.first_block), args.learning_rate)
    train_records = town_pairs["train"] + rehearsal
    train_ds = make_dataset(train_records, training=True, batch_size=4).map(pack_targets)
    val_ds = make_dataset(town_pairs["val"], batch_size=4).map(pack_targets)
    callbacks = [tf.keras.callbacks.ModelCheckpoint(str(run_dir / "best.keras"), monitor="val_road_iou", mode="max",
                                                    save_best_only=True, verbose=1),
                 tf.keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
                 tf.keras.callbacks.TerminateOnNaN(), Progress(run_dir / "progress.json")]
    print(f"training on {len(train_records)} pairs ({len(town_pairs['train'])} town), "
          f"{math.ceil(len(train_records) / 4)} steps an epoch", flush=True)
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=2)
    best = tf.keras.models.load_model(run_dir / "best.keras", compile=False, safe_mode=True)
    print("scoring the candidate", flush=True)
    results["candidate"] = evaluate(best, town_pairs, town_weather, original_val)
    (run_dir / "results.json").write_text(json.dumps(results, indent=1))
    values = {k: [float(x) for x in v] for k, v in history.history.items()}
    config.update(finished_utc=utc(), history=values, best_epoch=1 + int(np.argmax(values["val_road_iou"])),
                  candidate_sha256=sha(run_dir / "best.keras"))
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=1))
    for key in results["candidate"]:
        b, c = results["base"][key], results["candidate"][key]
        for prefix in ("", "lower_"):
            print(f"{key + (' (lower)' if prefix else ''):30s} IoU {b[prefix + 'road_iou']:.3f} -> {c[prefix + 'road_iou']:.3f}"
                  f"   found {b[prefix + 'road_found']:.3f} -> {c[prefix + 'road_found']:.3f}   non-road as road "
                  f"{b[prefix + 'nonroad_taken_for_road']:.3f} -> {c[prefix + 'nonroad_taken_for_road']:.3f}", flush=True)


if __name__ == "__main__":
    main()
