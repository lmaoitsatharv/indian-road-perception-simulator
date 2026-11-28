"""Confirm a town fine-tuned road model before camera driving may use it; never trains or tunes.

Stages (each refuses to redo a finished one, so every attempt is preserved):

- plan: fixes the candidate (the training run's kept checkpoint), predeclares eight fresh episodes on the four
  generated layouts with seeds no training, validation, test or earlier confirmation has used, and the pass
  criteria, before any confirmation frame exists.
- preflight, capture: the existing confirmation stages (setup/prepare_simulation_confirmation.py), unchanged.
- evaluate (WSL GPU): the candidate and the current camera-driving model, each through evaluate_carla_road.py,
  on every captured frame.
- finalize: checks both reports, applies the predeclared criteria and writes results.json; its status is
  "completed" only when every criterion holds, and camera driving accepts nothing else.

Criteria: on the fresh layouts the candidate's road IoU over all frames is at most 0.5 points below the current
model's and no episode is more than 2 points below; on the town test runs (split by run before training, scored
once after it) its road IoU is at least the current model's in clear, wet and dusk, and it takes no more of the
near ground for road.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "setup"))
sys.path.insert(0, str(ROOT / "integration"))
from prepare_simulation_dataset import save, sha, protected

CURRENT = ROOT / "runs/simulation_confirmation_20261023_01"
EARLIER_CONFIRMATION_SEEDS = {4101, 4109, 4201, 4209, 4301, 4309, 4401, 4409}
CRITERIA = {"fresh_layout_iou_drop_max_pp": .5, "fresh_episode_iou_drop_max_pp": 2.,
            "town_weathers": ["clear", "wet", "dusk"]}


def utc():
    return datetime.now(timezone.utc).isoformat()


def local(value):
    if sys.platform == "linux" and len(value) > 2 and value[1] == ":":
        return Path("/mnt/" + value[0].lower() + "/" + value[3:].replace("\\", "/"))
    return Path(value)


def plan(output, training):
    config = json.loads((training / "run_config.json").read_text())
    checkpoint = training / "best.keras"
    if not config.get("finished_utc") or sha(checkpoint) != config["candidate_sha256"]:
        raise RuntimeError("Use a finished training run's kept checkpoint")
    history = config["history"]["val_road_iou"]
    if config["best_epoch"] != 1 + max(range(len(history)), key=history.__getitem__):
        raise RuntimeError("The kept epoch is not the best town validation epoch")
    output.mkdir(parents=True, exist_ok=False)
    previous = {e["seed"] for e in json.loads((ROOT / "dataset/simulation_india_v5/plan.json").read_text())["episodes"]}
    previous |= EARLIER_CONFIRMATION_SEEDS | {7, 42, 137}
    scenes = [
        ("crossroad", 10., "lowrise", "worn_warm", [("mixed", "overcast", 5101), ("oncoming", "dusk", 5109)]),
        ("t_north", 11., "apartments", "cool_aggregate", [("pedestrian", "wet", 5201), ("clear_overtake", "clear", 5209)]),
        ("t_south", 10., "lowrise", "cool_aggregate", [("junction", "dusk", 5301), ("return_gap", "wet", 5309)]),
        ("straight", 11., "apartments", "worn_warm", [("mixed", "clear", 5401), ("pedestrian", "overcast", 5409)]),
    ]
    documents = []
    for layout, radius, scenery, palette, episodes in scenes:
        entries = []
        for i, (case, weather, seed) in enumerate(episodes):
            if seed in previous:
                raise RuntimeError(f"Seed {seed} was used before")
            entries.append({"episode_id": f"fresh_{layout}_{i + 1:02}", "layout": layout, "split": "test", "case": case,
                            "weather": weather, "seed": seed, "sim_seconds": 60,
                            "sun_azimuth_deg": 85. if i == 0 else 265., "capture_hz": 1,
                            "camera_profile": {"height_m": 1.30 if i == 0 else 1.45, "pitch_deg": -1. if i == 0 else .5,
                                               "yaw_deg": -1. if i == 0 else 1., "fov_deg": 92. if i == 0 else 98.}})
        document = {"role": "fresh_confirmation_only", "layout": layout,
                    "confirmation_scene": {"junction_radius_m": radius, "scenery": scenery, "asphalt_palette": palette},
                    "episodes": entries}
        save(output / f"plan_{layout}.json", document)
        documents.append(document)
    town_scores = training / "results.json"
    selection = {"frozen_utc": utc(), "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
                 "checkpoint_sha256": sha(checkpoint), "selected_epoch": config["best_epoch"],
                 "criterion": "Maximum town validation road IoU; no confirmation pixels seen",
                 "validation_road_iou": max(history), "threshold": .5, "scope": "recorded_carla_only",
                 "training_allowed": False, "shared_real_deployment_approved": False,
                 "trained_from_sha256": config["base_sha256"], "training_run": training.relative_to(ROOT).as_posix(),
                 "town_test_scores": town_scores.relative_to(ROOT).as_posix(), "town_test_scores_sha256": sha(town_scores)}
    save(output / "selection.json", selection)
    lock = json.loads((ROOT / "models/segmentation_final_lock.json").read_text())
    manifest = {"schema": "simulator_road_model_v1", "scope": "recorded_carla_only", "training_allowed": False,
                "input_shape": [512, 512, 3], "normalization": "RGB /127.5 -1 exactly once", "threshold": .5,
                "shared_real_deployment_approved": False, "base_checkpoint_sha256": lock["checkpoint_sha256"],
                "checkpoint": selection["checkpoint"], "checkpoint_sha256": selection["checkpoint_sha256"],
                "selection_artifact": (output / "selection.json").relative_to(ROOT).as_posix(),
                "selection_artifact_sha256": sha(output / "selection.json")}
    save(output / "simulation_model.json", manifest)
    protocol = {"created_utc": utc(), "status": "planned", "training_allowed": False, "model_control": False,
                "selection_sha256": sha(output / "selection.json"),
                "model_manifest_sha256": sha(output / "simulation_model.json"),
                "current_model_manifest": (CURRENT / "simulation_model.json").relative_to(ROOT).as_posix(),
                "current_model_manifest_sha256": sha(CURRENT / "simulation_model.json"),
                "episodes": 8, "target_frames": 480, "capture_hz": 1, "scene_plans": documents,
                "sampling": "All frames of all predeclared episodes; no accuracy-based frame or episode selection",
                "criteria": CRITERIA, "protected_sha256": protected(), "simulation_checkpoint_sha256": sha(checkpoint),
                "limits": ["The fresh layouts are the generated road families of the original set (new seeds, weather "
                           "and cases); the town scores are other sessions on the same town map",
                           "Recorded replay comparison; not live camera latency or vehicle control",
                           "No training, reselection or tuning on these scores"]}
    save(output / "plan.json", protocol)
    print(json.dumps({"status": "planned", "checkpoint_sha256": selection["checkpoint_sha256"],
                      "seeds": [e["seed"] for d in documents for e in d["episodes"]]}))


def evaluate(output):
    capture = json.loads((output / "capture.json").read_text())
    protocol = json.loads((output / "plan.json").read_text())
    if capture["status"] != "captured_unscored" or len(capture["episodes"]) != 8:
        raise RuntimeError("Finish all eight predeclared captures first")
    if (output / "evaluation_status.json").exists():
        raise FileExistsError("Preserve previous evaluation attempts")
    assert protected() == protocol["protected_sha256"]
    assert sha(output / "simulation_model.json") == protocol["model_manifest_sha256"]
    assert sha(ROOT / protocol["current_model_manifest"]) == protocol["current_model_manifest_sha256"]
    state = {"status": "starting", "started_utc": utc(), "models": []}
    save(output / "evaluation_status.json", state)
    try:
        for name, manifest in (("candidate", output / "simulation_model.json"),
                               ("current", ROOT / protocol["current_model_manifest"])):
            argv = [sys.executable, "-u", str(ROOT / "setup/evaluate_carla_road_frames.py"), "--output", str(output / name),
                    "--device", "gpu", "--max-wall-seconds", "900", "--simulation-model", str(manifest)]
            for episode in capture["episodes"]:
                argv += ["--episode", str(local(episode))]
            record = {"name": name, "started_utc": utc(), "argv": argv}
            state["models"].append(record)
            state["status"] = "evaluating_" + name
            save(output / "evaluation_status.json", state)
            with (output / (name + ".log")).open("w") as log:
                process = subprocess.run(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=960)
            record["exit_code"] = process.returncode
            if process.returncode:
                raise RuntimeError(f"Evaluation failed: {name}; see its log")
            report = json.loads((output / name / "report.json").read_text())
            assert report["status"] == "completed" and report["model_weights_unchanged"] and report["protected_files_unchanged"]
            record.update(frames=sum(e["frames"] for e in report["episodes"]), metrics=report["metrics"])
            save(output / "evaluation_status.json", state)
            print(json.dumps({"model": name, "frames": record["frames"], "road_iou": report["metrics"]["road_iou"]}), flush=True)
        state.update(status="completed", finished_utc=utc(), protected_unchanged=protected() == protocol["protected_sha256"])
        assert state["protected_unchanged"]
    except BaseException as error:
        state.update(status="failed_preserved", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save(output / "evaluation_status.json", state)


def finalize(output):
    protocol = json.loads((output / "plan.json").read_text())
    selection = json.loads((output / "selection.json").read_text())
    if (output / "results.json").exists():
        raise FileExistsError("Preserve the earlier result")
    assert json.loads((output / "evaluation_status.json").read_text())["status"] == "completed"
    assert protected() == protocol["protected_sha256"]
    assert sha(ROOT / selection["checkpoint"]) == selection["checkpoint_sha256"] == protocol["simulation_checkpoint_sha256"]
    reports = {k: json.loads((output / k / "report.json").read_text()) for k in ("candidate", "current")}
    assert reports["candidate"]["runtime"]["checkpoint_sha256"] == selection["checkpoint_sha256"]
    episodes = []
    for new, old in zip(reports["candidate"]["episodes"], reports["current"]["episodes"], strict=True):
        assert new["name"] == old["name"] and new["source_manifest_sha256"] == old["source_manifest_sha256"]
        assert new["frames"] == old["frames"]
        episodes.append({"episode": new["name"], "frames": new["frames"], "candidate_road_iou": new["metrics"]["road_iou"],
                         "current_road_iou": old["metrics"]["road_iou"],
                         "delta_pp": 100 * (new["metrics"]["road_iou"] - old["metrics"]["road_iou"])})
    frames = sum(e["frames"] for e in episodes)
    overall = 100 * (reports["candidate"]["metrics"]["road_iou"] - reports["current"]["metrics"]["road_iou"])
    town_path = ROOT / selection["town_test_scores"]
    assert sha(town_path) == selection["town_test_scores_sha256"]
    town = json.loads(town_path.read_text())
    checks = {"fresh_layouts_overall": overall >= -CRITERIA["fresh_layout_iou_drop_max_pp"],
              "fresh_layouts_every_episode": min(e["delta_pp"] for e in episodes) >= -CRITERIA["fresh_episode_iou_drop_max_pp"]}
    town_rows = {}
    for weather in CRITERIA["town_weathers"]:
        b, c = town["base"][f"town_test/{weather}"], town["candidate"][f"town_test/{weather}"]
        town_rows[weather] = {"pairs": c["pairs"], "current_road_iou": b["road_iou"], "candidate_road_iou": c["road_iou"],
                              "current_near_nonroad_as_road": b["lower_nonroad_taken_for_road"],
                              "candidate_near_nonroad_as_road": c["lower_nonroad_taken_for_road"]}
        checks[f"town_{weather}_iou"] = c["road_iou"] >= b["road_iou"]
        checks[f"town_{weather}_near_ground"] = c["lower_nonroad_taken_for_road"] <= b["lower_nonroad_taken_for_road"]
    passed = all(checks.values()) and frames >= 470
    result = {"status": "completed" if passed else "criteria_not_met", "completed_utc": utc(),
              "checkpoint": selection["checkpoint"], "checkpoint_sha256": selection["checkpoint_sha256"],
              "selected_epoch": selection["selected_epoch"], "threshold": .5, "episodes": len(episodes), "frames": frames,
              "trained_or_tuned_on_confirmation": False, "criteria": CRITERIA, "checks": checks,
              "fresh_layouts": {"candidate": reports["candidate"]["metrics"], "current": reports["current"]["metrics"],
                                "delta_road_iou_pp": overall, "per_episode": episodes},
              "town_test": town_rows, "limits": protocol["limits"]}
    save(output / "results.json", result)
    print(json.dumps({"status": result["status"], "checks": checks, "delta_road_iou_pp": round(overall, 3)}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "preflight", "capture", "evaluate", "finalize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training", type=Path, default=ROOT / "runs/simulation_town_finetune_20261128_02")
    args = parser.parse_args()
    output = local(str(args.output)).resolve()
    if output.parent != ROOT / "runs" or not output.name.startswith("simulation_confirmation_"):
        raise ValueError("Use a new runs/simulation_confirmation_* directory")
    if args.stage == "plan":
        plan(output, local(str(args.training)).resolve())
    elif args.stage in ("preflight", "capture"):
        import prepare_simulation_confirmation as stages
        getattr(stages, args.stage)(output)
    else:
        {"evaluate": evaluate, "finalize": finalize}[args.stage](output)
