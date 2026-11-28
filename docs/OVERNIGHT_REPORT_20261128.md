# Overnight work, 28 November

Driving fixes and a road model fine-tuned on the connected town, worked on overnight in a separate branch and
merged once the town road model had passed drives in all four weathers (28 Nov afternoon). The road model, its
training run and its confirmation are run artifacts under `runs/`, which the repository does not track.

## What changed

1. **The sat-nav's route line now checks the kerb the camera follows** (`_route_check`, `route_check_m`,
   `route_check_hold_s`). Between junctions, with a destination, when the kerb path is more than 1.2 m off the
   route line 4-10 m ahead, the road model has taken something for road (wet pavement) or missed road, and the car
   follows the route line until the two have agreed for 3 s. Not during a pass, a junction, backing up or a U-turn.
   - 27 Nov, after the weather was switched to wet: the car followed the wet pavement's far edge, drove 3.3 m left
     of its lane and pushed on something at the roadside.
   - Offline (road seen 3 m beyond the kerb): 0.05 m off the lane with the check, 3.1 m without.
2. **Junction paths keep closer to the route line**: the Hybrid A\* cost for straying from it went from 0.3 to 0.6
   per metre. The 26 Nov kerb strike at Market junction (sharp left) was the plan's doing: a re-plan at 126.8 s bent
   so sharply that the steering point sat 2 m ahead and 3 m left, and the car turned into the inside kerb. Offline,
   with the inside corner seen as road, the body goes 0.51 m past the road's edge instead of 0.82 m; at 1.0 the
   planner ran out of time going round a stopped car, at 0.6 it does not (three runs, 7 of 7 each).
3. **A U-turn that starts inside the edge strip no longer deadlocks** (`uturn_tight_edge_m`). On a 2.8 m lane the
   car stopped 0.21 m left of the lane's centre and 3 degrees askew; its corners were already inside the 0.35 m
   strip, neither move had room, it switched 13 times in 0.2 s, gave up and drove 1.3 km round. Such a turn now
   keeps 0.1 m from the road's edges instead. Offline: gave up before; turns round in 3 moves now, 0.16 m inside.
4. **The car lines up on the map's lane centre before turning round** (`uturn_line_up_m`, `uturn_start_slack_m`).
   For the last 20 m it follows the lane's centre in the turn's own street frame instead of the kerb, so it stops
   where the turn expects it; and a corner that starts the turn outside the edge strip anyway may swing up to
   0.15 m beyond where it began, rather than every move being refused. The second wet run of the night: wet
   pavement taken for road put the car 0.86 m left of its lane's centre, 9 degrees askew and partly past the map's
   edge (fix 3's 0.1 m margin could not help), and the turn gave up after 13 moves and drove 1.4 km round.
   Offline, with the camera's road 0.8-1.6 m beyond the map's edge: gave up every time before; now stops within
   0.01 m of the centre and turns round in 3 moves inside the map's edges.
5. **Checkout support and a run-ending race**: the CARLA session's engine-path check resolves both sides, so a
   checkout whose `tools/` links to another copy's engine works (`setup/carla/run_session.py`); and writing
   `progress.json` retries briefly when Windows reports the file busy, instead of ending the run
   (`integration/carla_starter.py`).
6. **Road model: a training set from the connected town and a fine-tuned candidate** (see the last section;
   `setup/build_town_footprint.py`, `setup/build_town_road_dataset.py`, `train_town_finetune.py`,
   `setup/compare_road_models.py`). On test runs it never saw, road IoU 0.80 -> 0.995 (wet 0.79 -> 0.993), near
   ground taken for road 14% -> 0.2%, the original validation set unchanged (0.999 -> 0.998). Confirmed in the
   morning (`setup/confirm_town_road_model.py`) and driven in clear, overcast, wet and dusk: every pin, no contact,
   no reset, last pin 8-23% sooner. Camera driving uses it with `-RoadModel town`; the default is still the current
   model.
7. **A road-model diagnostic by weather** (`setup/diagnose_road_weather.py`), see below.

## Checks

| Suite | Result |
| --- | --- |
| `setup/verify_camera_destinations.py` | 71 of 71 (4 new: wet pavement, inside corner, narrow-street U-turn, wet-pavement U-turn) |
| `setup/verify_camera_driving.py` | 62 of 62 |
| `setup/verify_rl_speed.py --suites` | 23 of 23 |

## CARLA runs (seed 8101, from the overnight checkout)

**Wet, the whole run, to point -121,-70** (`runs/camera_driving_20261128T030820`; code with the route check, before
fixes 2 and 3): reached the pin after a 1.3 km detour (the narrow-street U-turn of fix 3 gave up at the start).

| | This run | 27 Nov (wet from mid-run, no route check) |
| --- | --- | --- |
| Distance | 1327 m | 729 m |
| Contact frames | 0 | 2890 |
| Off the road / wrong side | 0 s / 0 s | 169 s / 76 s |
| Resets | 0 | 6 (all by the R key) |
| Lane centre outside junctions, median / p90 | 0.07 / 0.23 m | 0.15 / 0.70 m |

The route check took over 20-odd times, 1.2-2.6 m apart, mostly for a second or two; with a 1 s hold it swapped
lines about once a second at times, so the hold is now 3 s.

**Clear, three pins: -121,-70; -214,-195; 117,-76** (`runs/camera_driving_20261128T033957`; fixes 1-3): all three
reached (117, 287 and 501 s), each with a U-turn (5, 5 and 3 moves), 1251 m, no contact, no reset. The 13 s off the
lane and 13 s on the wrong side all fall inside the U-turns. The session is marked failed only for the town's own
checks: this route does not visit all five districts, and two rule-driven vehicles (a car and a motorcycle)
overlapped at 610 s. These pins never use the 26 Nov sharp left, so fix 2 was not exercised; the route check fired
during the U-turns, where there is nothing to compare, and now does not.

**Clear, the 26 Nov sharp left: -121,-70; Market street; -285,-110** (`runs/camera_driving_20261128T040050`;
fixes 1-3): the leg to Market street takes connector 130, the left at Market junction where the car struck the
inside kerb on 26 Nov. All three pins reached (119, 302 and 385 s), no contact. Measured from ground truth against
the connector's lane centre while the car was on it:

| | This run | 26 Nov |
| --- | --- | --- |
| Furthest towards the inside kerb | 0.62 m | 1.36 m |
| Median towards the inside | 0.47 m | 1.03 m |
| Time on the connector | 9 s | 37 s (29 s pushing on the kerb) |

One turn in one run, so a sign rather than proof. The planner behaved as it did on 26 Nov (most re-plans found no
goal in view, two ran out of time); what changed is the shape of the paths it did find. The session stopped at
542 s, long after the last arrival, with "perception unavailable": a short fine-tuning test started on the
same GPU starved the road and detector workers. GPU work now waits for CARLA runs to finish.

**Wet, the same three pins plus Colony street and Residential square** (`runs/camera_driving_20261128T041509`;
fixes 1-3): all five reached (120, 337, 426, 500 and 692 s), 1510 m, no contact, no reset, no perception gap.
The sharp left in the rain: 0.67 m at most towards the inside kerb, median 0.45 m (clear: 0.62 / 0.47 m). Lane
centre outside junctions while moving: median 0.11 m, p90 0.47 m. Of the 22 s off the lane and 19 s on the wrong
side, all but 6.6 s were inside the four U-turns; those 6.6 s were the car drawing in to the kerb on arriving at
Market street.

**Overcast: Market street; Bazaar gate; Bus stop; Village gate; Village road** (`runs/camera_driving_20261128T043357`;
the north and east of the town): all five reached (35, 73, 170, 327 and 635 s), 1759 m through three districts, no
contact, no reset. Lane centre outside junctions while moving: median 0.02 m, p90 0.47 m. All 4.8 s off the lane
and 18 s on the wrong side were inside U-turns.

**Wet again: Colony street; Colony junction; Irregular junction; Village road** (`runs/camera_driving_20261128T045210`;
fixes 1-3, before fix 4): all four reached (527, 621, 733 and 771 s), 2103 m through all five districts, no
contact. Two faults, both from wet pavement taken for road:

- The first U-turn gave up at 20 s (fix 4 above) and the car drove 1.4 km round.
- At 39-69 s it braked for a person standing about 0.4 m onto the pavement until the town's 30 s stall rule moved
  it (the run's one reset). The car was on its lane's centre (0.04 m off), but its steering line bent left over
  the first metres (0.4 m left at 5 m, 0.1 m right at 6 m): beside the person the road model took the wet pavement
  for road, the kerb fit followed it, and the person fell just inside the line's 0.5 m margin; stopped, nothing
  changed. Not fixed in the driver: it is the road model's error, which the fine-tune below targets.

The 20.6 s off the lane on streets were the car drawing in to the kerb at two pins; the U-turns account for the
rest. Lane centre outside junctions while moving: median 0.05 m, p90 0.41 m.

**The same wet route again, with fix 4** (`runs/camera_driving_20261128T081244`): the first U-turn began 0.00 m
from the lane's centre and 0.1 degrees askew (0.86 m and 9 degrees the time before) and took 5 moves; all four
pins by 337 s instead of 771 s, 883 m, no contact, no reset, under 1 s in all slowed for people. Street time off the lane
(18 s) was drawing in to the kerb at two pins. Lane centre outside junctions while moving: median 0.05 m, p90
0.37 m.

## The road model in wet weather

Run on frames the town runs saved (every third), labelled from CARLA's own segmentation the way
`setup/prepare_indian_world_labels.py` does (road = tag 1 or the scenery's asphalt, pavement = tag 2 or a median):

| Weather | Road IoU | Road found | Pavement taken for road | Other ground taken for road (lower half) |
| --- | --- | --- | --- | --- |
| Clear | 0.55 | 91% | 0.0% | 27% |
| Dusk | 0.69 | 97% | 0.0% | 19% |
| Wet | 0.49 | 88% | 13.3% | 37.5% |

Correction: the pavement column means little. In this town almost nothing carries CARLA's pavement tag (112
thousand pixels in all, all in wet frames); the pale pavements beside the road are the scenery's ground plane, so
they fall under "other ground". That column is the one to read: in wet weather the model takes 38% of the ground
near the car for road, against 27% in clear and 19% at dusk. The model was trained on four small generated
layouts, never on the connected town. These labels also call the unpaved rural road non-road, so the table
overstates the errors there; the scores in the next section, with labels that count it as road, replace it.

## Fine-tuning the road model on the connected town

**Data.** `setup/build_town_road_dataset.py` makes training pairs from the frames town runs save (1 Hz RGB,
instance segmentation, depth and camera pose), in the original set's format. Each run goes to one split only:
train has tonight's wet, overcast and second wet runs, the 9 Nov dusk run and seven clear runs; validation the
27 Nov run (the pavement driving: wet, then dusk) and a clear run; test tonight's first wet run, the 9 Nov
dusk/clear run and two clear runs. 2009 / 273 / 751 pairs. Most older wet and dusk runs' frame files had been
cleared, hence tonight's extra runs.

**First attempt, withdrawn.** Labels were "road = an asphalt piece" (`runs/simulation_town_finetune_20261128_01`).
The scores looked excellent (test IoU 0.645 -> 0.996), but the side-by-side pictures showed why: on the rural road
the car's own lane is unpaved, its surface the ground plane, so those labels called the lane non-road, and the
model learnt to stop seeing it. A fine-tune that loses the rural road would be worse than the model it replaces;
the scores could not show it because they were measured against the same labels.

**Second attempt.** Labels now count the ground plane as road where it lies inside one of the map's driving lanes
(`setup/build_town_footprint.py` draws them offline from the run's own map.xodr; each pixel is placed with the
saved depth and camera pose, as the original set was labelled), leaving out 0.2 m either side of a lane's edge and
ground beyond 40 m. Check of the placement: near asphalt (within 30 m) lands inside the driving lanes in 100% of
samples, in all 17 runs. Dataset `dataset/simulation_town_v2`.

**Training** (`train_town_finetune.py`, `runs/simulation_town_finetune_20261128_02`): from the confirmed
checkpoint, encoder blocks 13-16 and the decoder, every BatchNorm frozen, Adam 1e-4, batch 4, 6 epochs, each
epoch the 2009 town pairs plus 1000 of the original training pairs (so the generated layouts are not forgotten);
kept epoch 5, the best town validation IoU. Under 8 minutes on the laptop GPU.

**Results** on runs it never saw (threshold 0.5, valid pixels only; "near" is the lower half of the picture, where
the kerb is followed):

| | Road IoU | Road found | Non-road taken for road | Near non-road taken for road |
| --- | --- | --- | --- | --- |
| Town test, clear (461) | 0.802 -> 0.997 | 90.7% -> 99.8% | 4.1% -> 0.0% | 12.3% -> 0.1% |
| Town test, wet (222) | 0.788 -> 0.993 | 90.6% -> 99.6% | 5.3% -> 0.1% | 17.3% -> 0.4% |
| Town test, dusk (67) | 0.847 -> 0.992 | 95.6% -> 99.6% | 4.4% -> 0.1% | 14.2% -> 0.5% |
| Town validation, wet (108) | 0.698 -> 0.992 | 92.0% -> 99.5% | 8.4% -> 0.1% | 23.7% -> 0.2% |
| Original validation (200) | 0.999 -> 0.998 | 99.9% -> 99.9% | 0.0% -> 0.0% | 0.1% -> 0.2% |

![The current road model and the town fine-tune on four test frames](results/camera_driving/road_model_town_finetune_20261128.png)

Four test frames (wet, wet, dusk on the rural road, clear);
left the picture, middle the current model, right the candidate; green road, red road where the labels say
non-road. The current model's errors sit on the left-hand pavement, the edge the kerb follower steers by; the
candidate's do not, it keeps the unpaved rural lane, and it also sees the oncoming lane beyond a divider.

**What these numbers do not show.**

- Every run is in the same town: test runs are other sessions, traffic and weather on the same streets, not new
  places. That is what camera driving needs here, but it is not evidence for an unseen town.
- They are pixel scores, not a drive. The candidate has not driven: camera driving loads only the checkpoint
  named in `setup/run_camera_driving.py` with a completed confirmation record, and this work wrote none.
- Overcast appears once in validation and test (one frame each), so it is not reported.

## Confirmation (28 Nov morning)

`setup/confirm_town_road_model.py`, output `runs/simulation_confirmation_20261128_01`. The plan stage fixed the
candidate (`runs/simulation_town_finetune_20261128_02/best.keras`, sha256 `39c261ff17db6374...`, trained from the
confirmed `8d8c9fd7...`) and the pass criteria before any frame existed; preflight and capture are the existing
confirmation stages, unchanged: eight fresh 60 s episodes on the four generated layouts, seeds 5101-5409 (used by
no training, validation, test or the 23 Oct confirmation), 480 frames, all scored.

| Check (predeclared) | Result |
| --- | --- |
| Fresh layouts, all frames: at most 0.5 points below the current model | 0.9954 vs 0.9972 (-0.18) |
| Fresh layouts, every episode: at most 2 points below | worst -0.50 (oncoming, dusk) |
| Town test, road IoU at least the current model's: clear / wet / dusk | 0.997 / 0.993 / 0.992 vs 0.802 / 0.788 / 0.847 |
| Town test, near ground taken for road no more than the current model's | 0.1% / 0.4% / 0.5% vs 12.3% / 17.3% / 14.2% |

Status "completed". Two evaluation attempts failed before scoring any frame and are kept beside the result: the
WSL environment no longer has PyAV, which the evaluator imports through `predict_road_video.py` though it scores
PNG frames only (`setup/evaluate_carla_road_frames.py` now runs it unchanged with a stand-in that raises if used),
and three locked-test records the evaluator hashes were not in this checkout (copied unchanged from the main one).

**Driving with it**: `Start_Camera_Driving.cmd -RoadModel town` (or `--road-model town`); the default is still the
current model. The launcher refuses a road model whose confirmation record is not "completed" for its checkpoint.

## Test drive with the town model

Wet, the same five pins as last night's first wet route (`runs/camera_driving_20261128T144622`, `-RoadModel town`),
against that run with the current model (`runs/camera_driving_20261128T041509`):

| | Current model | Town model |
| --- | --- | --- |
| Pins reached (5) | by 692 s | by 536 s |
| Distance / contacts / resets | 1510 m / 0 / 0 | 1510 m / 0 / 0 |
| Route check took over | 24 times | 2 times |
| "Wide road area" (slowed, unsure of the road) | 69 s | 0 s |
| Junction turns on the route line (no plan found) | 53 s | 0 s |
| Slowed or stopped for people | 19 s | 12 s |
| Sharp left at Market junction, towards the inside kerb (most / median) | 0.67 / 0.45 m | 0.53 / 0.42 m |
| Off the lane / wrong side | 22 s / 19 s (U-turns, one pull-in) | 17 s / 15 s (all in U-turns) |
| Lane offset outside junctions, signed median (p10 / p90), right positive | +0.05 m (-0.08 / +0.18) | +0.11 m (-0.08 / +0.17) |

With the town model the road it sees agrees with the map: the route check had almost nothing to correct, the
junction planner always found a path, and all four U-turns began within 0.03 m of the lane's centre. The car sits
about 6 cm further right (away from the kerb): it now places the kerb correctly and keeps 1.5 m from it, which is
0.1 m right of a 2.8 m lane's centre.

**The other weathers** (28 Nov afternoon; each on a route the current model drove the night before).
Predeclared bar for "working well": every pin reached, no contact, no reset, never stopped for a lost road, time
off the lane or on the wrong side only in U-turns or drawing in at a pin, lane keeping no worse than the current
model's.

| Weather, route | Model | Pins reached by | Contacts / resets | Off lane or wrong side, outside U-turns | Lane offset p10 / median / p90, abs p90 | Route check / junction fallback |
| --- | --- | --- | --- | --- | --- | --- |
| Clear, -121,-70; -214,-195; 117,-76 | current | 501 s | 0 / 0 | none | -0.04 / +0.18 / +0.20, 0.22 m | 3 / 51 s |
| | town | 462 s | 0 / 0 | none | -0.03 / +0.17 / +0.18, 0.21 m | 0 / 0 s |
| Overcast, Market street ... Village road (5) | current | 635 s | 0 / 0 | none | -0.07 / -0.00 / +0.16, 0.26 m | 6 / 48 s |
| | town | 573 s | 0 / 0 | none | -0.07 / -0.02 / +0.18, 0.28 m | 0 / 0 s |
| Wet, the five pins above | current | 692 s | 0 / 0 | 2 s street, 5 s pin | -0.08 / +0.05 / +0.18, 0.19 m | 24 / 53 s |
| | town | 536 s | 0 / 0 | none | -0.08 / +0.11 / +0.17, 0.18 m | 2 / 0 s |
| Dusk, Colony street ... Village road (4) | current (wet) | 336 s | 0 / 0 | 7 s street, 11 s pin | -0.08 / +0.00 / +0.13, 0.17 m | 10 / 29 s |
| | town | 272 s | 0 / 0 | none | -0.08 / +0.02 / +0.18, 0.23 m | 0 / 0 s |

Every run meets the bar. The overcast and dusk routes run along the rural road (the unpaved lane the first labels
got wrong) and the overcast one passes the spot of last night's bystander wait; neither caused a stop. Lane keeping
is the same within 2-6 cm everywhere (the dusk route has no dusk run with the current model; its comparison is the
same route in the wet). Seed 8101 throughout, one run per weather. The clear, overcast and dusk sessions were
stopped with the stop file once every pin was reached, rather than idling to their time limit.

One run (the first clear attempt) died while the town was being built, before it drove: the town writes
`progress.json` by replacing it, and Windows refuses that while another process has the file open; a run watcher
read it at that instant. `integration/carla_starter.py` `write_json` now retries for up to a second instead of
ending the run (tested with a reader holding the file 0.2 s: replaced after 0.26 s).
