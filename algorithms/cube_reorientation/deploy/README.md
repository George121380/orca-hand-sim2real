# Real-hand runtime for the cube policy

Runs the released policy on the hand without PyTorch: `assets/policy.npz` is the actor as plain numpy (max difference to
the training network 3e-6), driven at 20 Hz together with the 24-orientation planner and a two-camera AprilTag tracker.

```
pip install -r ../requirements-deploy.txt       # numpy, opencv, pyrealsense2, pyserial
```

## Before you start

- **Cameras**: 30-45 cm from the palm, looking down at 30-60 degrees, from two different sides; each must see at least
  two faces of the cube. Put your serial numbers in `cube_deploy/tracker.py` (`DEFAULT_SERIALS`).
- **Wrist**: fixed and palm level; the simulation has no wrist motion.
- **Cube**: print it from [`../print`](../print), stick the six tags flat and matte, then check them with
  `python -m cube_deploy.stickers` (turn the cube in front of a camera; it names any sticker on the wrong face or
  rotated). Weigh it.
- **Serial port**: nothing else may hold it (stop the servo console).

## Sequence

| Step | Command | What to look for |
|---|---|---|
| 1 | `python run.py check` | read-only; ends with `RESULT: OK`, all 16 joints inside their usable range, about 12 V |
| 2 | terminal A: `python run.py rest` | hand curls into the rest pose and holds; place the cube (ID4 up, ID0 toward the fingertips) and let it settle |
| 3 | terminal B: `python -m cube_deploy.calib calibrate` | both cameras OK |
| 4 | terminal B: `python -m cube_deploy.calib verify` | re-place the cube the same way; every check passes |
| 5 | optional: `python -m cube_deploy.calib level` | cube flat on the table; palm tilt < 5 degrees |
| 6 | Enter in terminal A | rest ends, torque off |
| 7 | `python run.py shadow --seconds 30` | torque off; turn the cube by hand and watch the tracker and the goal error |
| 8 | `python run.py live --prims yaw_plus --seconds 20` | first powered test: one primitive; Ctrl-C at any time |
| 9 | `--prims yaw_minus`, `--prims roll_to_wrist` | the other two primitives |
| 10 | `python run.py live --goals 2 5 1`, then `python run.py live --seconds 60` | planner chaining faces; 60 s of random goals as in simulation |

Every run is logged to `runs/<mode>-<time>/` (`steps.npz`, `events.json`; `--record` also saves camera frames, and
`tools/render_overlay.py` turns them into an overlay video).

## Safety

- Ctrl-C freezes the fingers for 0.3 s, then turns torque off and restores the torque-limit register to 10 %.
- Automatic stop on: temperature >= 65 C, overcurrent / overload / overheat fault bits, voltage outside 10.5-13.6 V, a
  joint 40 ticks beyond its usable range, 5 missed replies in a row, current above 1500 mA for 3 s, cube not seen for
  1 s or off the palm.
- Finger torque limit 500 (as during the servo measurements); `--torque-limit 300` if the grip looks too hard.

## Tests

| Test | What it checks |
|---|---|
| `tests/test_core_vs_sim.py` | step-by-step against the training simulator: observation difference 3e-7, target difference 2e-7; the numpy controller alone reaches 19.4-19.6 goals/min with no drops (needs the training environment and a GPU) |
| `tests/test_run_fake.py` | full `check` / `rest` / `shadow` / `live` cycle on a fake servo bus, including an over-temperature stop |
| `tests/test_tracker_synthetic.py` | tracker on synthetic images: 95 % of poses within 1.8 mm / 0.5 degrees when two or more tags are visible |
| `tests/test_stickers.py` | the sticker checker finds swapped and rotated stickers |

## Known risks

- Camera calibration relies on where the cube settles in the palm. In simulation it leans about 12 degrees toward the
  fingertips; if the real hand settles it differently, the offset goes unnoticed by `verify`.
- Cube mass, friction and the height of the wrist base are estimates in simulation.
- Fast turns can blur the tags; if the tracker age is often above 2 frames, add light or use `--exposure`.
