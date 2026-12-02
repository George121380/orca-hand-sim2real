**English** · [中文](README.zh-CN.md)

# Real-to-sim alignment from two cameras

A servo reports encoder ticks, a simulator wants joint angles. On a tendon-driven hand the relation between the two
changes every time a tendon is re-tensioned or a horn is re-seated. This module measures it from photos: it drives the
real hand through known poses, renders the **unmodified** official ORCA v1 MuJoCo model on top of the photos, and
solves for

- a straight line `qpos = a + b * ticks` for each of the 16 finger joints, and
- the pose of each camera relative to the palm.

No markers on the fingers, no manual clicking. One run takes about 4 minutes on the hand and 14 minutes of compute.

![Held-out random poses](../../docs/media/align_random_poses.jpg)

*Model outline (coloured, one colour per finger) drawn on photos of random 16-joint poses that were not used in the
fit. Left: cam5, right: cam6.*

## Result (2026-12-01, after the hand and both cameras were moved)

| | median | 90th percentile |
|---|---:|---:|
| Outline error, 424 fitted photos | 1.40 px (~0.4 mm) | 2.07 px |
| Fingertip outline error | 1.96 px | 4.0 px |
| 24 held-out random poses, outline | 1.42 px | 2.25 px |
| 24 held-out random poses, fingertip | 2.03 px | 4.4 px |

Solving with cam5 only and with cam6 only gives lines that agree within 6 degrees over the whole travel for 13 joints
(within 4 degrees for 10). Middle PIP, pinky PIP and thumb DIP are flagged low confidence: one camera looks almost
straight along their bending axis.
The full table is [`results/20261201-evening/report.txt`](results/20261201-evening/report.txt).

The run also answers "did the hand change?". Keeping the previous mapping and refitting only the cameras leaves a
fingertip error of 4.4 px median and 20 px at the 90th percentile, against 2.0 / 4.0 px with a new mapping: moving the
hand had shifted five thumb and pinky joints by 3-6 degrees, so recalibrating the cameras alone would not have been
enough.

## How it works

1. **Capture** (`capture.py`). With all joints at the saved neutral, each joint walks 15 levels across its saved travel
   (10 up, 5 down) while two RealSense cameras record. Then 24 random 16-joint poses are held; they are kept out of the
   fit and used only to check it. A current guard stops a joint that stalls or pushes another finger.
2. **Silhouettes** (`segment.py`). The printed hand is white, the table dark. A per-view "bright zone" (background that
   looks white where the model says no hand can be) gets a stricter threshold; the wrist tag and optional static
   polygons are ignored.
3. **Initial guess** (`init.py`). The 20 mm AprilTag on the wrist base, composed with the tag-to-palm transform of the
   previous result, gives each camera pose up to the tag's rotation and the wrist hinge angle; both are searched, then
   refined by a local silhouette-IoU search and a short solve on the neutral photos.
4. **Bundle adjustment** (`solver.py`). Residuals are signed pixel distances between the rendered model outline and the
   photo outline, in both directions, with a Huber loss. Analytic Jacobians come from the depth render (the 3D point
   behind every outline pixel) and the kinematic chain. Unknowns: 2 camera poses, 16 x (a, b), one boundary offset per
   camera. All 16 servos' ticks are applied in every photo, so the non-moving joints are constrained too.
   Levels where the servo did not reach its target, another joint was pushed, or the model fingers would interpenetrate
   are dropped. A 45 px window first, then 20 px, so a bad start does not lock onto the wrong edge.
5. **Checks**: separate cam5-only and cam6-only solves (confidence per joint), a free fit per level (linearity), a
   hysteresis term, the held-out random poses, and the previous mapping with cameras-only refit.

Speed: 14 worker processes each keep their photos' distance transforms in memory, so one Levenberg-Marquardt step
only re-renders the model (about 4 s for 1100 photos).

## Usage

```bash
pip install -r requirements.txt               # mujoco, opencv, scipy, pillow (+ pyrealsense2, pyserial for capture)
python ../../scripts/bootstrap.py             # fetches the official model into .upstream/
cd algorithms/real2sim_alignment

python -m hand_align capture                  # needs the bus and both cameras; ~4 min
python -m hand_align preview ~/hand_align_runs/<run>     # check the segmentation first in a new scene
python -m hand_align fit ~/hand_align_runs/<run>         # ~14 min; prints the report
python -m hand_align report ~/hand_align_runs/<run>      # overlay sheets + fit video
```

`fit` starts from the bundled previous result (`hand_align/data/prior`). Pass `--search-neutral` after re-tightening
tendons (neutral angles may have moved by tens of degrees). If something white sits next to the hand, list it in
`<run>/scene.json` as `{"static_ignore": {"c6": [[[x, y], ...]]}}`.

Outputs (`<run>/result/`):

| File | Content |
|---|---|
| `final_mapping.json` | per joint: `rad_per_tick`, `offset_rad`, `usable_ticks`, status, diagnostics |
| `final_registration.json` | `T_cam_palm` per camera (palm = MuJoCo body `right_palm`), intrinsics, tag corners |
| `summary.json`, `report.txt` | errors overall, per view, per joint, held-out poses |
| `compare_prior.json` | change against the previous mapping |

## Things that went wrong on the way

- A light wooden board under the hand made segmentation impossible; the dark aluminium table works.
- The wrist tag was re-stuck rotated by 180 degrees, so the initial guess now searches the tag rotation.
- White servo labels behind the thumb pulled the model thumb; they are what `scene.json` ignore polygons are for.
- A 20 px window let the thumb settle on the wrong edge; the wide first pass fixed it.
- Forked worker processes that inherit an OpenGL context deadlock; workers and video chunks are spawned instead.

## Limits

- Unloaded hand only. Under load the tendons stretch and the joint lags its encoder.
- One straight line per joint, valid inside `usable_ticks`; hysteresis is within 1.8 degrees.
- Camera poses are valid only until a camera or the hand base moves.
