**English** · [中文](README.zh-CN.md)

# RGB teleoperation and gesture tracking (simulation)

The first software built for this hand, developed before it was assembled: a command-line package (`orca-hand`) that
drives the official ORCA v1 MuJoCo model, follows a human hand from a webcam, and trains a PPO policy to reach gesture
targets. Everything here has been verified in simulation only; the real hand is driven by the tools in
[`tools/sts3215`](../../tools/sts3215).

![Webcam keypoints to the simulated hand](../../docs/media/teleop_pipeline.png)

*Left: MediaPipe keypoints on a MediaPipe test image. Right: the retargeted ORCA v1 hand in MuJoCo.*

## RGB teleoperation

Webcam frame -> MediaPipe 21 hand keypoints -> the official ORCA retargeter (`orca_teleop`) -> joint targets ->
rate and range limits -> simulation (or the hardware backend). A 30-frame scale calibration with the hand open adapts
the retargeter to the user's hand; if the hand is lost or a frame fails to solve, the last command is held.

- Live in the browser (`scripts/webcam_live.py`): camera and simulation side by side at about 19 FPS on a laptop.
- Offline on a 170-frame test sequence: 149 frames with a detected hand, 119 frames turned into targets (the rest are
  hand-lost or calibration frames); 43 ms median processing per frame.
- Known weak spots: thumb direction and pinching.

## PPO gesture tracking

A small PPO policy (Stable-Baselines3) learns to move all 16 finger joints to a target gesture within the joint limits.

| Policy | Episodes | Success (error < 5° held 0.5 s) | Mean joint error |
|---|---:|---:|---:|
| PPO, 3 seeds | 100 each | 100 % | 1.45-1.83° |
| PPO, moving goal | 100 | 100 % | 2.77° |
| Direct position control (reference) | 100 | 100 % | 0.88° |
| Random actions | 100 | 14 % | 12.6° |

Direct position control is better, as it should be for a fully actuated hand; the PPO task is a working end-to-end
training and inference pipeline rather than a better controller. Checkpoint: `artifacts/gesture-v1`.

![Training curves](../../docs/media/gesture_training.png)

## Usage

```bash
python ../../scripts/bootstrap.py               # pinned ORCA upstream snapshots -> .upstream/
uv sync --extra train --extra teleop            # in this folder
orca-hand doctor
orca-hand demo --headless --fast --video --output runs/demo
orca-hand infer --checkpoint artifacts/gesture-v1/policy.zip --video --output runs/infer
orca-hand train --steps 120000 --num-envs 4 --output runs/my-policy
python scripts/webcam_live.py                   # open the printed local URL
```
