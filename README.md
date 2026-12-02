**English** · [中文](README.zh-CN.md)

# ORCA Hand, Feetech edition

The [ORCA Hand](https://www.orcahand.com) v1, a 17-DoF tendon-driven robot hand, rebuilt around 17 low-cost Feetech
STS3215 serial-bus servos — plus the tools to measure the hand, line it up with its official MuJoCo model, and the
learning experiments run on it.

<p align="center">
  <img src="docs/media/cube_hero.webp" width="100%" alt="The real hand turning a cube to random target orientations">
</p>

**x1**

*The real hand turning a 55 mm cube to random target orientations, in real time: goals 4 to 8 of a run that reached
8 in a row in 65 s. The policy was trained only in simulation. Coloured faces: the cube pose tracked from its tags in
each camera; top right: the current goal, which flies onto the cube when it is reached.
[Another full run](docs/media/cube_real_p16_8goals.mp4) (8 goals in 90 s) · [how it was done](algorithms/cube_reorientation).*

## What is here

| | | Real hand | Simulation |
|---|---|---|---|
| [**Hardware**](hardware) | bill of materials (~CNY 2,230), 9 printed parts for the STS3215 build, servo map, build notes | built and in use | |
| [**Servo tools**](tools) | own STS3215 driver and CLI (345 Hz sync read), bench characterisation of all 16 finger servos | measured | |
| [**Real-to-sim alignment**](algorithms/real2sim_alignment) | ticks -> joint angle for 16 joints and both camera poses, from photos only | 1.4 px (~0.4 mm) outline error | |
| [**Cube reorientation**](algorithms/cube_reorientation) | GPU PPO with a measured servo model, primitives chained by a planner | 8 random goals in a row within 90 s; 3.6 goals/min | 20.9 goals/min, 0.6 % drops |
| [**Teleoperation & gestures**](algorithms/teleop_and_gestures) | webcam -> MediaPipe -> ORCA retargeting; PPO gesture tracking | not tested | 19 FPS live; 100 % gesture success |
| [**Pen spinning**](algorithms/pen_spinning) | two attempts and what they taught | not reached | 30° turn at 81 % |

## Highlights

**Calibration from photos, no markers on the fingers.** Each servo walks its travel while two cameras record; the
unmodified official model is rendered over the photos and a bundle adjustment solves for 16 joint lines and both camera
poses at once (analytic Jacobians, Huber loss, 14 worker processes, about 14 minutes). Held-out random poses are fitted
as well as the calibration poses, and the same run tells whether the hand itself changed since the last calibration.

![Real hand with the simulated model drawn on top](docs/media/align_random.gif)

*Random poses that were not used for calibration. Coloured lines: the official MuJoCo model, posed from the servo
readings through the calibrated joint mapping.*

**A servo model measured, not guessed.** 80 ms dead time, a firmware acceleration cap of 5000 ticks/s², 1900 ticks/s
top speed, 0.78 amplitude at 2 Hz. A delay plus rate limits reproduces the real tracking within 0.04 in amplitude;
the cube policy is trained against it.

![Servo step response](docs/media/actuator_step.png)

**Closing the sim-to-real gap, one cause at a time.** The first real tests completed 3 primitives in about 13 runs.
Replaying real commands in simulation and comparing frame by frame found the causes: a silicone pad that had come off
the thumb tip, simulated policies that flipped the cube by tossing it (which the real hand cannot repeat), and starting
orientations the policy had rarely seen. After fixing those, the hand reaches 8 random goals in a row within 90 s and
3.6 goals per minute on average, against 20.9 in simulation. The cube folder lists what helped, what did not, and the
remaining failure: the cube slowly drifts toward the fingertips.

| Simulation | Real hand (8 goals in 65 s, 4x speed) |
|---|---|
| ![cube in simulation](docs/media/cube_sim.gif) | ![cube on the real hand](docs/media/cube_real_8in65.gif) |

## Repository layout

```
hardware/                       BOM, printed parts (STL), servo map, register snapshot
tools/
  sts3215/                      servo bus driver + `orca-servo` CLI
  bench/                        actuator bench, analysis, recorded data of all 16 joints
algorithms/
  real2sim_alignment/           `hand_align`: capture, silhouette bundle adjustment, report
  cube_reorientation/           `orca_rl` training, exported policy, real-hand runtime, printable cube
  teleop_and_gestures/          `orca_feetech`: simulation, RGB teleoperation, PPO gestures
  pen_spinning/                 write-up of the pen experiments
scripts/bootstrap.py            fetches the pinned ORCA upstream (models, retargeter) into .upstream/
docs/media/                     figures and clips used in the READMEs
tests/                          unit tests that run without hardware or GPU
```

## Getting started

```bash
git clone https://github.com/George121380/orca-hand-sim2real.git
cd orca-hand-sim2real
python scripts/bootstrap.py                  # official ORCA model and tools at pinned commits

pip install -e tools/sts3215                 # talk to the servos
orca-servo scan

pip install pytest numpy opencv-python-headless pyserial
pytest                                       # 41 tests, no hardware needed
```

Each folder under `algorithms/` has its own README with its requirements and commands. Tested on Ubuntu 22.04 (bench
PC, RTX 4090 for training) and macOS (simulation, teleoperation).

## Acknowledgements

The hand design, the MuJoCo model and the retargeter come from the [ORCA Hand project](https://www.orcahand.com)
([orcahand on GitHub](https://github.com/orcahand)). Built with [MuJoCo](https://mujoco.org),
[MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), [MediaPipe](https://developers.google.com/mediapipe)
and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

## License

Code: [MIT](LICENSE). Hardware files in [`hardware/`](hardware): [CC BY-NC-SA 4.0](hardware/LICENSE), as a derivative
of the ORCA Hand design.
