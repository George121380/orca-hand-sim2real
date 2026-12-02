**English** · [中文](README.zh-CN.md)

# In-hand cube reorientation

Palm-up, the hand turns a 55 mm cube with an AprilTag on every face until a requested face is on top. The policy is
trained in simulation against a servo model fitted to bench measurements and the joint mapping from
[real-to-sim alignment](../real2sim_alignment), then run on the real hand with two cameras tracking the cube.

| Simulation (policy + planner, goal cube on the left) | First real-hand test (roll toward the wrist, 6.7 s) |
|---|---|
| ![sim](../../docs/media/cube_sim.gif) | ![real](../../docs/media/cube_real.gif) |

## Approach

- **GPU simulation.** MuJoCo Warp, 4096 parallel hands (about 120 k steps/s on one RTX 4090), official ORCA v1 palm-up
  scene with joint ranges from the measured mapping.
- **Servo model, measured not guessed** ([`orca_rl/servo.py`](orca_rl/servo.py)): 45 ms dead time, the firmware's
  5000 ticks/s² acceleration cap and 1900 ticks/s speed limit, deadband and backlash, all from
  [`tools/bench`](../../tools/bench). Replaying the recorded bench commands in simulation reproduces the real tracking
  gain at 1 / 2 / 3 Hz to within 0.04 ([`scripts/servo_check.py`](scripts/servo_check.py)).
- **Asymmetric PPO** ([`orca_rl/ppo.py`](orca_rl/ppo.py)). The actor sees only what the real system has: joint
  readings, its previous targets, and a cube pose from a simulated tag tracker (delay, noise, dropouts). The critic also
  sees the true object state. Actions are absolute joint targets, smoothed.
- **Primitives + planner.** Training directly on all 24 orientations stalled: lifting the cube toward the fingertips is
  close to impossible palm-up. The policy instead learns three primitives (roll 90° toward the wrist, turn ±90° about
  the vertical), and a breadth-first search chains them to reach any of the 24 orientations
  ([`scripts/eval_planner.py`](scripts/eval_planner.py)).
- **Domain randomisation** over everything not measured: servo stiffness and torque limit, damping, friction, cube mass,
  encoder offset and scale per joint, servo delay.

## Results in simulation

60 s episodes with random goals, held-out seeds, 2048 hands, final policy
([`exports/cube55-prim-final`](exports/cube55-prim-final)):

| Condition | Goals per minute | Median time per goal | Cube dropped |
|---|---:|---:|---:|
| Standard randomisation | **20.9** | 2.9 s | 0.6 % |
| Nominal physics, no randomisation | 22.1 | 2.8 s | 0.05 % |
| Torque limit 1.0 N m | 20.8 | 2.9 s | 2.2 % |
| Uneven per-joint torque, as set on the real servos (0.3 N m peak) | 18.2 | 3.1 s | 4.0 % |

Each primitive succeeds about 98 % of the time. Raw numbers: [`results/`](results).

The policy turned out to be most sensitive to **uneven torque between joints** (the real servos had RAM torque limits
of 200, 300 or 500 depending on the joint). The earlier policy dropped to 12.2 goals/min there; fine-tuning with a
random per-joint torque spread brought it to 18.2.

One open problem: with all other parameters nominal, a torque limit of exactly 0.60-0.65 N m makes the cube drop in
17-39 % of episodes, while 0.55 and 1.0 N m give almost no drops. Randomising the other parameters hides it.
It is not understood yet ([`results/force_anomaly`](results/force_anomaly)).

## On the real hand

The full loop runs: two RealSense cameras track the cube (the two estimates agree within 2-3 mm), the numpy policy and
planner run at 20 Hz, the servo model predicts the real joint angles within 1-4 degrees, and the safety stops work.
Task success does not transfer yet: **3 completed primitives in about 13 started runs** (the roll toward the wrist works;
the ±90° turns stall at 30-45°), against about 19 goals per minute in simulation under matching settings.

What we believe causes the gap, in order:

1. MuJoCo collides with the convex hull of the palm mesh, which fills the palm's cup by up to 1 cm. The cube sits higher
   in simulation than on the real hand.
2. Tendons stretch: under load a finger is pushed back while its encoder still reads "in position", so the policy's
   observation is wrong exactly when force matters.

A follow-up policy with a convex decomposition of the palm and softer joints ([`scripts/palm_decomp.py`](scripts/palm_decomp.py))
reaches 15.4 goals/min in the changed simulation but has not shown a hardware improvement yet.

## Layout

| Path | Content |
|---|---|
| `orca_rl/` | environment (`env.py`), scene builder, servo model, hand parameters, PPO, cube task |
| `scripts/` | `train.py`, `evaluate.py`, `eval_planner.py`, exports, servo replay, stress sweeps, occlusion study |
| `params/hand_20261130/` | joint mapping and servo response the released policy was trained with |
| `exports/cube55-prim-final/` | TorchScript actor + interface description + training checkpoint |
| `deploy/` | real-hand runtime: numpy policy, planner, two-camera tag tracker, calibration, sticker checker ([README](deploy/README.md)) |
| `print/` | 55 mm cube model and the tag sticker generator |

## Running it

```bash
python ../../scripts/bootstrap.py                    # official ORCA model -> .upstream/
pip install -r requirements-train.txt                # torch, mujoco, mujoco-warp (CUDA GPU)

# evaluate the released policy (60 s episodes, random goals)
python scripts/eval_planner.py --checkpoint exports/cube55-prim-final/checkpoint.pt --seconds 60 --video 1

# train: one 90-degree turn first, then the three primitives
python scripts/train.py --stage yaw90 --worlds 4096 --updates 2000 --entropy 0 --init-logstd -1.2 --max-logstd -0.7 \
    --set '{"action_mode":"abs"}' --out runs/yaw90
python scripts/train.py --stage prim --init runs/yaw90/latest.pt --reset-logstd -1.2 --worlds 4096 --updates 20000 \
    --entropy 0 --max-logstd -0.7 --set '{"action_mode":"abs"}' --out runs/prim
```
