**English** · [中文](README.zh-CN.md)

# In-hand cube reorientation

Palm-up, the hand turns a 55 mm cube with an AprilTag on every face until a requested face is on top. The policy is
trained in simulation against a servo model fitted to bench measurements and the joint mapping from
[real-to-sim alignment](../real2sim_alignment), then run on the real hand with two cameras tracking the cube.

| Real hand, policy p16: random goals, goals 4-8 of a run with 8 in a row in 65 s ([another full run](../../docs/media/cube_real_p16_8goals.mp4), 8 goals in 90 s) |
|---|
| <img src="../../docs/media/cube_hero.webp" width="100%" alt="real hand"> |

**x1**

Coloured faces: the cube pose re-estimated from the tags in every frame. Top-right: the goal, seen from the same camera; when a goal is reached it flies onto the cube. Real time.

| Simulation (policy + planner, goal cube on the left) | First real-hand test, 2026-12-01 (roll toward the wrist, 6.7 s) |
|---|---|
| ![sim](../../docs/media/cube_sim.gif) | ![first real test](../../docs/media/cube_real.gif) |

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

**Result (2026-12-02).** With random goals over all 24 orientations, policy p16 reached **8 goals in a row** within
90 s twice, and averaged 3.6 goals per minute over 14 runs (two checkpoints, 56 goals in 15.8 minutes). Most goals need
a roll toward the wrist, so the cube really is flipped, not only turned. With goals restricted to ±90° turns about the
vertical, an older policy reached 13 in 90 s. Every run is listed in
[`results/real_hand_20261202.md`](results/real_hand_20261202.md).

The first real tests (2026-12-01) managed 3 primitives in about 13 runs. What closed the gap, in order of effect:

1. **Hardware: a missing silicone pad.** The thumb-tip pad had come off during the night runs. Replaying the real
   commands in simulation matched the real cube best with that one pad removed and the other skin pads silicone, and
   closed-loop simulation without it dropped from 12.4 to 4.0 goals/min. Re-installing it was the first step.
2. **The simulated policies tossed the cube.** Taken apart frame by frame, a successful simulated roll lifts the cube
   about 17 mm and turns it 40° in the air in 0.2 s. The real hand cannot repeat that: a little too strong and the cube
   flies off, a little too weak and it rocks up 25-30° and falls back, which is exactly what the earlier policies did on
   hardware. p15 is penalised when the cube rises more than 13 mm above its resting height or spins faster than
   4 rad/s, and its joint targets move at most 0.15 rad per step, as on the hand. The time the cube spends lifted
   halved in simulation, and the first real run reached 4 goals in 60 s.
3. **Unseen starting orientations.** Training episodes always started with the same face up, so other orientations
   only appeared after successful rolls. p15 froze for 85 s when a run started with ID2 up. p16 starts episodes from
   all 24 orientations.
4. **Runtime details** ([`deploy/`](deploy)): joint targets capped at 0.15 rad per step (some steps had moved 0.4-0.5
   rad); re-plan when the cube ends up more than 120° from the current sub-goal, even if it lies tilted on a finger;
   back to the cupped rest pose before the servos are released, so the cube stays for the next run; the cube is slid
   back to the palm centre between runs if it is within 65 mm.

What did not help on hardware: training with low PLA friction everywhere (11 goals/min in that simulation, 0 on the
hand), harder randomisation (weaker joints, less force), and holding the wrist tilted toward the wrist (the roll got
easier but the turns pushed the cube off sideways). A version with an extra cost for leaving the palm centre (p17) keeps
the cube more centred in simulation but was not better in four real runs.

Open problems:

- **Drift toward the fingertips.** In every p16 run that ended early, the cube first left the palm centre toward the
  fingertips (37-54 mm along x) and then fell off there.
- **Face-dependent rolls.** Rolls starting with ID5 up succeeded 13 of 36 times, other faces 50-78 %. The simulation
  shows no such difference; the printed cube itself may not be symmetric (the face printed on the bed, for example).

Measured along the way: the wrist servo (id 17) responds with 56-77 ms dead time and reaches 90 % of an 8.8° step in
0.25 s (tracking gain 0.97 / 0.95 / 0.64 at 0.5 / 1 / 2 Hz); one servo tick turns the palm by 0.0485° about the
wrist axis ([`deploy/tools/wrist_response.py`](deploy/tools/wrist_response.py),
[`deploy/tools/wrist_calib.py`](deploy/tools/wrist_calib.py)). The runtime can hold the wrist tilted and rotates the
tracked cube pose into the palm frame (`--wrist-tilt-deg`).

## Layout

| Path | Content |
|---|---|
| `orca_rl/` | environment (`env.py`), scene builder, servo model, hand parameters, PPO, cube task |
| `scripts/` | `train.py`, `evaluate.py`, `eval_planner.py`, exports, servo replay, stress sweeps, occlusion study |
| `params/hand_20261130/` | joint mapping and servo response the policies were trained with |
| `configs/` | training overrides for the runs after the first real tests, and the chain that produced p16 ([README](configs/README.md)) |
| `exports/cube55-p16/` | **best real-hand policy**: TorchScript actor, numpy policy for the runtime, interface description, checkpoint |
| `exports/cube55-prim-final/` | the first released policy (p6): TorchScript actor + interface description + training checkpoint |
| `results/` | simulation evaluations and the real-hand run table ([2026-12-02](results/real_hand_20261202.md)) |
| `deploy/` | real-hand runtime: numpy policy, planner, two-camera tag tracker, calibration, sticker checker, trial loop, overlay videos ([README](deploy/README.md)) |
| `deploy/tests/` | offline tests, plus the sim-vs-real tools: `replay_sysid.py` (replay real commands in simulation), `replay_attempts.py` (simulate from real start states), `drop_precursors.py` (closed-loop simulation with the runtime controller) |
| `print/` | 55 mm cube model and the tag sticker generator |

## Running it

```bash
python ../../scripts/bootstrap.py                    # official ORCA model -> .upstream/
pip install -r requirements-train.txt                # torch, mujoco, mujoco-warp (CUDA GPU)

# evaluate the released policy (60 s episodes, random goals)
python scripts/eval_planner.py --checkpoint exports/cube55-prim-final/checkpoint.pt --seconds 60 --video 1

# the p16 policy in closed-loop simulation with the real-hand controller (cube starts in any orientation)
python scripts/palm_decomp.py                        # once, needs coacd
python deploy/tests/drop_precursors.py --policy exports/cube55-p16/policy.npz --checkpoint exports/cube55-p16/checkpoint.pt \
    --worlds 96 --seconds 45 --replan 10 --max-step 0.15 \
    --set '{"env.kp_range":[0.15,0.5],"env.scene.wrist_wall":true,"env.scene.gravity_up":[0.04,0.011,0.999],"start_any_face":true}'

# real hand (from deploy/): three 90 s runs of random goals, recorded, with overlay videos
cd deploy && tools/loop.sh 3 90 --policy assets/policy_p16.npz --max-step 0.15

# train from scratch: one 90-degree turn first, then the three primitives (the chain after that: configs/README.md)
python scripts/train.py --stage yaw90 --worlds 4096 --updates 2000 --entropy 0 --init-logstd -1.2 --max-logstd -0.7 \
    --set '{"action_mode":"abs"}' --out runs/yaw90
python scripts/train.py --stage prim --init runs/yaw90/latest.pt --reset-logstd -1.2 --worlds 4096 --updates 20000 \
    --entropy 0 --max-logstd -0.7 --set '{"action_mode":"abs"}' --out runs/prim
```
