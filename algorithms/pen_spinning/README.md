**English** · [中文](README.zh-CN.md)

# Pen spinning: what was tried, and why it did not reach the real hand

Pen spinning was the original goal of this project. Two serious attempts got partial results in simulation and none on
the real hand. This page records what was done and what each attempt taught; the lessons decided how the rest of the
repository was built.

| Simulation, Oct 2026: PPO turning a pen 30° palm-up | Nov 2026: searched finger motion vs. holding still, from a real support pose |
|---|---|
| ![sim](../../docs/media/pen_sim_ppo.jpg) | ![tilt](../../docs/media/pen_tilt_replay.gif) |

## Attempt 1: curriculum PPO in simulation (Oct 2026)

Palm-up official ORCA v1 model, a capsule pen, Stable-Baselines3 PPO with a goal axis to turn to, evaluated on
held-out seeds with a fixed acceptance rule (80 % success, at most 10 % drops, 100 episodes).

| Goal angle | Success | Drops |
|---|---:|---:|
| 15° | 87 % | 0 % |
| 30° | 81 % | 0 % |
| 35° | 70 % | 0 % |
| 45° | 34-51 % | 0 % |

What moved the needle at 30°: adding the controller's own filtered joint velocities to the observation. At a joint
limit, four identical position targets could hide very different controller states, and the policy could not tell
them apart. What did not help beyond 35°: smaller curriculum steps, explicit goal-error features, action
regularisation, broader checkpoint selection. A later physics audit also found the wrist held 0.15 rad away from
neutral in that model version, so none of these policies could be deployed as they were.

## Attempt 2: a real pen bench, search + residual PPO (Nov 2026)

A 238 mm printed pen with AprilTags on both ends, two cameras, and five natural ways of resting it in the hand,
recorded on the real hand and replayed in simulation.

- **Contact model.** The real pen moved at most 0.83 mm while resting; in simulation one pose slid 27 mm and turned
  53°. Two of five poses passed a 5 mm / 5° check.
- **Sensing.** A usable pen pose came at 1.7-2.2 Hz with 150-170 ms latency, with one-second gaps at the 95th
  percentile. Too slow for a fast object.
- **Joint coverage.** Public pen-spinning demonstrations retargeted to the ORCA hand: 0 of 1694 poses fit inside the
  joint ranges measured at the time (the worst joints missed by 55-73°).
- **Policy.** A cross-entropy search over two finger poses, followed by residual PPO (247 inputs, 16 outputs, 4 Hz).
  In nominal physics 39 of 40 runs turned the pen at least 3° (median 5.2°); with randomised dynamics 24 of 40; with
  realistic camera delays and dropouts 3 of 40. PPO added -0.026° on average over replaying the searched motion: the
  search did the work. No run completed a 90° regrasp.

## What this changed

1. **Measure the actuators before modelling them** -> [`tools/bench`](../../tools/bench): dead time, acceleration cap,
   bandwidth; the simulated servo now reproduces the real tracking gain within 0.04.
2. **Measure the joint mapping over the full travel, not a few degrees** -> [`real2sim_alignment`](../real2sim_alignment).
3. **Check contact and sensing before any reinforcement learning** -> the cube task was chosen because a 55 mm cube
   with 40 mm tags is tracked by two cameras at 15-30 fps in almost every frame
   ([`cube_reorientation`](../cube_reorientation)).
4. **Reinforcement learning helps once a feasible motion exists, not before.**

The code of these experiments is not maintained in this repository.
