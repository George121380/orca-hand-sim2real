# Training configurations after the first real-hand tests

Each file is the `--set` override passed to `scripts/train.py`. Every run starts from the previous run's checkpoint,
so the chain below is the recipe for the policy in [`exports/cube55-p16`](../exports/cube55-p16).

| Run | Starts from | Updates | What changed | Why |
|---|---|---:|---|---|
| p6 | (released policy, [`exports/cube55-prim-final`](../exports/cube55-prim-final)) | | | |
| `p08_palm_soft` | p6 | 2000 | palm collision as a convex decomposition, joint stiffness 0.3-8 N m/rad, encoder on the servo side | the palm hull filled the cup; tendons stretch under load |
| `p09_soft` | p8 @ 2000 | 10000 | stiffness 0.1-1, silicone skin pads vs PLA bones get separate friction, biased cube vision | real replay matched soft joints |
| `p15_notoss` | p9 @ 10000 | 1000 used | penalty when the cube rises more than 13 mm above its rest height (`w_lift`) or spins faster than 4 rad/s (`w_obj_angvel`); joint targets limited to 0.15 rad per step (`max_step`); settle pauses, wrist wall, measured gravity tilt, servo stall, consistent mapping error | simulated policies flipped the cube by tossing it, which the real hand cannot repeat |
| `p16_anyface` | p15 @ 1000 | 2000 used | episodes start from all 24 cube orientations (`start_any_face`) | p15 froze on orientations it had rarely seen |
| `p17_center` | p16 @ 2000 | 1000-1500 | extra cost beyond 25 mm from the palm centre, start offsets up to 35 mm | the cube drifts toward the fingertips on the real hand; not better on hardware yet |

```bash
python scripts/palm_decomp.py      # once: convex parts of the palm collision mesh -> assets/palm_decomp (needs coacd)

train() { python scripts/train.py --task cube --stage prim --params params/hand_20261130 --worlds 4096 --entropy 0 \
          --init-logstd -1.0 --max-logstd -0.7 --set "$(cat configs/$1.json)" "${@:2}"; }
train p08_palm_soft --init exports/cube55-prim-final/checkpoint.pt --reset-logstd -2.0 --lr 1.3e-4 --updates 2000 --seed 31 --out runs/p8
train p09_soft      --init runs/p8/checkpoint-002000.pt --reset-logstd -2.0 --lr 1.3e-4 --updates 10000 --seed 41 --out runs/p9
train p15_notoss    --init runs/p9/checkpoint-010000.pt --lr 1e-4 --updates 1000 --seed 111 --out runs/p15
train p16_anyface   --init runs/p15/checkpoint-001000.pt --lr 1e-4 --updates 2000 --seed 121 --out runs/p16
```

Notes:

- `p08_palm_soft` was trained with the 2026-12-01 afternoon joint limits (`joint_mapping_20261201.json`, not shipped).
  Use `deploy/assets/joint_mapping_20261201b.json`, as every later run does.
- p15 and p16 were trained for longer (4000 and 3000 updates); the checkpoints above are the ones that did best on the
  real hand. p15 @ 2000 was clearly worse on hardware (1 goal in 3 runs) although it was as good in simulation.
- The training code reads the reward and reset options from `orca_rl/tasks/cube.py` (`CubeConfig`) and the physics
  options from `orca_rl/env.py` / `orca_rl/scene.py`; every key above is documented next to its default there.
