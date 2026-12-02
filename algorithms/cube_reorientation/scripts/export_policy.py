"""Export a cube policy for deployment: TorchScript actor (observation normalisation included) + interface spec.

  python scripts/export_policy.py --checkpoint runs/cube-p2/latest.pt --out exports/cube55-prim-v1
Writes actor.pt (input: actor observation vector, output: action in [-1, 1] after clamp) and
interface.json describing exactly how to build the observation and apply the action on the real hand.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orca_rl import params as P  # noqa: E402
from orca_rl.ppo import Agent  # noqa: E402
from orca_rl.scene import PALM_CENTER, rest_pose  # noqa: E402


class Deployable(nn.Module):
    def __init__(self, agent):
        super().__init__()
        self.norm, self.actor = agent.actor_norm, agent.actor

    def forward(self, obs):
        return self.actor(self.norm(obs)).clamp(-1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    cfg = ck['config']
    tc = cfg['task_config']
    agent = Agent(cfg['actor_dim'], cfg['critic_dim'], cfg['action_dim'], cfg['args'].get('init_logstd', -1.0),
                  cfg['args'].get('max_logstd', 0.5))
    agent.load_state_dict(ck['agent']); agent.eval()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = torch.jit.trace(Deployable(agent), torch.zeros(1, cfg['actor_dim']))
    model.save(str(out / 'actor.pt'))
    hp = cfg['params']
    J = len(hp['joints'])
    lo, hi = np.array(hp['lower']), np.array(hp['upper'])
    size = tc['env']['scene']['cube_size']
    spec = dict(
        schema='orca-rl.cube-prim.v1',
        checkpoint=str(a.checkpoint), update=ck['update'], training_steps=ck['steps'],
        actor_sha256=hashlib.sha256((out / 'actor.pt').read_bytes()).hexdigest(),
        real2sim_package=hp['source'],
        control_hz=cfg['policy_hz'],
        joints=hp['joints'], joint_order_note='16 finger joints, wrist locked at its ref angle (-0.15 rad); MuJoCo qpos radians of orcahand_description v1',
        joint_lower_rad=lo.tolist(), joint_upper_rad=hi.tolist(),
        rest_pose_rad=rest_pose('cupped').tolist(),
        action=dict(mode=tc['action_mode'], ema=tc['action_ema'],
                    rule='desired = rest + a * 0.5 * (upper - lower); target <- target + ema * (desired - target); '
                         'clip to [lower, upper]; send target (converted to ticks with joint_mapping/convert.py rad_to_ticks) every control step'),
        observation=dict(
            history=tc['history'], layout='concatenation of the last `history` frames, newest first',
            frame=[
                dict(name='joint_pos', size=J, rule='2*(q - lower)/(upper - lower) - 1, q = encoder ticks -> rad via joint_mapping'),
                dict(name='joint_target', size=J, rule='same normalisation applied to the target sent last step'),
                dict(name='last_action', size=J, rule='policy output of the previous step'),
                dict(name='cube_pos', size=3, rule='(p - palm_home) * 20, p = tag-tracker cube centre in the palm-up model world frame (metres)'),
                dict(name='cube_rot6', size=6, rule='first two columns of the cube rotation matrix (world frame), column-major [c0, c1]'),
                dict(name='tracker_age', size=1, rule='min(steps since last fresh tag pose / 5, 2)'),
                dict(name='goal_rot6', size=6, rule='goal orientation, same 6D format'),
                dict(name='goal_rel_rot6', size=6, rule='6D of R_goal * R_cube^T'),
            ],
            palm_home_m=[float(PALM_CENTER[0]), float(PALM_CENTER[1]), 0.1564 + size / 2 + .002],
            world_frame='palm-up model frame of assets/orca_v1/right_cube_orientation.mjcf: +x toward fingertips, +z palm normal (up), thumb on -y',
            quaternion='w, x, y, z (MuJoCo order); R maps cube-body coordinates to the world frame; cube body axes = tag faces (+x ID0, +y ID2, +z ID4)',
            sanitise='replace NaN/inf with 0, then clip every entry to [-50, 50] (as in training); normalisation is inside actor.pt',
            tracker_when_missing='keep the last fresh pose (do not extrapolate) and let tracker_age grow',
        ),
        startup=['hand at the cupped rest pose (target = rest_pose_rad), cube resting near palm_home with a face-aligned orientation',
                 'target = rest_pose_rad, last_action = 0, tracker_age = 0',
                 'history: fill all `history` slots with copies of the first frame'],
        step_order=['1 run actor.pt on the current observation -> a',
                    '2 target <- clip(target + ema * (rest + a * 0.5 * (upper - lower) - target), lower, upper); send it to the servos',
                    '3 wait for the next 50 ms tick; read encoders and the newest tag pose',
                    '4 if the cube has been within success_tol_rad of the subgoal for hold_steps consecutive steps, ask the planner for the next subgoal now',
                    '5 build the new frame (joint_pos, the target just sent, a, cube pose, age, goal) and push it to the front of the history'],
        goals=dict(primitives=['roll toward the wrist: -90 deg about world y', 'yaw +90 deg about world z', 'yaw -90 deg about world z'],
                   success_tol_rad=tc['success_tol'], hold_steps=tc['hold_steps'],
                   planner='scripts/eval_planner.py: BFS over the 24 face-aligned orientations; re-plan from the snapped cube orientation after each reached subgoal'),
        drop_check_sim='episode ends if the cube centre is 2 cm below the palm top or more than 9 cm from palm_home horizontally',
        cube=dict(size_m=size, mass_kg_nominal=tc['env']['scene']['cube_mass'],
                  tags='AprilTag 36h11 IDs 0..5 on +x,-x,+y,-y,+z,-z; corner geometry in site/cube/files/cube_55mm.json'),
        sim_assumptions=dict(servo='45 ms delay (30-70), trapezoid profile from real2sim, kp 8 N m/rad (4-16), '
                                   f'force limit {tc["env"]["scene"]["force_limit"]} N m, randomised log-uniform in {list(tc["env"].get("force_range") or P.UNMEASURED["force_limit_nm"]["range"])}'
                                   + (f', each joint additionally x[{tc["env"]["force_joint_spread"]}, 1]' if tc['env'].get('force_joint_spread', 1.0) < 1 else ''),
                             stress_test_note='in simulation the policy is most sensitive to uneven torque across joints, e.g. the torque_limit_ram '
                                              'ratio 200/300/500 recorded in hardware/servo_registers_dump.json; report the register values used on the real hand',
                             wrist_base='absent in simulation (height above palm not yet measured)',
                             tracker='pose noise 2 mm / 0.05 rad, 1-3 step latency, 15 % dropout'),
    )
    (out / 'interface.json').write_text(json.dumps(spec, indent=1, ensure_ascii=False))
    print(out / 'actor.pt', out / 'interface.json')


if __name__ == '__main__':
    main()
