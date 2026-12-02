"""Export everything the real-hand runtime (deploy/) needs from a cube checkpoint, without torch on the lab PC.

  python scripts/export_deploy.py --checkpoint runs/cube-p6/final-0640.pt --out deploy/assets
Writes policy.npz (observation normaliser + MLP weights), deploy_constants.json (joint ranges, rest pose,
palm frame, cube home, the settled start pose statistics used for the camera calibration) and checks the
numpy forward pass against the torch actor.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from orca_rl.env import quat_angle, quat_conj, quat_mul  # noqa: E402
from orca_rl.ppo import Agent  # noqa: E402
from train import make_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.cuda.set_stream(torch.cuda.Stream())   # warp graph capture needs a non-default stream
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.checkpoint, map_location='cuda', weights_only=False)
    cfg = ck['config']
    agent = Agent(cfg['actor_dim'], cfg['critic_dim'], cfg['action_dim'], cfg['args'].get('init_logstd', -1.0),
                  cfg['args'].get('max_logstd', .5)).cuda()
    agent.load_state_dict(ck['agent']); agent.eval()

    # ---- policy weights ----
    lin = [m for m in agent.actor if isinstance(m, torch.nn.Linear)]
    acts = {type(m).__name__ for m in agent.actor if not isinstance(m, torch.nn.Linear)}
    assert acts == {'ELU'}, acts
    arrays = dict(norm_mean=agent.actor_norm.mean.cpu().numpy(), norm_var=agent.actor_norm.var.cpu().numpy(),
                  norm_clip=np.array(agent.actor_norm.clip, dtype=np.float64), n_layers=np.array(len(lin)))
    for i, m in enumerate(lin):
        arrays[f'W{i}'] = m.weight.detach().cpu().numpy(); arrays[f'b{i}'] = m.bias.detach().cpu().numpy()
    np.savez(out / 'policy.npz', **arrays)

    # numpy forward == torch forward
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'deploy'))
    from cube_deploy.core import Policy
    pol = Policy(out / 'policy.npz')
    x = torch.randn(4096, cfg['actor_dim'], device='cuda') * 3
    with torch.no_grad():
        ref = agent.act_deterministic(x).clamp(-1, 1).cpu().numpy()
    got = np.stack([pol(r) for r in x.cpu().numpy()[:256]])
    err = float(np.abs(got - ref[:256]).max())
    print('numpy vs torch max abs diff', err)
    assert err < 1e-4, err

    # ---- settled start statistics (the pose the cube rests in at the cupped rest pose) ----
    ns = argparse.Namespace(**cfg['args'])
    stats = {}
    for r in (0.0, 1.0):
        ns.worlds, ns.randomize, ns.seed, ns.stage = 512, r, 41000, 'prim'
        env, tc, hp = make_env(ns)
        c = env.cache
        e = env.e
        e.set_state(torch.arange(e.n, device='cuda')[:min(e.n, c['qpos'].shape[0])],
                    c['qpos'][:e.n], c['qvel'][:e.n], c['target'][:e.n])
        pos, quat = e.object_pose()
        k = min(e.n, c['qpos'].shape[0])
        pos, quat = pos[:k], quat[:k]
        snap = env._snap_aligned(quat)
        dev = quat_angle(quat_mul(quat, quat_conj(snap)))
        # tilt = angle between the cube axis closest to world up and world up
        R = torch.stack([1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2), 2 * (quat[:, 1] * quat[:, 2] - quat[:, 0] * quat[:, 3]),
                         2 * (quat[:, 1] * quat[:, 3] + quat[:, 0] * quat[:, 2]),
                         2 * (quat[:, 1] * quat[:, 2] + quat[:, 0] * quat[:, 3]), 1 - 2 * (quat[:, 1] ** 2 + quat[:, 3] ** 2),
                         2 * (quat[:, 2] * quat[:, 3] - quat[:, 0] * quat[:, 1]),
                         2 * (quat[:, 1] * quat[:, 3] - quat[:, 0] * quat[:, 2]), 2 * (quat[:, 2] * quat[:, 3] + quat[:, 0] * quat[:, 1]),
                         1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)], -1).view(-1, 3, 3)
        tilt = torch.rad2deg(torch.acos(R[:, 2, :].abs().max(-1).values.clamp(max=1)))
        tgt_vs_rest = float((c['target'][:k] - e.rest).abs().max())
        stats[f'randomize_{r:g}'] = dict(
            n=k, pos_mean=pos.mean(0).tolist(), pos_std=pos.std(0).tolist(),
            quat_mean=torch.nn.functional.normalize((quat * torch.sign((quat @ quat[0]))[:, None]).mean(0), dim=0).tolist(),
            snapped_quat=snap[0].tolist(), snapped_all_same=bool(((snap @ snap[0]).abs() > .999).all()),
            dev_from_aligned_deg_mean=float(torch.rad2deg(dev).mean()), dev_from_aligned_deg_p90=float(torch.rad2deg(dev).quantile(.9)),
            tilt_deg_mean=float(tilt.mean()), tilt_deg_p90=float(tilt.quantile(.9)), cache_target_minus_rest_max=tgt_vs_rest)
        print(r, json.dumps(stats[f'randomize_{r:g}']))
        home = env.home.tolist(); lo = e.lo.tolist(); hi = e.hi.tolist(); rest = e.rest.tolist()
        del env
        torch.cuda.empty_cache()

    const_path = out / 'deploy_constants.json'
    const = json.loads(const_path.read_text()) if const_path.exists() else {}
    const.update(
        checkpoint=str(a.checkpoint), update=ck['update'], training_steps=ck['steps'],
        control_hz=cfg['policy_hz'], history=tc.history, action_mode=tc.action_mode, action_ema=tc.action_ema,
        success_tol_rad=tc.success_tol, hold_steps=tc.hold_steps, cube_size_m=tc.env.scene.cube_size,
        home_m=home, lower=lo, upper=hi, rest=rest, joints=list(hp.joints),
        drop_rule=dict(below_palm_top_m=.02, horizontal_from_home_m=.09), palm_top_z=float(e.info.palm_top),
        tracker_sim=dict(delay_steps=list(tc.vis_delay_steps), pos_noise_m=tc.vis_pos_noise, rot_noise_rad=tc.vis_rot_noise,
                         dropout=tc.vis_dropout),
        real2sim_package=hp.source, settled_start=stats,
        world_frame='palm-up training frame: +x toward fingertips, +z up (palm normal), thumb on -y',
        cube_frame='+x = tag ID0 face, +y = ID2, +z = ID4 (site/cube/files/cube_55mm.json)')
    const_path.write_text(json.dumps(const, indent=1))
    print('wrote', out / 'policy.npz', const_path)


if __name__ == '__main__':
    main()
