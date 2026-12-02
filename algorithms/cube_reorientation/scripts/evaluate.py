"""Evaluate a cube checkpoint on held-out seeds (deterministic actions) and render videos.

Each world plays exactly one episode (its first); metrics are over those episodes, so short
(dropped) episodes are not over-counted.
  python scripts/evaluate.py --checkpoint runs/x/latest.pt --worlds 1024 --randomize 1.0 --video 4
Writes eval_<tag>.json (+ videos) next to the checkpoint unless --out is given.
"""
import argparse
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orca_rl.ppo import Agent  # noqa: E402


def render(xml, frames, goals, dt, path, size=.055):
    """Replay recorded qpos in CPU MuJoCo with a translucent goal cube beside the hand."""
    import os
    os.environ.setdefault('MUJOCO_GL', 'egl')
    import imageio.v2 as iio
    import imageio_ffmpeg
    import mujoco
    root = ET.fromstring(xml)
    world = root.find('worldbody')
    h = size / 2
    g = ET.SubElement(world, 'body', name='goal', mocap='true', pos='.15 -.085 .215')
    ET.SubElement(g, 'geom', type='box', size=f'{h} {h} {h}', rgba='.96 .78 .35 .45', contype='0', conaffinity='0')
    for axis, color in ((0, '.85 .15 .1 .8'), (1, '.15 .7 .3 .8'), (2, '.15 .4 .9 .8')):
        p = np.zeros(3); p[axis] = h + .0003
        s = np.full(3, h * .8); s[axis] = .0003
        ET.SubElement(g, 'geom', type='box', pos=' '.join(map(str, p)), size=' '.join(map(str, s)), rgba=color,
                      contype='0', conaffinity='0')
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, 544, 720)
    cam = mujoco.MjvCamera(); cam.lookat[:] = [.155, -.01, .195]; cam.distance = .40; cam.azimuth = 195; cam.elevation = -48
    tmp = str(path) + '.tmp.mp4'
    w = iio.get_writer(tmp, fps=int(round(1 / dt)), codec='libx264', pixelformat='yuv420p', quality=7, macro_block_size=8)
    for q, gq in zip(frames, goals):
        d.qpos[:] = q
        d.mocap_quat[0] = gq
        mujoco.mj_forward(m, d)
        r.update_scene(d, cam)
        w.append_data(r.render())
    w.close()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-i', tmp, '-c', 'copy',
                    '-movflags', '+faststart', str(path)], check=True)
    Path(tmp).unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--worlds', type=int, default=1024)
    ap.add_argument('--randomize', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=20000)
    ap.add_argument('--stage', default=None, help='override goal stage (default: as trained)')
    ap.add_argument('--params', default=None, help='override real2sim package')
    ap.add_argument('--video', type=int, default=0, help='number of worlds to render')
    ap.add_argument('--video-steps', type=int, default=400)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    torch.cuda.set_stream(torch.cuda.Stream())
    ck = torch.load(a.checkpoint, map_location='cuda', weights_only=False)
    targs = ck['config']['args']
    from train import make_env
    ns = argparse.Namespace(**targs)
    ns.worlds, ns.randomize, ns.seed = a.worlds, a.randomize, a.seed
    if a.stage:
        ns.stage = a.stage
    if a.params:
        ns.params = a.params
    env, cfg, hp = make_env(ns)
    agent = Agent(env.actor_dim, env.critic_dim, env.action_dim, targs.get('init_logstd', -1.0), targs.get('max_logstd', 0.5)).cuda()
    agent.load_state_dict(ck['agent']); agent.eval()
    n = env.n
    first_done = torch.zeros(n, dtype=torch.bool, device='cuda')
    res_succ = torch.zeros(n, device='cuda'); res_len = torch.zeros(n, device='cuda'); res_drop = torch.zeros(n, device='cuda')
    goal_times = []
    since_goal = torch.zeros(n, device='cuda')
    V = min(a.video, n)
    frames = [[] for _ in range(V)]; goals = [[] for _ in range(V)]
    obs, critic = env.obs()
    step = 0
    with torch.no_grad():
        while not bool(first_done.all()) or step < a.video_steps:
            act = agent.act_deterministic(obs)
            if V and step < a.video_steps:
                q = env.e.q[:V].cpu().numpy(); g = env.goal[:V].cpu().numpy()
                for i in range(V):
                    frames[i].append(q[i].copy()); goals[i].append(g[i].copy())
            succ_before = env.successes.clone(); steps_before = env.steps.clone()
            (obs, critic), rew, done, timeout, final, info = env.step(act)
            since_goal += 1
            hit = info['success'] & ~first_done
            if bool(hit.any()):
                goal_times += (since_goal[hit] * env.e.dt).tolist()
            since_goal[info['success']] = 0
            newly = done & ~first_done
            if bool(newly.any()):
                res_succ[newly] = succ_before[newly] + info['success'][newly].float()
                res_len[newly] = (steps_before[newly] + 1).float()
                res_drop[newly] = info['dropped'][newly].float()
                first_done |= newly
                since_goal[newly] = 0
            step += 1
            if step > cfg.horizon + 5 and step >= a.video_steps:
                break
    s = res_succ.cpu().numpy(); l = res_len.cpu().numpy() * env.e.dt; dr = res_drop.cpu().numpy()
    out = dict(checkpoint=str(a.checkpoint), update=ck['update'], steps=ck['steps'], stage=ns.stage,
               randomize=a.randomize, worlds=n, seed=a.seed, params=ns.params,
               success_tol_rad=cfg.success_tol, horizon_s=cfg.horizon * env.e.dt,
               consecutive_successes_mean=float(s.mean()), consecutive_successes_median=float(np.median(s)),
               consecutive_successes_p90=float(np.percentile(s, 90)), at_least_1=float((s >= 1).mean()),
               at_least_5=float((s >= 5).mean()), drop_rate=float(dr.mean()), episode_s=float(l.mean()),
               seconds_per_goal_median=float(np.median(goal_times)) if goal_times else None)
    tag = a.tag or f'{ns.stage}_r{a.randomize:g}'
    outdir = Path(a.out) if a.out else Path(a.checkpoint).parent
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f'eval_{tag}.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    for i in range(V):
        render(env.e.info.xml, frames[i], goals[i], env.e.dt, outdir / f'video_{tag}_{i}.mp4', cfg.env.scene.cube_size)
        print('video', outdir / f'video_{tag}_{i}.mp4')


if __name__ == '__main__':
    main()
