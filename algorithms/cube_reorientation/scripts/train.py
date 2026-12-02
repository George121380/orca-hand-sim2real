"""Train a task with asymmetric PPO on MuJoCo Warp.

Examples:
  python scripts/train.py --task cube --stage yaw90 --worlds 4096 --updates 2000 --out runs/cube-yaw90
  --resume runs/x/latest.pt continues; --init runs/x/latest.pt starts a new stage from those weights.
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orca_rl import params as P  # noqa: E402
from orca_rl.ppo import Agent, PPO  # noqa: E402


def make_env(a, device='cuda'):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(P.MODEL))
    hp = P.load(a.params, {j: tuple(m.joint('right_' + j).range) for j in P.JOINTS})
    overrides = json.loads(a.set) if a.set else {}
    if a.task == 'cube':
        from orca_rl.tasks.cube import CubeConfig, CubeReorientEnv
        cfg = CubeConfig()
        cfg.stage = a.stage
        cfg.env.scene.cube_size = a.cube_size / 1000
        if a.cube_mass:
            cfg.env.scene.cube_mass = a.cube_mass / 1000
        if a.wrist_block_mm:
            cfg.env.scene.wrist_block_mm = a.wrist_block_mm
        Env = CubeReorientEnv
    else:
        raise SystemExit(f'unknown task {a.task}')
    cfg.env.num_worlds, cfg.env.randomize, cfg.env.seed = a.worlds, a.randomize, a.seed
    for k, v in overrides.items():   # dotted keys, e.g. {"env.scene.force_limit": 0.4, "success_tol": 0.3}
        obj = cfg
        *path, last = k.split('.')
        for p in path:
            obj = getattr(obj, p)
        if not hasattr(obj, last):
            raise SystemExit(f'unknown config key {k}')
        setattr(obj, last, v)
    return Env(hp, cfg, device), cfg, hp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--task', choices=['cube'], default='cube')
    ap.add_argument('--stage', default='yaw90', choices=['yaw90', 'face24', 'prim', 'random'])
    ap.add_argument('--params', default=str(P.DEFAULT_PACKAGE), help='real2sim package directory')
    ap.add_argument('--cube-size', type=float, default=55.0, help='mm')
    ap.add_argument('--cube-mass', type=float, default=None, help='g (weighed print); default 15%% infill estimate')
    ap.add_argument('--wrist-block-mm', type=float, default=None)
    ap.add_argument('--worlds', type=int, default=4096)
    ap.add_argument('--updates', type=int, default=2000)
    ap.add_argument('--rollout', type=int, default=24)
    ap.add_argument('--randomize', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--entropy', type=float, default=0.0)
    ap.add_argument('--init-logstd', type=float, default=-1.0)
    ap.add_argument('--max-logstd', type=float, default=-0.7, help='std upper bound exp(-0.7)=0.5')
    ap.add_argument('--set', default='', help='JSON dict of config overrides (dotted keys)')
    ap.add_argument('--resume'); ap.add_argument('--init')
    ap.add_argument('--reset-logstd', type=float, default=None, help='with --init: restart exploration at this log-std')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.cuda.set_stream(torch.cuda.Stream())   # graph capture needs a non-default stream
    torch.backends.cuda.matmul.allow_tf32 = True
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    env, cfg, hp = make_env(a)
    agent = Agent(env.actor_dim, env.critic_dim, env.action_dim, a.init_logstd, a.max_logstd).cuda()
    ppo = PPO(agent, lr=a.lr, entropy=a.entropy)
    start, steps = 0, 0
    if a.resume or a.init:
        ck = torch.load(a.resume or a.init, map_location='cuda', weights_only=False)
        agent.load_state_dict(ck['agent'])
        if a.init and a.reset_logstd is not None:
            agent.logstd.data.fill_(a.reset_logstd)
        if a.resume:
            ppo.opt.load_state_dict(ck['optimizer']); start, steps = ck['update'], ck['steps']; ppo.lr = ck.get('lr', a.lr)
    config = dict(args=vars(a), task_config=dataclasses.asdict(cfg), params=hp.to_json(),
                  actor_dim=env.actor_dim, critic_dim=env.critic_dim, action_dim=env.action_dim,
                  policy_hz=1 / env.e.dt, physics_dt=env.e.m.opt.timestep)
    (out / 'config.json').write_text(json.dumps(config, indent=1, default=str))
    (out / 'scene.xml').write_text(env.e.info.xml)
    T, N = a.rollout, env.n
    S = {k: torch.zeros((T, N, *shape), device='cuda') for k, shape in dict(
        obs=(env.actor_dim,), critic=(env.critic_dim,), action=(env.action_dim,), logp=(), value=(), reward=(), done=(), mask=()).items()}
    obs, critic = env.obs()
    t0 = time.monotonic()
    for update in range(start + 1, start + a.updates + 1):
        succ = 0.
        with torch.no_grad():
            for t in range(T):
                agent.actor_norm.update(obs); agent.critic_norm.update(critic)
                d = agent.dist(obs); act = d.sample()
                S['obs'][t] = obs; S['critic'][t] = critic; S['action'][t] = act
                S['logp'][t] = d.log_prob(act).sum(-1); S['value'][t] = agent.value(critic)
                (obs, critic), rew, done, timeouts, final, info = env.step(act)
                rew = rew + ppo.gamma * agent.value(final[1]) * timeouts
                S['reward'][t] = rew; S['done'][t] = done.float()
                S['mask'][t] = info['acted'].float() if 'acted' in info else 1.0
                succ += float(info['success'].float().mean())
            last_value = agent.value(critic)
        stats = ppo.update(S, last_value)
        steps += T * N
        if update % 10 == 0 or update == start + 1:
            el = time.monotonic() - t0
            row = dict(update=update, steps=steps, elapsed_s=round(el, 1),
                       samples_per_s=round((update - start) * T * N / el), mean_reward=float(S['reward'].mean()),
                       successes_per_s=succ / T / env.e.dt, std=float(agent.logstd.exp().mean()), **stats,
                       **env.episode_stats())
            print(json.dumps(row), flush=True)
            with (out / 'metrics.jsonl').open('a') as f:
                f.write(json.dumps(row) + '\n')
            (out / 'status.json').write_text(json.dumps(row, indent=1))
        if update % 50 == 0 or update == start + a.updates:
            ck = dict(agent=agent.state_dict(), optimizer=ppo.opt.state_dict(), update=update, steps=steps,
                      lr=ppo.lr, config=config)
            tmp = out / 'latest.tmp'; torch.save(ck, tmp); tmp.replace(out / 'latest.pt')
            if update % 500 == 0:
                torch.save(ck, out / f'checkpoint-{update:06d}.pt')


if __name__ == '__main__':
    main()
