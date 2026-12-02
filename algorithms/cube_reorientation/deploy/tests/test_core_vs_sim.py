"""Check the deploy runtime's hardware-independent core against the training simulator (needs the training environment and a GPU).

  cd algorithms/cube_reorientation && python deploy/tests/test_core_vs_sim.py
1) exact: randomize 0, the Controller builds its observation from raw signals (encoder, tracker pose/age,
   its own target/action/goal); it must equal CubeReorientEnv.obs() and the joint target must equal the env's.
2) closed loop: randomize 1, the numpy Controller alone drives the simulated hand (success judged from the
   simulated tracker pose, as on the real hand); report targets/min and drops next to eval_planner's numbers.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'deploy'))
from cube_deploy.core import Controller, Planner, Policy, load_constants  # noqa: E402
from train import make_env  # noqa: E402


def build(ck, worlds, randomize, seed, seconds):
    ns = argparse.Namespace(**ck['config']['args'])
    ns.worlds, ns.randomize, ns.seed, ns.stage = worlds, randomize, seed, 'prim'
    ns.set = json.dumps({**(json.loads(ns.set) if ns.set else {}), 'env.force_joint_spread': 1.0,
                         'env.force_range': [0.15, 0.6], 'horizon': int(seconds * 20) + 10, 'max_successes': 10 ** 6})
    env, cfg, hp = make_env(ns)
    return env


def run(env, const, pol, planner, steps, rng, exact):
    n = env.n
    ctl = [Controller(const, pol, planner) for _ in range(n)]

    def start(i, q, vo):
        c = ctl[i]
        cur = planner.index(vo[i, 3:])
        t = int(rng.integers(24))
        while t == cur:
            t = int(rng.integers(24))
        c.reset(q[i], vo[i, :3], vo[i, 3:], t)
        env.goal[i] = torch.as_tensor(c.goal, device='cuda', dtype=torch.float32)

    q = env.e.encoder().cpu().numpy(); vo = env.vis_obs.cpu().numpy()
    for i in range(n):
        start(i, q, vo)
    env.hist[:] = env._frame()[:, None].expand(-1, env.cfg.history, -1)
    alive = np.ones(n, bool); dropped = np.zeros(n, bool); reached = np.zeros(n); worst_obs = worst_tgt = 0.0
    for step in range(steps):
        acts = np.stack([c.act()[0] for c in ctl])
        targets = np.stack([c.target for c in ctl])
        (_, _), r, d, to, f, info = env.step(torch.as_tensor(acts, device='cuda', dtype=torch.float32))
        d = d.cpu().numpy(); drop = info['dropped'].cpu().numpy()
        newly = drop & alive; dropped |= newly; alive &= ~newly
        if exact:   # compare the target before the env may have reset a world
            ok = ~d
            worst_tgt = max(worst_tgt, float(np.abs(targets[ok] - env.e.target.cpu().numpy()[ok]).max()) if ok.any() else 0)
        q = env.e.encoder().cpu().numpy(); vo = env.vis_obs.cpu().numpy(); age = env.vis_age.cpu().numpy()
        for i in range(n):
            if d[i]:
                start(i, q, vo)
                continue
            res = ctl[i].observe(q[i], (vo[i, :3], vo[i, 3:]) if age[i] == 0 else None)
            if res['reached_target']:
                if alive[i]:
                    reached[i] += 1
                t = int(rng.integers(24))
                while t == ctl[i].target_idx:
                    t = int(rng.integers(24))
                ctl[i].new_target(t, q[i])
            env.goal[i] = torch.as_tensor(ctl[i].goal, device='cuda', dtype=torch.float32)
        fr = env._frame()
        env.hist[:, 0] = fr
        rid = np.nonzero(d)[0]
        if len(rid):
            env.hist[rid] = fr[rid, None].expand(-1, env.cfg.history, -1)
        if exact:
            ref = env.obs()[0].cpu().numpy()
            mine = np.stack([c.obs() for c in ctl])
            worst_obs = max(worst_obs, float(np.abs(ref - mine).max()))
    return dict(worst_obs_diff=worst_obs, worst_target_diff=worst_tgt, targets_per_min=float(reached.mean() / (steps / 1200)),
                at_least_3=float((reached >= 3).mean()), drop_rate=float(dropped.mean()), worlds=n, steps=steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='runs/cube-p6/final-0640.pt')
    ap.add_argument('--worlds', type=int, default=128)
    ap.add_argument('--seconds', type=float, default=60)
    a = ap.parse_args()
    torch.cuda.set_stream(torch.cuda.Stream())
    ck = torch.load(ROOT / a.checkpoint, map_location='cuda', weights_only=False)
    const, pol, planner = load_constants(), Policy(), Planner()
    out = {}
    t0 = time.time()
    env = build(ck, 64, 0.0, 30000, 20)
    out['exact_randomize0'] = run(env, const, pol, planner, 300, np.random.default_rng(1), exact=True)
    print('exact', out['exact_randomize0'], f'{time.time() - t0:.0f}s', flush=True)
    del env; torch.cuda.empty_cache()
    for seed in (30000, 31000):
        t0 = time.time()
        env = build(ck, a.worlds, 1.0, seed, a.seconds)
        out[f'closed_loop_seed{seed}'] = run(env, const, pol, planner, int(a.seconds * 20), np.random.default_rng(seed), exact=False)
        print('closed loop', seed, out[f'closed_loop_seed{seed}'], f'{time.time() - t0:.0f}s', flush=True)
        del env; torch.cuda.empty_cache()
    (ROOT / 'deploy/tests/core_vs_sim.json').write_text(json.dumps(out, indent=1))
    ex = out['exact_randomize0']
    assert ex['worst_obs_diff'] < 1e-4 and ex['worst_target_diff'] < 1e-5, ex
    print('PASS exact match')


if __name__ == '__main__':
    main()
