"""Any-of-24 face-orientation task with a primitive planner on top of a 'prim' policy.

Primitives (world frame, what the policy is trained on): roll toward the wrist (-90 deg about y),
yaw +90 / -90 about z. They generate all 24 face-aligned orientations. Each world gets a random
target among the 24; BFS gives the shortest primitive sequence from the current (snapped)
orientation; subgoals are fed one at a time; after every reached subgoal the plan is recomputed
from the actual cube orientation. Deterministic actions, held-out seeds.
  python scripts/eval_planner.py --checkpoint runs/cube-p1/latest.pt --seconds 60 --video 2
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orca_rl.env import axis_angle_quat, quat_angle, quat_conj, quat_mul  # noqa: E402
from orca_rl.ppo import Agent  # noqa: E402
from train import make_env  # noqa: E402
from evaluate import render  # noqa: E402

PRIMS = [((0., 1., 0.), -1.), ((0., 0., 1.), 1.), ((0., 0., 1.), -1.)]
PRIM_NAMES = ['roll_to_wrist', 'yaw_plus', 'yaw_minus']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--params', default=None)
    ap.add_argument('--worlds', type=int, default=1024)
    ap.add_argument('--randomize', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=30000)
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--video', type=int, default=0)
    ap.add_argument('--tag', default='planner24')
    ap.add_argument('--out', default=None)
    ap.add_argument('--set', default='', help='extra JSON config overrides (dotted keys), e.g. {"env.scene.force_limit": 0.15}')
    a = ap.parse_args()
    torch.cuda.set_stream(torch.cuda.Stream())
    ck = torch.load(a.checkpoint, map_location='cuda', weights_only=False)
    ns = argparse.Namespace(**ck['config']['args'])
    ns.worlds, ns.randomize, ns.seed, ns.stage = a.worlds, a.randomize, a.seed, 'prim'
    if a.params:
        ns.params = a.params
    steps_total = int(round(a.seconds / .05))
    ns.set = json.dumps({**(json.loads(ns.set) if ns.set else {}), **(json.loads(a.set) if a.set else {}),
                         'horizon': steps_total + 10, 'max_successes': 10 ** 6})
    env, cfg, hp = make_env(ns)
    ag = Agent(env.actor_dim, env.critic_dim, env.action_dim, ns.init_logstd, ns.max_logstd).cuda()
    ag.load_state_dict(ck['agent']); ag.eval()
    dev, n = 'cuda', env.n
    env._snap_aligned(env.goal[:1])
    A = env._aligned24                                      # (24, 4)
    pq = torch.stack([axis_angle_quat(torch.tensor(ax, device=dev), torch.tensor(sg * math.pi / 2, device=dev))
                      for ax, sg in PRIMS])                 # (3, 4)
    idx = lambda q: (q @ A.T).abs().argmax(-1)
    nxt = torch.stack([idx(quat_mul(pq[k].expand(24, 4), A)) for k in range(3)], 1).cpu().numpy()  # (24, 3)
    # BFS: first primitive of a shortest path from i to j
    first = np.full((24, 24), -1); dist = np.full((24, 24), 99)
    for s in range(24):
        dist[s, s] = 0; q = collections.deque([s]); par = {s: (None, None)}
        while q:
            u = q.popleft()
            for k in range(3):
                v = nxt[u, k]
                if v not in par:
                    par[v] = (u, k); dist[s, v] = dist[s, u] + 1; q.append(v)
        for t in range(24):
            if t == s:
                continue
            v = t
            while par[v][0] != s:
                v = par[v][0]
            first[s, t] = par[v][1]
    first_t = torch.tensor(first, device=dev); nxt_t = torch.tensor(nxt, device=dev)
    gen = torch.Generator(device=dev); gen.manual_seed(a.seed + 1)

    def new_targets(ids, cur_idx):
        t = torch.randint(24, (len(ids),), device=dev, generator=gen)
        same = t == cur_idx
        while bool(same.any()):
            t[same] = torch.randint(24, (int(same.sum()),), device=dev, generator=gen); same = t == cur_idx
        return t

    _, quat = env.e.object_pose()
    cur = idx(env._snap_aligned(quat))
    target = new_targets(torch.arange(n, device=dev), cur)

    def set_subgoal(ids):
        _, qq = env.e.object_pose()
        c = idx(env._snap_aligned(qq[ids]))
        k = first_t[c, target[ids]]
        env.goal[ids] = A[nxt_t[c, k]]
        env.prev_dist[ids] = quat_angle(quat_mul(env.goal[ids], quat_conj(qq[ids])))
        prim_of[ids] = k
        return c

    prim_of = torch.zeros(n, dtype=torch.long, device=dev)
    set_subgoal(torch.arange(n, device=dev))
    env.hist[:, 0] = env._frame()
    obs, _ = env.obs()
    reached = torch.zeros(n, device=dev); prim_ok = torch.zeros(3, device=dev); prim_issued = torch.zeros(3, device=dev)
    prim_issued += torch.bincount(prim_of, minlength=3).float()
    alive = torch.ones(n, dtype=torch.bool, device=dev); dropped = torch.zeros(n, dtype=torch.bool, device=dev)
    plan_len = [int(dist[int(c), int(t)]) for c, t in zip(cur.tolist(), target.tolist())]
    t_since = torch.zeros(n, device=dev); target_times = []
    V = min(a.video, n); frames = [[] for _ in range(V)]; goals = [[] for _ in range(V)]
    with torch.no_grad():
        for step in range(steps_total):
            if V:
                q = env.e.q[:V].cpu().numpy(); g = env.goal[:V].cpu().numpy()
                for i in range(V):
                    frames[i].append(q[i].copy()); goals[i].append(g[i].copy())
            (obs, _), r, d, to, f, info = env.step(ag.act_deterministic(obs))
            t_since += 1
            s = info['success'] & alive
            newly_dropped = d & alive & info['dropped']
            dropped |= newly_dropped; alive &= ~newly_dropped
            if bool(s.any()):
                ids = s.nonzero().flatten()
                prim_ok += torch.bincount(prim_of[ids], minlength=3).float()
                _, qq = env.e.object_pose()
                c = idx(env._snap_aligned(qq[ids]))
                done_t = c == target[ids]
                if bool(done_t.any()):
                    di = ids[done_t]
                    reached[di] += 1; target_times += (t_since[di] * .05).tolist(); t_since[di] = 0
                    target[di] = new_targets(di, c[done_t])
                    plan_len += [int(dist[int(x), int(y)]) for x, y in zip(c[done_t].tolist(), target[di].tolist())]
                set_subgoal(ids)
                prim_issued += torch.bincount(prim_of[ids], minlength=3).float()
                env.hist[:, 0] = env._frame()
                obs, _ = env.obs()
    rr = reached.cpu().numpy()
    out = dict(checkpoint=a.checkpoint, steps=ck['steps'], seconds=a.seconds, worlds=n, randomize=a.randomize, overrides=a.set,
               targets_reached_mean=float(rr.mean()), targets_reached_median=float(np.median(rr)),
               at_least_1_target=float((rr >= 1).mean()), at_least_3_targets=float((rr >= 3).mean()),
               drop_rate=float(dropped.float().mean()), seconds_per_target_median=float(np.median(target_times)) if target_times else None,
               plan_length_mean=float(np.mean(plan_len)),
               primitive_success_rate={PRIM_NAMES[k]: float(prim_ok[k] / prim_issued[k].clamp_min(1)) for k in range(3)},
               primitive_counts={PRIM_NAMES[k]: [int(prim_ok[k]), int(prim_issued[k])] for k in range(3)})
    out.update(servo_delay_ms_mean=float(env.e.servo.k.float().mean()) * env.e.m.opt.timestep * 1000,
               force_limit_nm_mean=float(env.e.frange[:, env.e.ai, 1].mean()),
               friction_mean=float(env.e.friction[:, env.e.coll_geoms, 0].mean()),
               cube_mass_g_mean=1000 * float(env.e.mass[:, env.e.info.obody].mean()))
    outdir = Path(a.out) if a.out else Path(a.checkpoint).parent
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f'eval_{a.tag}.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    for i in range(V):
        render(env.e.info.xml, frames[i], goals[i], env.e.dt, outdir / f'video_{a.tag}_{i}.mp4', cfg.env.scene.cube_size)


if __name__ == '__main__':
    main()
