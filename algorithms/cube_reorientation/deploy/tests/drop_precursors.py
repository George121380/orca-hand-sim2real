"""No guard: per-step cube offset from home (xy, z) and tracker age for every world; for each drop, the same
signals 0.25/0.5/1.0 s before. Tells which threshold separates normal motion from what precedes a drop."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "deploy")); sys.path.insert(0, str(ROOT / "deploy/tests"))
from cube_deploy.core import Planner, Policy, Controller, load_constants, quat_angle, quat_mul, quat_conj  # noqa: E402


def quat_angle_np(c):
    return quat_angle(quat_mul(c.goal, quat_conj(c.vis_quat)))
from test_core_vs_sim import build  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", default="runs/cube-p9-soft/checkpoint-010000.pt")
ap.add_argument("--policy", required=True); ap.add_argument("--set", default="{}")
ap.add_argument("--worlds", type=int, default=512); ap.add_argument("--seconds", type=float, default=60); ap.add_argument("--seed", type=int, default=41000)
ap.add_argument("--out", default="/tmp/drop_precursors.npz")
ap.add_argument("--replan", type=int, default=0, help="re-plan after this many steps in an unexpected face orientation (0 = off)")
ap.add_argument("--stall", type=int, default=0, help="stall detour after this many steps on a roll (0 = off)")
ap.add_argument("--max-step", type=float, default=0.0, help="slow mode: cap per-step joint target change (rad), 0 = off")
ap.add_argument("--pause", type=int, default=0, help="after every primitive success hold the rest pose this many steps (cube settles)")
a = ap.parse_args()
torch.cuda.set_stream(torch.cuda.Stream())
ck = torch.load(ROOT / a.checkpoint, map_location="cpu", weights_only=False)
old = ck["config"]["args"].get("set"); ck["config"]["args"]["set"] = json.dumps({**(json.loads(old) if old else {}), **json.loads(a.set)})
env = build(ck, a.worlds, 1.0, a.seed, a.seconds)
const, pol, planner = load_constants(), Policy(a.policy), Planner()
home = np.array(const["home_m"])
rng = np.random.default_rng(a.seed); n = env.n; steps = int(a.seconds * 20)
ctl = [Controller(const, pol, planner) for _ in range(n)]
for c_ in ctl:
    c_.stall_steps = a.stall or None
    c_.replan_steps = a.replan or None
    c_.max_step = a.max_step or None


def start(i, q, vo):
    cur = planner.index(vo[i, 3:]); t = int(rng.integers(24))
    while t == cur:
        t = int(rng.integers(24))
    ctl[i].reset(q[i], vo[i, :3], vo[i, 3:], t)
    env.goal[i] = torch.as_tensor(ctl[i].goal, device="cuda", dtype=torch.float32)


q = env.e.encoder().cpu().numpy(); vo = env.vis_obs.cpu().numpy()
for i in range(n):
    start(i, q, vo)
env.hist[:] = env._frame()[:, None].expand(-1, env.cfg.history, -1)
alive = np.ones(n, bool); drop_step = np.full(n, -1); pause = np.zeros(n, int); zero = np.zeros(len(const["rest"])); reached = np.zeros(n)
XY = np.full((steps, n), np.nan); Z = np.full((steps, n), np.nan); AGE = np.zeros((steps, n)); QV = np.full((steps, n, 4), np.nan); QT = np.full((steps, n, 4), np.nan); DIST = np.full((steps, n), np.nan); PR = np.full((steps, n), -1); GI = np.full((steps, n), -1); VP = np.full((steps, n, 3), np.nan); SC = np.zeros((steps, n), bool); RS = np.zeros((steps, n), bool)
for step in range(steps):
    acts = np.stack([ctl[i].act(zero if pause[i] > 0 else None)[0] for i in range(n)])
    pause = np.maximum(pause - 1, 0)
    (_, _), r, d, to, f, info = env.step(torch.as_tensor(acts, device="cuda", dtype=torch.float32))
    d = d.cpu().numpy(); drop = info["dropped"].cpu().numpy()
    newly = drop & alive; drop_step[newly] = step; alive &= ~newly
    q = env.e.encoder().cpu().numpy(); vo = env.vis_obs.cpu().numpy(); age = env.vis_age.cpu().numpy()
    for i in range(n):
        if d[i]:
            start(i, q, vo); RS[step, i] = True; continue
        PR[step, i] = ctl[i].prim; GI[step, i] = planner.index(ctl[i].goal)
        res = ctl[i].observe(q[i], (vo[i, :3], vo[i, 3:]) if age[i] == 0 else None)
        SC[step, i] = res["success"]
        if res["success"] and a.pause:
            pause[i] = a.pause
        if res["reached_target"]:
            reached[i] += alive[i]
            t = int(rng.integers(24))
            while t == ctl[i].target_idx:
                t = int(rng.integers(24))
            ctl[i].new_target(t, q[i])
        env.goal[i] = torch.as_tensor(ctl[i].goal, device="cuda", dtype=torch.float32)
    fr = env._frame(); env.hist[:, 0] = fr
    rid = np.nonzero(d)[0]
    if len(rid):
        env.hist[rid] = fr[rid, None].expand(-1, env.cfg.history, -1)
    live = alive & ~d
    vp = np.stack([c.vis_pos for c in ctl]); ag = np.array([c.age for c in ctl])
    QV[step, live] = np.stack([c.vis_quat for c in ctl])[live]; QT[step, live] = env.e.obj_quat().cpu().numpy()[live] if hasattr(env.e, "obj_quat") else np.nan; DIST[step, live] = np.array([quat_angle_np(c) for c in ctl])[live]
    VP[step, live] = vp[live]
    XY[step, live] = 1000 * np.hypot(*(vp[live, :2] - home[:2]).T); Z[step, live] = 1000 * (vp[live, 2] - home[2]); AGE[step, live] = ag[live]
np.savez(a.out, XY=XY, Z=Z, AGE=AGE, drop_step=drop_step, QV=QV, QT=QT, DIST=DIST, PR=PR, SC=SC, RS=RS, VP=VP, GI=GI)
print("saved", a.out, "drops", int((drop_step >= 0).sum()), "of", n, "targets/min %.2f" % (reached.mean() / (steps / 1200)))
