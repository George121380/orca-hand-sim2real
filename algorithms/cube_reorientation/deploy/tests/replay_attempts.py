"""Start the sim from the real state at the beginning of each real primitive attempt (joint angles, commanded target,
tracked cube pose) and let the policy try the same step in the sim. If the sim also fails from these states, the
real failures come from the states the real hand gets into (state distribution); if it succeeds, from the dynamics.
  python deploy/tests/replay_attempts.py --logs 'deploy/runs/live-*' --policy deploy/assets/policy.npz --set '{...}'"""
import argparse
import glob
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "deploy")); sys.path.insert(0, str(ROOT / "deploy/tests"))
from cube_deploy.core import Planner, Policy, Controller, load_constants, PRIM_NAMES  # noqa: E402
from test_core_vs_sim import build  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("--logs", default=str(ROOT / "deploy/runs/live-*"))
ap.add_argument("--checkpoint", default="runs/cube-p9-soft/checkpoint-010000.pt")
ap.add_argument("--policy", required=True); ap.add_argument("--set", default="{}")
ap.add_argument("--reps", type=int, default=2); ap.add_argument("--seconds", type=float, default=10); ap.add_argument("--seed", type=int, default=5)
ap.add_argument("--settle", type=int, default=4)
ap.add_argument("--only", default=None, help="run tag (last 13 chars of the run dir) and step, e.g. 261202-014453:1")
ap.add_argument("--dump", default=None, help="save qpos of the first 4 worlds per step to this npz")
a = ap.parse_args()
torch.cuda.set_stream(torch.cuda.Stream())
const = load_constants(); planner = Planner(); home = np.array(const["home_m"])
# ---- real attempt starts
starts = []
for d in sorted(glob.glob(a.logs)):
    z = np.load(d + "/steps.npz")
    gi = np.array([planner.index(g) for g in z["goal"]])
    for k in range(1, len(gi)):
        if gi[k] == gi[k - 1] and k > 1:
            continue
        k0 = k if k > 1 else 0          # real logs hold the new goal from the step it was set
        if not z["fresh"][k0] or np.linalg.norm(z["cube_pos"][k0][:2] - home[:2]) > .045:
            continue
        # how did the real attempt end?
        e = k0 + 1
        while e < len(gi) and gi[e] == gi[k0]:
            e += 1
        ok = bool(z["success"][e]) if e < len(gi) else False
        starts.append(dict(run=d[-13:], k=k0, q=z["q"][k0], tgt=z["target"][k0], pos=z["cube_pos"][k0], quat=z["cube_quat"][k0],
                           goal=z["goal"][k0], prim=int(z["prim"][k0]), real_ok=ok, real_len=(e - k0) / 20))
if a.only:
    rt, kk = a.only.split(":"); starts = [s_ for s_ in starts if s_["run"] == rt and abs(s_["k"] - int(kk)) <= 1]
print(len(starts), "real attempt starts:", {p: sum(s["prim"] == i for s in starts) for i, p in enumerate(PRIM_NAMES)}, flush=True)
S = [s for s in starts for _ in range(a.reps)]
n = len(S); n = max(64, n)
ck = torch.load(ROOT / a.checkpoint, map_location="cpu", weights_only=False)
old = ck["config"]["args"].get("set"); ck["config"]["args"]["set"] = json.dumps({**(json.loads(old) if old else {}), **json.loads(a.set)})
env = build(ck, n, 1.0, a.seed, a.seconds + 5)
e = env.e; dev = e.q.device
oq = e.info.oq; qi = e.qi
idx = np.arange(n) % len(S)
qpos = e.q.clone()
qpos[:, qi] = torch.as_tensor(np.stack([S[i]["q"] for i in idx]), device=dev, dtype=torch.float32)
qpos[:, oq:oq + 3] = torch.as_tensor(np.stack([S[i]["pos"] for i in idx]), device=dev, dtype=torch.float32)
qpos[:, oq + 3:oq + 7] = torch.as_tensor(np.stack([S[i]["quat"] for i in idx]), device=dev, dtype=torch.float32)
tgt = torch.as_tensor(np.stack([S[i]["tgt"] for i in idx]), device=dev, dtype=torch.float32)
ids = torch.arange(n, device=dev)
e.set_state(ids, qpos, torch.zeros_like(e.v), tgt)
for _ in range(a.settle):
    e.target = tgt; e.physics()
pol = Policy(a.policy)
ctl = [Controller(const, pol, planner) for _ in range(n)]
q = e.encoder().cpu().numpy()
pos, quat = [x.cpu().numpy() for x in e.object_pose()]
for w in range(n):
    s = S[idx[w]]
    ctl[w].reset(q[w], pos[w], quat[w], planner.index(s["goal"]), target_rad=s["tgt"])
    ctl[w].goal = s["goal"].copy(); ctl[w].prim = s["prim"]
    env.goal[w] = torch.as_tensor(ctl[w].goal, device="cuda", dtype=torch.float32)
env.target_reset = None
e.target = tgt.clone()
env.hist[:] = env._frame()[:, None].expand(-1, env.cfg.history, -1)
done_at = np.full(n, np.nan); dropped = np.zeros(n, bool); QP = []
for step in range(int(a.seconds * 20)):
    acts = np.stack([c.act()[0] for c in ctl])
    (_, _), r, d, to, f, info = env.step(torch.as_tensor(acts, device="cuda", dtype=torch.float32))
    dr = info["dropped"].cpu().numpy() | d.cpu().numpy()
    dropped |= dr & np.isnan(done_at)
    q = e.encoder().cpu().numpy(); vo = env.vis_obs.cpu().numpy(); age = env.vis_age.cpu().numpy()
    for w in range(n):
        if not np.isnan(done_at[w]) or dropped[w]:
            continue
        g0 = ctl[w].goal.copy()
        res = ctl[w].observe(q[w], (vo[w, :3], vo[w, 3:]) if age[w] == 0 else None)
        if res["success"]:
            done_at[w] = (step + 1) / 20
        ctl[w].goal = g0          # keep the same step (no planning) until it succeeds
        env.goal[w] = torch.as_tensor(g0, device="cuda", dtype=torch.float32)
    fr = env._frame(); env.hist[:, 0] = fr
    QP.append(e.q[:4].cpu().numpy().copy())
if a.dump:
    np.savez_compressed(a.dump, qpos=np.array(QP), done_at=done_at[:4])
    print("done_at first 4 worlds", done_at[:4])
for p_, nm in enumerate(PRIM_NAMES):
    W = [w for w in range(n) if S[idx[w]]["prim"] == p_]
    if not W:
        continue
    ok = ~np.isnan(done_at[W])
    real_ok = np.mean([S[idx[w]]["real_ok"] for w in W])
    print(f"{nm:14s} worlds {len(W):3d} | sim from real starts: ok within {a.seconds:.0f}s {ok.mean():.0%} (median {np.nanmedian(done_at[W]) if ok.any() else -1:.1f}s), "
          f"dropped {dropped[W].mean():.0%} | the real attempts: ok {real_ok:.0%}", flush=True)
