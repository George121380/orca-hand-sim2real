"""Hardware-independent part of the real-hand runtime: numpy policy, 24-orientation planner, observation builder.

Everything here mirrors orca_rl/tasks/cube.py (training) and scripts/eval_planner.py (planner) exactly;
tests/test_core_vs_sim.py checks it against the simulator (needs the training environment and a GPU). Conventions:
  quaternion w, x, y, z; R maps cube-body coordinates to the world (palm-up training frame:
  +x toward the fingertips, +z up, thumb on -y); cube body axes = tag faces (+x ID0, +y ID2, +z ID4).
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / 'assets'


# ---------------------------------------------------------------- quaternions
def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + bw * ax + ay * bz - az * by,
                     aw * by + bw * ay + az * bx - ax * bz,
                     aw * bz + bw * az + ax * by - ay * bx])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_angle(q):
    return 2 * math.atan2(float(np.linalg.norm(q[1:])), abs(float(q[0])))


def axis_angle_quat(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis = axis / max(np.linalg.norm(axis), 1e-9)
    return np.concatenate(([math.cos(angle / 2)], axis * math.sin(angle / 2)))


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_to_mat6(q):
    """First two columns of R, column-major [c0, c1] (same as orca_rl.env.quat_to_mat6)."""
    R = quat_to_mat(q)
    return np.concatenate((R[:, 0], R[:, 1]))


def mat_to_quat(R):
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, .25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, .25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, .25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


# ---------------------------------------------------------------- policy
class Policy:
    """RunningNorm + MLP (ELU) + clamp to [-1, 1]; weights exported by scripts/export_deploy.py."""

    def __init__(self, path=ASSETS / 'policy.npz'):
        z = np.load(path)
        self.mean, self.std = z['norm_mean'].astype(np.float64), np.sqrt(z['norm_var'].astype(np.float64)) + 1e-6
        self.clip = float(z['norm_clip'])
        n = int(z['n_layers'])
        self.layers = [(z[f'W{i}'].astype(np.float64), z[f'b{i}'].astype(np.float64)) for i in range(n)]
        self.obs_dim = self.mean.shape[0]

    def __call__(self, obs):
        x = np.clip((np.asarray(obs, dtype=np.float64) - self.mean) / self.std, -self.clip, self.clip)
        for i, (W, b) in enumerate(self.layers):
            x = W @ x + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return np.clip(x, -1, 1)


# ---------------------------------------------------------------- planner
PRIMS = [((0., 1., 0.), -1.), ((0., 0., 1.), 1.), ((0., 0., 1.), -1.)]
PRIM_NAMES = ['roll_to_wrist', 'yaw_plus', 'yaw_minus']
FACE_AXES = {0: (0, 1), 1: (0, -1), 2: (1, 1), 3: (1, -1), 4: (2, 1), 5: (2, -1)}   # tag id -> (body axis, sign)


class Planner:
    """24 face-aligned orientations; BFS over the three trained primitives (as scripts/eval_planner.py)."""

    def __init__(self):
        rots = [axis_angle_quat(ax, math.pi / 2) for ax in np.eye(3)]
        A, frontier = [np.array([1., 0, 0, 0])], [np.array([1., 0, 0, 0])]
        while frontier:
            nxt = []
            for q in frontier:
                for r in rots:
                    p = quat_mul(r, q)
                    if max(abs(float(p @ a)) for a in A) < .999:
                        A.append(p); nxt.append(p)
            frontier = nxt
        self.A = np.stack(A)
        assert len(self.A) == 24
        pq = [axis_angle_quat(ax, sg * math.pi / 2) for ax, sg in PRIMS]
        self.nxt = np.array([[self.index(quat_mul(pq[k], self.A[i])) for k in range(3)] for i in range(24)])
        self.first = np.full((24, 24), -1); self.dist = np.full((24, 24), 99)
        for s in range(24):
            self.dist[s, s] = 0
            par = {s: (None, None)}; dq = collections.deque([s])
            while dq:
                u = dq.popleft()
                for k in range(3):
                    v = int(self.nxt[u, k])
                    if v not in par:
                        par[v] = (u, k); self.dist[s, v] = self.dist[s, u] + 1; dq.append(v)
            for t in range(24):
                if t != s:
                    v = t
                    while par[v][0] != s:
                        v = par[v][0]
                    self.first[s, t] = par[v][1]

    def index(self, q):
        return int(np.argmax(np.abs(self.A @ np.asarray(q))))

    def subgoal(self, q_cur, target):
        """(goal quaternion, primitive index, current index) for the next step toward orientation `target`."""
        c = self.index(q_cur)
        k = int(self.first[c, target])
        return self.A[self.nxt[c, k]].copy(), k, c

    def describe(self, i):
        """Which tag faces up (+z) and which faces the fingertips (+x) in orientation i."""
        R = quat_to_mat(self.A[i])
        up = _face_toward(R, 2); tip = _face_toward(R, 0)
        return f'ID{up} up, ID{tip} to fingertips'


def _face_toward(R, world_axis):
    for tag, (ax, sg) in FACE_AXES.items():
        if R[world_axis, ax] * sg > .9:
            return tag
    return -1


# ---------------------------------------------------------------- controller
class Controller:
    """Builds the 210-d observation exactly like CubeReorientEnv._frame/obs and applies the abs-mode action."""

    def __init__(self, const: dict, policy: Policy, planner: Planner):
        self.c, self.policy, self.planner = const, policy, planner
        self.lo, self.hi = np.array(const['lower']), np.array(const['upper'])
        self.rest = np.array(const['rest'])
        self.home = np.array(const['home_m'])
        self.ema, self.H = float(const['action_ema']), int(const['history'])
        self.tol, self.hold_steps = float(const['success_tol_rad']), int(const['hold_steps'])
        assert const['action_mode'] == 'abs'
        assert policy.obs_dim == self.H * (3 * len(self.lo) + 22), (policy.obs_dim, self.H)

    def norm(self, q):
        return 2 * (q - self.lo) / (self.hi - self.lo) - 1

    def reset(self, q_meas, cube_pos, cube_quat, target_idx, target_rad=None):
        """Start of a run: hand at rest (target = rest unless given), cube seen, first subgoal toward target_idx."""
        self.target = self.rest.copy() if target_rad is None else np.clip(np.array(target_rad, dtype=float), self.lo, self.hi)
        self.last_action = np.zeros_like(self.lo)
        self.vis_pos, self.vis_quat, self.age = np.array(cube_pos, float), np.array(cube_quat, float), 0
        self.target_idx = target_idx
        self.goal, self.prim, _ = self.planner.subgoal(self.vis_quat, target_idx)
        self.hold = 0
        f = self.frame(q_meas)
        self.hist = [f] * self.H

    def frame(self, q_meas):
        rel = quat_mul(self.goal, quat_conj(self.vis_quat))
        return np.concatenate((self.norm(np.asarray(q_meas, float)), self.norm(self.target), self.last_action,
                               (self.vis_pos - self.home) * 20, quat_to_mat6(self.vis_quat),
                               [min(max(self.age / 5, 0), 2)], quat_to_mat6(self.goal), quat_to_mat6(rel)))

    def obs(self):
        o = np.concatenate(self.hist)
        o = np.nan_to_num(o, nan=0., posinf=0., neginf=0.)
        return np.clip(o, -50, 50)

    def act(self):
        """Policy step: returns (action a, new joint target in rad). Call send(target) right after."""
        a = np.clip(self.policy(self.obs()), -1, 1)
        desired = self.rest + a * .5 * (self.hi - self.lo)
        self.target = np.clip(self.target + self.ema * (desired - self.target), self.lo, self.hi)
        self._a = a
        return a, self.target.copy()

    def observe(self, q_meas, cube=None):
        """After the 50 ms tick. cube = (pos, quat) if a fresh tracker pose arrived this step, else None.
        Returns dict(success, reached_target, dist)."""
        if cube is not None:
            self.vis_pos, self.vis_quat, self.age = np.array(cube[0], float), np.array(cube[1], float), 0
        else:
            self.age += 1
        dist = quat_angle(quat_mul(self.goal, quat_conj(self.vis_quat)))
        self.hold = self.hold + 1 if dist < self.tol else 0
        success = self.hold >= self.hold_steps
        reached = False
        if success:
            self.hold = 0
            if self.planner.index(self.vis_quat) == self.target_idx:
                reached = True
            else:
                self.goal, self.prim, _ = self.planner.subgoal(self.vis_quat, self.target_idx)
        self.last_action = self._a
        self.hist = [self.frame(q_meas)] + self.hist[:-1]
        return dict(success=success, reached_target=reached, dist=dist)

    def new_target(self, target_idx, q_meas):
        """Switch to a new final orientation (after reaching one); rebuilds the newest frame like eval_planner."""
        self.target_idx = target_idx
        self.goal, self.prim, _ = self.planner.subgoal(self.vis_quat, target_idx)
        self.hold = 0
        self.hist[0] = self.frame(q_meas)


def load_constants(path=ASSETS / 'deploy_constants.json'):
    return json.loads(Path(path).read_text())
