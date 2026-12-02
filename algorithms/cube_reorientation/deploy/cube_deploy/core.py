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
        # stall detour: if a roll subgoal is not reached within stall_steps, do a 90 deg yaw first (alternating
        # direction) and re-plan from there, so the next roll starts from a different face orientation. None = off.
        self.stall_steps, self.detours = None, 0
        # re-plan: if the cube settles in a face orientation that is neither the one the current step started from nor
        # its goal (e.g. it rolled the wrong way), plan again from where it is after replan_steps. Without this the
        # goal can end up 180 deg away, which no single primitive covers. None = off (original behaviour).
        self.replan_steps, self.replans = None, 0
        # slow mode: cap the per-step change of each joint target (rad per control step). None = off.
        self.max_step = None

    def norm(self, q):
        return 2 * (q - self.lo) / (self.hi - self.lo) - 1

    def reset(self, q_meas, cube_pos, cube_quat, target_idx, target_rad=None):
        """Start of a run: hand at rest (target = rest unless given), cube seen, first subgoal toward target_idx."""
        self.target = self.rest.copy() if target_rad is None else np.clip(np.array(target_rad, dtype=float), self.lo, self.hi)
        self.last_action = np.zeros_like(self.lo)
        self.vis_pos, self.vis_quat, self.age = np.array(cube_pos, float), np.array(cube_quat, float), 0
        self.target_idx = target_idx
        self.goal, self.prim, self.sub_from = self.planner.subgoal(self.vis_quat, target_idx)
        self.hold = 0; self.sub_steps = 0; self.off = 0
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

    def act(self, override=None):
        """Policy step: returns (action a, new joint target in rad). Call send(target) right after.
        override: use this action instead of the policy (zeros = ease back to the cupped rest pose)."""
        a = np.clip(self.policy(self.obs()) if override is None else np.asarray(override, float), -1, 1)
        desired = self.rest + a * .5 * (self.hi - self.lo)
        step = self.ema * (desired - self.target)
        if self.max_step is not None:
            step = np.clip(step, -self.max_step, self.max_step)
        self.target = np.clip(self.target + step, self.lo, self.hi)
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
        reached = detour = False
        self.sub_steps += 1
        replan = False
        if success:
            self.hold = 0; self.sub_steps = 0; self.off = 0
            if self.planner.index(self.vis_quat) == self.target_idx:
                reached = True
            else:
                self.goal, self.prim, self.sub_from = self.planner.subgoal(self.vis_quat, self.target_idx)
        elif self.replan_steps and self._replan_due():
            c = self.planner.index(self.vis_quat)
            if c == self.target_idx:
                self.goal, self.sub_from = self.planner.A[c].copy(), c
            else:
                self.goal, self.prim, self.sub_from = self.planner.subgoal(self.vis_quat, self.target_idx)
            self.hold = self.sub_steps = self.off = 0; self.replans += 1
            replan = True
        elif self.stall_steps and self.prim == 0 and self.sub_steps >= self.stall_steps:
            c = self.planner.index(self.vis_quat)
            k = 1 + self.detours % 2
            self.detours += 1
            self.goal, self.prim, self.hold, self.sub_steps = self.planner.A[self.planner.nxt[c, k]].copy(), k, 0, 0
            self.sub_from, self.off = c, 0
            detour = True
        self.last_action = self._a
        self.hist = [self.frame(q_meas)] + self.hist[:-1]
        return dict(success=success, reached_target=reached, dist=dist, detour=detour, replan=replan)

    def _replan_due(self):
        c = self.planner.index(self.vis_quat)
        gi = self.planner.index(self.goal)
        near = quat_angle(quat_mul(self.vis_quat, quat_conj(self.planner.A[c]))) < math.radians(30)   # hysteresis
        # cube resting tilted (e.g. leaning on a finger) but > 120 deg from the subgoal: no single primitive covers that
        far = quat_angle(quat_mul(self.vis_quat, quat_conj(self.goal))) > math.radians(120)
        self.off = self.off + 1 if (c != self.sub_from and c != gi and self.age <= 2 and (near or far)) else 0
        return self.off >= self.replan_steps

    def new_target(self, target_idx, q_meas):
        """Switch to a new final orientation (after reaching one); rebuilds the newest frame like eval_planner."""
        self.target_idx = target_idx
        self.goal, self.prim, self.sub_from = self.planner.subgoal(self.vis_quat, target_idx)
        self.hold = 0; self.sub_steps = 0; self.off = 0
        self.hist[0] = self.frame(q_meas)


class CubeGuard:
    """Cube protection shared by run.py and the sim tests. If the cube drifts too far from the palm centre, sinks,
    or is not seen, the hand eases back to the cupped rest pose (action 0) and holds it; the policy resumes once the
    cube has been back near the centre for a moment. Gives up (caller stops, hand keeps holding) after max_recover."""

    def __init__(self, home, xy_mm=30.0, z_mm=12.0, age_steps=6, hold_steps=20, resume_mm=20.0, resume_steps=6,
                 max_recover=3, max_hold_steps=None):
        self.home = np.asarray(home, float)
        self.xy, self.z, self.age_steps = xy_mm / 1000, z_mm / 1000, age_steps
        self.hold_steps, self.resume, self.resume_steps, self.max_recover = hold_steps, resume_mm / 1000, resume_steps, max_recover
        self.max_hold = max_hold_steps      # give up if the cube is not back near the centre after this many hold steps
        self.mode, self.k, self.ok, self.recoveries, self.reason = 'run', 0, 0, 0, ''
        self.counts = {'not': 0, 'far': 0, 'low': 0}

    def bad(self, pos, age):
        d = pos - self.home
        if age > self.age_steps:
            return f'cube not seen for {age} steps'
        if np.hypot(d[0], d[1]) > self.xy:
            return f'cube {1000 * np.hypot(d[0], d[1]):.0f} mm from the palm centre'
        if d[2] < -self.z:
            return f'cube {-1000 * d[2]:.0f} mm low'
        return ''

    def update(self, pos, age):
        """Call once per control step with the latest tracked cube position and its age (steps since a fresh pose).
        Returns 'run' (policy acts), 'hold' (send the rest action), 'resume' (policy acts again: re-plan the subgoal)
        or 'give_up'."""
        if self.mode == 'run':
            r = self.bad(pos, age)
            if not r:
                return 'run'
            self.recoveries += 1
            self.reason = r
            self.counts[r.split()[1] if r.startswith('cube not') else ('low' if r.endswith('low') else 'far')] += 1
            if self.recoveries > self.max_recover:
                self.mode = 'given_up'
                return 'give_up'
            self.mode, self.k, self.ok = 'hold', 0, 0
            return 'hold'
        if self.mode == 'given_up':
            return 'give_up'
        self.k += 1
        d = pos - self.home
        near = age <= self.age_steps and np.hypot(d[0], d[1]) < self.resume and d[2] > -self.z
        self.ok = self.ok + 1 if near else 0
        if self.k >= self.hold_steps and self.ok >= self.resume_steps:
            self.mode = 'run'
            return 'resume'
        if self.max_hold is not None and self.k >= self.max_hold:
            self.mode, self.reason = 'given_up', self.reason + '; not back in the cup after holding'
            return 'give_up'
        return 'hold'


def load_constants(path=ASSETS / 'deploy_constants.json'):
    return json.loads(Path(path).read_text())
