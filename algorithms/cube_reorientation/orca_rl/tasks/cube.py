"""In-hand cube reorientation to a sequence of goal orientations (palm up).

Goal stages (curriculum):
  yaw90  - next goal = current goal rotated +-90 deg about the palm normal
  face24 - next goal = current goal rotated +-90 deg about a random world axis (24 face-aligned poses)
  random - uniformly random orientation
A goal counts as reached when the orientation error stays below `success_tol` for `hold_steps`
policy steps; a new goal is then drawn immediately (Dactyl / IsaacGymEnvs style). The episode
ends on a drop, after `max_successes`, or at the time limit.

Actor sees: encoder readings (with real2sim mapping errors), its own targets and last action, a
simulated tag-tracker cube pose (noise, latency, dropouts, with an age flag) and the goal.
Critic additionally sees the true cube state, finger contacts and the physical parameters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from ..env import (EnvConfig, WarpHandEnv, axis_angle_quat, quat_angle, quat_conj, quat_mul, quat_to_mat6,
                   random_quat)
from ..scene import PALM_CENTER, SceneConfig


@dataclass
class CubeConfig:
    env: EnvConfig = field(default_factory=lambda: EnvConfig(scene=SceneConfig(obj='cube'), nconmax=None))
    stage: str = 'yaw90'
    axis_probs: tuple = (1/3, 1/3, 1/3)   # face24: probability of a 90 deg turn about world x / y / z
    prim_probs: tuple = (.4, .3, .3)     # prim: roll toward the wrist (-y) / yaw +z / yaw -z
    success_tol: float = .4            # rad (Dactyl/DeXtreme real-robot threshold)
    hold_steps: int = 2
    horizon: int = 600                 # 30 s at 20 Hz
    max_successes: int = 50
    history: int = 3
    vis_bias_mm: tuple = (0.0, 0.0, 0.0)  # per-episode constant offset of the tracked cube position (camera calibration error)
    vis_bias_deg: float = 0.0             # ... and of its orientation
    start_xy_mm: float = 0.0           # settled-start cache: drop the cube at +-this offset (x, y) ...
    start_yaw_deg: float = 0.0         # ... and +-this yaw, so episodes do not all start from one pose
    start_passes: int = 2
    start_any_face: bool = False       # settled starts from any of the 24 face-aligned orientations (not only the model one)
    action_mode: str = 'delta'         # 'delta': target += action_delta*a ; 'abs': target -> EMA toward rest + a*half_range
    action_ema: float = .35            # abs mode: fraction of the way to the commanded pose per step
    # settle pauses (abs mode): after a success, with this probability the hand is driven to the rest pose (action 0)
    # for pause_steps so the cube falls back into the cup; the next move then starts from a settled cube, as on the
    # real hand. Paused steps are masked out of the policy loss (info["acted"] = False).
    pause_prob: float = 0.0
    pause_steps: tuple = (10, 30)
    # simulated tag tracker
    vis_delay_steps: tuple = (1, 3)    # 50-150 ms
    vis_pos_noise: float = .002
    vis_rot_noise: float = .05         # rad
    vis_dropout: float = .15
    # reward
    w_rot: float = .05
    w_progress: float = 4.0
    success_bonus: float = 25.0
    drop_penalty: float = 20.0
    w_pos: float = 100.0              # keep the cube over the palm centre (real wrist base height unknown)
    w_action_rate: float = .02
    w_barrier: float = 0.0             # per cm of horizontal offset beyond barrier_radius (0 = off)
    barrier_radius: float = .025
    w_joint_vel: float = .0005
    # no-toss (real hand cannot repeat sim tosses): cube height above home beyond lift_free (per cm), spin beyond angvel_free
    w_lift: float = 0.0
    lift_free: float = .013
    w_obj_angvel: float = 0.0
    angvel_free: float = 4.0
    max_step: float = 0.0              # abs mode: cap per-step target change (rad), like run.py --max-step; 0 = off


class CubeReorientEnv:
    def __init__(self, params, cfg: CubeConfig, device='cuda'):
        self.cfg = cfg
        self.e = WarpHandEnv(params, cfg.env, device)
        e = self.e
        self.n, self.device, self.J = e.n, device, e.J
        self.size = cfg.env.scene.cube_size
        self.home = torch.tensor([PALM_CENTER[0], PALM_CENTER[1], e.info.palm_top + self.size / 2 + .002],
                                 device=device, dtype=torch.float32)
        n, J = self.n, self.J
        z = lambda *s: torch.zeros(*s, device=device)
        self.goal = z(n, 4); self.goal[:, 0] = 1
        self.last_action = z(n, J); self.steps = torch.zeros(n, dtype=torch.long, device=device)
        self.hold = torch.zeros(n, dtype=torch.long, device=device); self.successes = z(n)
        self.pause = torch.zeros(n, dtype=torch.long, device=device)
        self.prev_dist = z(n)
        K = cfg.vis_delay_steps[1] + 1
        self.vis_buf = z(K, n, 7); self.vis_idx = 0
        self.vis_bias_p = z(n, 3); self.vis_bias_q = torch.zeros(n, 4, device=self.device); self.vis_bias_q[:, 0] = 1
        self.vis_k = torch.ones(n, dtype=torch.long, device=device)
        self.vis_obs = z(n, 7); self.vis_age = z(n)
        self.frame_dim = 3 * J + 3 + 6 + 1 + 6 + 6
        self.hist = z(n, cfg.history, self.frame_dim)
        self.actor_dim = cfg.history * self.frame_dim
        self.critic_dim = self.actor_dim + 3 + 6 + 3 + 3 + 1 + 5 + 1 + e.phys.shape[1]
        self.action_dim = J
        self.axis_probs = torch.tensor(cfg.axis_probs, device=device, dtype=torch.float32)
        self.prim_probs = torch.tensor(cfg.prim_probs, device=device, dtype=torch.float32)
        self.ep = dict(successes=[], length=[], dropped=[])
        self.cache = None
        self.cache = self._settled_cache(passes=cfg.start_passes)
        self.reset(torch.arange(n, device=device))

    # ---------- goals ----------
    def _aligned_random(self, m):
        """One of the 24 face-aligned orientations."""
        axes = torch.eye(3, device=self.device)
        q = torch.zeros(m, 4, device=self.device); q[:, 0] = 1
        for _ in range(4):
            ax = axes[torch.randint(3, (m,), device=self.device, generator=self.e.gen)]
            k = torch.randint(4, (m,), device=self.device, generator=self.e.gen).float()
            q = quat_mul(axis_angle_quat(ax, k * math.pi / 2), q)
        return q

    def _snap_aligned(self, quat):
        """Nearest of the 24 face-aligned orientations (used as the reference for face24 goals)."""
        if not hasattr(self, '_aligned24'):
            cand = self._aligned_random(4096)
            keep = [cand[0]]
            for q in cand[1:]:
                if (torch.stack(keep) @ q).abs().max() < .999:   # q and -q are the same rotation
                    keep.append(q)
            self._aligned24 = torch.stack(keep)
            assert self._aligned24.shape[0] == 24, self._aligned24.shape
        dots = (quat @ self._aligned24.T).abs()
        return self._aligned24[dots.argmax(-1)]

    def _next_goal(self, ids, current):
        m = len(ids)
        st = self.cfg.stage
        if st == 'random':
            return random_quat(m, self.device, self.e.gen)
        sign = torch.where(torch.rand(m, device=self.device, generator=self.e.gen) < .5, -1., 1.)
        if not hasattr(self, 'goal_sign'):
            self.goal_sign = torch.zeros(self.n, device=self.device)
        self.goal_sign[ids] = sign
        if not hasattr(self, 'goal_axis'):
            self.goal_axis = torch.full((self.n,), 2, dtype=torch.long, device=self.device)
        if st == 'prim':
            k = torch.multinomial(self.prim_probs.expand(m, 3), 1, generator=self.e.gen).squeeze(-1)
            sign = torch.where(k == 0, -1., torch.where(k == 1, 1., -1.))
            self.goal_sign[ids] = sign
            axis_idx = torch.where(k == 0, 1, 2)
            self.goal_axis[ids] = axis_idx
            ax = torch.eye(3, device=self.device)[axis_idx]
            return quat_mul(axis_angle_quat(ax, sign * math.pi / 2), current)
        if st == 'yaw90':
            ax = torch.tensor([0., 0., 1.], device=self.device).expand(m, 3)
            self.goal_axis[ids] = 2
        else:
            k = torch.multinomial(self.axis_probs.expand(m, 3), 1, generator=self.e.gen).squeeze(-1)
            self.goal_axis[ids] = k
            ax = torch.eye(3, device=self.device)[k]
        return quat_mul(axis_angle_quat(ax, sign * math.pi / 2), current)

    # ---------- reset ----------
    def _settled_cache(self, passes=2, settle_steps=20):
        """Place the cube, hold the hand still for 1 s, keep states where it rests on the hand."""
        e = self.e
        keep = {k: [] for k in ('qpos', 'qvel', 'target')}
        all_ids = torch.arange(self.n, device=self.device)
        o, ov = e.info.oq, e.info.ov
        drop = e.q[:, o:o + 7].clone()
        for _ in range(passes):
            self._place(all_ids)
            c = self.cfg
            if c.start_xy_mm > 0 or c.start_yaw_deg > 0:
                g = e.gen
                dxy = (2 * torch.rand(self.n, 2, device=self.device, generator=g) - 1) * c.start_xy_mm / 1000
                yaw = (2 * torch.rand(self.n, device=self.device, generator=g) - 1) * math.radians(c.start_yaw_deg)
                e.q[:, o:o + 7] = drop
                e.q[:, o:o + 2] += dxy
                qy = torch.stack((torch.cos(yaw / 2), 0 * yaw, 0 * yaw, torch.sin(yaw / 2)), -1)
                e.q[:, o + 3:o + 7] = quat_mul(qy, self._aligned_random(self.n)) if c.start_any_face else qy
                e.v[:, ov:ov + 6] = 0
            for _ in range(settle_steps):
                e.physics()
            pos, _ = e.object_pose()
            lin, ang = e.object_vel()
            ok = ((pos[:, 2] > e.info.palm_top) & ((pos[:, :2] - self.home[:2]).norm(dim=-1) < .05)
                  & (lin.norm(dim=-1) < .02) & (ang.norm(dim=-1) < .3) & torch.isfinite(e.q).all(-1))
            keep['qpos'].append(e.q[ok].clone()); keep['qvel'].append(e.v[ok].clone() * 0)
            keep['target'].append(e.target[ok].clone())
        cache = {k: torch.cat(v) for k, v in keep.items()}
        self.cache_info = dict(size=int(cache['qpos'].shape[0]), tried=passes * self.n)
        if cache['qpos'].shape[0] < 64:
            raise RuntimeError(f'only {cache["qpos"].shape[0]} settled starts: check the scene')
        return cache

    def _place(self, ids):
        """Unsettled placement: cube above the palm centre, hand in the cupped rest pose."""
        e, m = self.e, len(ids)
        if self.cache is None:
            return
        e.randomize_physics(ids)
        pick = torch.randint(self.cache['qpos'].shape[0], (m,), device=self.device, generator=e.gen)
        e.set_state(ids, self.cache['qpos'][pick], self.cache['qvel'][pick], self.cache['target'][pick])
        pos, quat = e.object_pose()
        pos, quat = pos[ids], quat[ids]
        if self.cfg.stage in ('face24', 'prim'):
            quat = self._snap_aligned(quat)   # goals chain from the nearest face-aligned pose

    def reset(self, ids):
        if len(ids) == 0:
            return
        e, m = self.e, len(ids)
        if self.cache is None:
            return
        e.randomize_physics(ids)
        pick = torch.randint(self.cache['qpos'].shape[0], (m,), device=self.device, generator=e.gen)
        e.set_state(ids, self.cache['qpos'][pick], self.cache['qvel'][pick], self.cache['target'][pick])
        pos, quat = e.object_pose()
        pos, quat = pos[ids], quat[ids]
        if self.cfg.stage in ('face24', 'prim'):
            quat = self._snap_aligned(quat)   # goals chain from the nearest face-aligned pose
        self.goal[ids] = self._next_goal(ids, quat)
        self.last_action[ids] = 0; self.steps[ids] = 0; self.hold[ids] = 0; self.successes[ids] = 0; self.pause[ids] = 0
        self.prev_dist[ids] = quat_angle(quat_mul(self.goal[ids], quat_conj(quat)))
        c_ = self.cfg; g_ = e.gen
        if any(c_.vis_bias_mm) or c_.vis_bias_deg:
            bmm = torch.as_tensor(c_.vis_bias_mm, device=self.device, dtype=torch.float32) / 1000
            self.vis_bias_p[ids] = (2 * torch.rand(m, 3, device=self.device, generator=g_) - 1) * bmm * e.cfg.randomize
            ax_ = torch.randn(m, 3, device=self.device, generator=g_)
            an_ = torch.rand(m, device=self.device, generator=g_) * math.radians(c_.vis_bias_deg) * e.cfg.randomize
            self.vis_bias_q[ids] = axis_angle_quat(ax_, an_)
        pose7 = torch.cat((pos + self.vis_bias_p[ids], quat_mul(self.vis_bias_q[ids], quat)), -1)
        self.vis_buf[:, ids] = pose7; self.vis_obs[ids] = pose7; self.vis_age[ids] = 0
        lo, hi = self.cfg.vis_delay_steps
        self.vis_k[ids] = torch.randint(lo, hi + 1, (m,), device=self.device, generator=e.gen)
        self.hist[ids] = self._frame()[ids, None].expand(-1, self.cfg.history, -1)

    # ---------- observations ----------
    def _vision(self):
        """Tag-tracker estimate: delayed, noisy, sometimes missing (hold last, age grows)."""
        e, c = self.e, self.cfg
        pos, quat = e.object_pose()
        K = self.vis_buf.shape[0]
        self.vis_buf[self.vis_idx % K] = torch.cat((pos + self.vis_bias_p, quat_mul(self.vis_bias_q, quat)), -1)
        delayed = self.vis_buf[(self.vis_idx - self.vis_k) % K, torch.arange(self.n, device=self.device)]
        self.vis_idx += 1
        r = e.cfg.randomize
        npos = delayed[:, :3] + r * c.vis_pos_noise * torch.randn(self.n, 3, device=self.device, generator=e.gen)
        ax = torch.randn(self.n, 3, device=self.device, generator=e.gen)
        ang = r * c.vis_rot_noise * torch.randn(self.n, device=self.device, generator=e.gen)
        nquat = quat_mul(axis_angle_quat(ax, ang), delayed[:, 3:])
        seen = torch.rand(self.n, device=self.device, generator=e.gen) >= r * c.vis_dropout
        self.vis_obs = torch.where(seen[:, None], torch.cat((npos, nquat), -1), self.vis_obs)
        self.vis_age = torch.where(seen, torch.zeros_like(self.vis_age), self.vis_age + 1)

    def _frame(self):
        e = self.e
        q = e.norm_joint(e.encoder())
        tgt = e.norm_joint(e.target)
        opos = (self.vis_obs[:, :3] - self.home) * 20
        oq = self.vis_obs[:, 3:]
        rel = quat_mul(self.goal, quat_conj(oq))
        return torch.cat((q, tgt, self.last_action, opos, quat_to_mat6(oq), (self.vis_age / 5).clamp(0, 2)[:, None],
                          quat_to_mat6(self.goal), quat_to_mat6(rel)), -1)

    def obs(self):
        e = self.e
        actor = self.hist.flatten(1)
        pos, quat = e.object_pose()
        lin, ang = e.object_vel()
        dist = quat_angle(quat_mul(self.goal, quat_conj(quat)))
        touch, palm = e.touches()
        critic = torch.cat((actor, (pos - self.home) * 20, quat_to_mat6(quat), lin.clamp(-2, 2), (ang / 5).clamp(-3, 3),
                            dist[:, None], touch.float(), palm.float()[:, None], e.phys), -1)
        clean = lambda x: torch.nan_to_num(x, nan=0., posinf=0., neginf=0.).clamp(-50, 50)
        return clean(actor), clean(critic)

    # ---------- step ----------
    def step(self, action):
        e, c = self.e, self.cfg
        a = action.clamp(-1, 1)
        paused = self.pause > 0
        if c.pause_prob > 0:
            a = torch.where(paused[:, None], torch.zeros_like(a), a)    # rest pose; the policy sees last_action = 0
        if c.action_mode == 'abs':
            desired = e.rest + a * .5 * (e.hi - e.lo)     # a = 0 -> the cupped rest pose
            step_ = c.action_ema * (desired - e.target)
            if c.max_step > 0:
                step_ = step_.clamp(-c.max_step, c.max_step)
            e.target = (e.target + step_).clamp(e.lo, e.hi)
        else:
            e.target = (e.target + e.cfg.action_delta * a).clamp(e.lo, e.hi)
        e.physics()
        pos, quat = e.object_pose()
        lin, ang = e.object_vel()
        dist = quat_angle(quat_mul(self.goal, quat_conj(quat)))
        offset = (pos - self.home)
        dropped = (pos[:, 2] < e.info.palm_top - .02) | (offset[:, :2].norm(dim=-1) > .09)
        finite = torch.isfinite(e.q).all(-1) & torch.isfinite(e.v).all(-1)
        dropped |= ~finite
        self.hold = torch.where(dist < c.success_tol, self.hold + 1, torch.zeros_like(self.hold))
        self.hold = torch.where(paused, torch.zeros_like(self.hold), self.hold)
        success = (self.hold >= c.hold_steps) & ~dropped & ~paused
        jv = e.v[:, e.vi]
        reward = (c.w_rot / (dist + .1)
                  + c.w_progress * (self.prev_dist - dist).clamp(-.3, .3)
                  + c.success_bonus * success.float()
                  - c.drop_penalty * dropped.float()
                  - c.w_pos * offset.square().sum(-1)
                  - c.w_barrier * 100 * (offset[:, :2].norm(dim=-1) - c.barrier_radius).clamp_min(0)
                  - c.w_action_rate * (a - self.last_action).square().sum(-1)
                  - c.w_joint_vel * jv.square().sum(-1)
                  - c.w_lift * 100 * (offset[:, 2] - c.lift_free).clamp_min(0)
                  - c.w_obj_angvel * (ang.norm(dim=-1) - c.angvel_free).clamp_min(0).square())
        reward = torch.nan_to_num(reward, nan=-c.drop_penalty, posinf=0., neginf=-c.drop_penalty)
        # new goals for successes
        sid = success.nonzero().flatten()
        if len(sid):
            self.goal[sid] = self._next_goal(sid, self.goal[sid])
            self.hold[sid] = 0
            self.successes[sid] += 1
            if c.pause_prob > 0:
                lo_, hi_ = c.pause_steps
                go = torch.rand(len(sid), device=self.device, generator=e.gen) < c.pause_prob
                k_ = torch.randint(lo_, hi_ + 1, (len(sid),), device=self.device, generator=e.gen)
                self.pause[sid] = torch.where(go, k_, torch.zeros_like(k_))
        self.pause = torch.where(paused, self.pause - 1, self.pause)
        self.prev_dist = quat_angle(quat_mul(self.goal, quat_conj(quat)))
        self.last_action = a
        self.steps += 1
        timeout = (self.steps >= c.horizon) | (self.successes >= c.max_successes)
        done = dropped | timeout
        self._vision()
        self.hist = torch.roll(self.hist, 1, 1); self.hist[:, 0] = self._frame()
        final = self.obs()
        ids = done.nonzero().flatten()
        if len(ids):
            self.ep['successes'] += self.successes[ids].tolist()
            self.ep['length'] += self.steps[ids].tolist()
            self.ep['dropped'] += dropped[ids].float().tolist()
            for k in self.ep:
                self.ep[k] = self.ep[k][-2048:]
            self.reset(ids)
        info = dict(success=success, dropped=dropped, dist=dist, acted=~paused)
        return self.obs(), reward, done, timeout & ~dropped, final, info

    def episode_stats(self):
        if not self.ep['length']:
            return {}
        s = np.array(self.ep['successes']); l = np.array(self.ep['length']); d = np.array(self.ep['dropped'])
        return dict(ep_successes_mean=float(s.mean()), ep_successes_max=float(s.max()),
                    ep_length_s=float(l.mean() * self.e.dt), drop_rate=float(d.mean()), episodes=len(s))
