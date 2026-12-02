"""Batched MuJoCo Warp hand environment shared by all tasks.

One policy step = `substeps` physics steps; the servo model updates the actuator setpoints before
every physics step. Physical parameters that real2sim did not measure are randomized per world at
reset (scaled by `randomize` in [0, 1]); measured ones keep their measured spread.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from .params import HandParams, UNMEASURED
from .scene import SceneConfig, build, rest_pose
from .servo import ServoModel


@dataclass
class EnvConfig:
    num_worlds: int = 4096
    substeps: int = 10                 # 10 x 5 ms = 50 ms -> 20 Hz policy
    randomize: float = 1.0
    seed: int = 0
    nconmax: int | None = None         # per-world contact budget (None: automatic)
    njmax: int = 320
    action_delta: float = .08          # rad per policy step (servo peak ~3.5 rad/s = .17 rad/step)
    obs_joint_noise: float = .008      # rad, white noise on encoder readings
    servo_delay_s: float | None = None # evaluation override of the nominal servo delay (None: real2sim 45 ms)
    force_scale: dict | None = None    # per-joint multiplier on the force limit, e.g. from the servo torque-limit registers
    force_joint_spread: float = 1.0    # <1: each joint's force limit is also scaled by an independent log-uniform factor in [spread, 1]
    force_range: tuple | None = None   # override of the randomisation range of the force limit (N m), e.g. (0.15, 1.2)
    skin_friction_range: tuple | None = None   # per-part friction: silicone skin geoms (log-uniform) ...
    bone_friction_range: tuple | None = None   # ... and PLA bone geoms; the cube is set low so the hand part decides
    # mapping (ticks<->rad) error that shifts commands as well as readings, as on the real hand; off = readings only
    servo_stall: bool = False           # servo cannot wind up past joint + force_limit/kp (blocked finger stalls it)
    stall_factor: float = 1.0
    map_err_consistent: bool = False
    map_err_scale: float = 1.0          # multiplies the per-joint offset/scale randomization half-widths
    kp_range: tuple | None = None      # override of the joint stiffness randomisation range (N m/rad): tendon compliance
    encoder_servo_side: bool = False   # policy reads the servo shaft (as the real encoders), not the finger joint angle
    backlash_extra_deg: float = 0.0    # extra servo-to-finger free play, U(0, x) deg per joint and episode (loose tendons)
    servo_limits_json: str = ""       # joint mapping json: its usable ticks (minus 20) also limit the simulated servos
    scene: SceneConfig = field(default_factory=SceneConfig)


def quat_mul(a, b):
    w = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdim=True)
    v = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + torch.cross(a[..., 1:], b[..., 1:], dim=-1)
    return torch.cat((w, v), -1)


def quat_conj(q):
    return q * q.new_tensor([1, -1, -1, -1])


def quat_angle(q):
    return 2 * torch.atan2(q[..., 1:].norm(dim=-1), q[..., 0].abs())


def quat_to_mat6(q):
    """First two columns of the rotation matrix (continuous 6D representation)."""
    w, x, y, z = q.unbind(-1)
    c0 = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), -1)
    c1 = torch.stack((2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)), -1)
    return torch.cat((c0, c1), -1)


def axis_angle_quat(axis, angle):
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return torch.cat((torch.cos(angle / 2)[..., None], axis * torch.sin(angle / 2)[..., None]), -1)


def random_quat(n, device, generator=None):
    u = torch.rand(n, 3, device=device, generator=generator)
    a, b, c = u.unbind(-1)
    return torch.stack((torch.sqrt(1 - a) * torch.sin(2 * math.pi * b), torch.sqrt(1 - a) * torch.cos(2 * math.pi * b),
                        torch.sqrt(a) * torch.sin(2 * math.pi * c), torch.sqrt(a) * torch.cos(2 * math.pi * c)), -1)


class WarpHandEnv:
    def __init__(self, params: HandParams, cfg: EnvConfig, device='cuda'):
        self.p, self.cfg, self.device = params, cfg, device
        self.n = cfg.num_worlds
        self.gen = torch.Generator(device=device); self.gen.manual_seed(cfg.seed)
        self.m, self.info = build(params, cfg.scene)
        self.dt = self.m.opt.timestep * cfg.substeps
        cpu = mujoco.MjData(self.m)
        self.rest = torch.tensor(rest_pose('cupped'), device=device, dtype=torch.float32)
        cpu.qpos[self.info.q] = rest_pose('cupped'); cpu.ctrl[self.info.act] = rest_pose('cupped')
        mujoco.mj_forward(self.m, cpu)
        self.cpu = cpu
        wp.init()
        wp.set_device('cuda:0')
        self.stream = wp.stream_from_torch(torch.cuda.current_stream())
        fields = ('body_mass', 'body_subtreemass', 'body_inertia', 'geom_friction', 'dof_damping', 'dof_armature', 'dof_frictionloss',
                  'actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange')
        with wp.ScopedStream(self.stream):
            self.wm = mjw.put_model(self.m, {f: self.n for f in fields})
            try:   # solver-limit notices are expected occasionally; contact overflow is checked separately
                self.wm.opt.warn_overflow = 0
            except Exception:
                pass
            self.wd = mjw.put_data(self.m, cpu, nworld=self.n, nconmax=cfg.nconmax, njmax=cfg.njmax)
            mjw.step(self.wm, self.wd)
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                mjw.step(self.wm, self.wd)
            self.graph = cap.graph
        T = wp.to_torch
        self.q, self.v, self.ctrl = T(self.wd.qpos), T(self.wd.qvel), T(self.wd.ctrl)
        self.qacc_ws, self.time = T(self.wd.qacc_warmstart), T(self.wd.time)
        self.mass, self.inertia = T(self.wm.body_mass), T(self.wm.body_inertia)
        self.subtreemass = T(self.wm.body_subtreemass)   # must follow body_mass (Warp divides the subtree COM by it)
        self.friction = T(self.wm.geom_friction)
        self.damp, self.arm, self.floss = T(self.wm.dof_damping), T(self.wm.dof_armature), T(self.wm.dof_frictionloss)
        self.gain, self.bias, self.frange = T(self.wm.actuator_gainprm), T(self.wm.actuator_biasprm), T(self.wm.actuator_forcerange)
        self.nom = dict(mass=self.mass.clone(), inertia=self.inertia.clone(), subtreemass=self.subtreemass.clone())
        i = self.info
        self.qi = torch.as_tensor(i.q, device=device); self.vi = torch.as_tensor(i.v, device=device)
        self.ai = torch.as_tensor(i.act, device=device)
        self.lo = torch.as_tensor(params.lower, device=device, dtype=torch.float32)
        self.hi = torch.as_tensor(params.upper, device=device, dtype=torch.float32)
        self.J = len(params.joints)
        fs = cfg.force_scale or {}
        unknown = set(fs) - set(params.joints)
        assert not unknown, f'force_scale: unknown joints {unknown}'
        self.force_scale = torch.tensor([float(fs.get(j, 1.0)) for j in params.joints], device=device)
        self.servo = ServoModel(self.n, params, self.m.opt.timestep, device, cfg.randomize, self.gen)
        self.servo.extra_bw = math.radians(cfg.backlash_extra_deg) * cfg.randomize
        if cfg.servo_limits_json:
            import json as _json
            mp = {j["joint"].replace("right_", ""): j for j in _json.loads(open(cfg.servo_limits_json).read())["joints"]}
            lo_, hi_ = [], []
            for jn in params.joints:
                mj = mp[jn.replace("right_", "")]
                t0, t1 = min(mj["usable_ticks"]) + 20, max(mj["usable_ticks"]) - 20
                r_ = sorted([mj["rad_per_tick"] * t0 + mj["offset_rad"], mj["rad_per_tick"] * t1 + mj["offset_rad"]])
                lo_.append(r_[0]); hi_.append(r_[1])
            self.servo.lo = torch.maximum(self.servo.lo, torch.as_tensor(lo_, device=device, dtype=torch.float32))
            self.servo.hi = torch.minimum(self.servo.hi, torch.as_tensor(hi_, device=device, dtype=torch.float32))
        if cfg.servo_delay_s is not None:
            self.servo.delay_nom = cfg.servo_delay_s
            self.servo.sample(torch.arange(self.n, device=device))
        self.coll_geoms = torch.as_tensor([g for g in range(self.m.ngeom) if self.m.geom_contype[g]], device=device)
        _skin = [g for g in range(self.m.ngeom) if self.m.geom_contype[g] and self.m.geom_type[g] == 7
                 and '_skin' in self.m.mesh(self.m.geom_dataid[g]).name]
        _obj = set(self.info.ogeoms.tolist()) if len(self.info.ogeoms) else set()
        _bone = [g for g in range(self.m.ngeom) if self.m.geom_contype[g] and g not in _skin and g not in _obj
                 and self.m.geom_bodyid[g] != 0]
        self.skin_geoms = torch.as_tensor(_skin, device=device, dtype=torch.long)
        self.bone_geoms = torch.as_tensor(_bone, device=device, dtype=torch.long)
        self.obj_geoms = torch.as_tensor(sorted(_obj), device=device, dtype=torch.long)
        self.finger_of_geom = torch.as_tensor(i.finger_of_geom, device=device)
        self.is_object_geom = torch.zeros(self.m.ngeom, dtype=torch.bool, device=device)
        if len(i.ogeoms):
            self.is_object_geom[torch.as_tensor(i.ogeoms, device=device)] = True
        self.contact_rows = torch.arange(self.wd.contact.dist.shape[0], device=device)
        # Per-world physical parameters (critic inputs) and encoder errors (actor sees them only through readings)
        self.phys = torch.zeros(self.n, 6, device=device)
        self.enc_off = torch.zeros(self.n, self.J, device=device); self.enc_scale = torch.ones(self.n, self.J, device=device)
        self.target = self.rest.expand(self.n, -1).clone()
        self.nonfinite_count = 0

    # ---------- randomization ----------
    def sync_subtreemass(self, ids=None):
        """Keep body_subtreemass consistent with a randomized object body_mass (object body and its ancestors)."""
        b = self.info.obody
        if b < 0:
            return
        ids = slice(None) if ids is None else ids
        delta = self.mass[ids, b] - self.nom['mass'][0, b]
        k = b
        while True:
            self.subtreemass[ids, k] = self.nom['subtreemass'][0, k] + delta
            if k == 0:
                break
            k = int(self.m.body_parentid[k])

    def _logu(self, m, lo, hi, nominal):
        r = self.cfg.randomize
        lo_r, hi_r = nominal * (lo / nominal) ** r, nominal * (hi / nominal) ** r
        u = torch.rand(m, device=self.device, generator=self.gen)
        return torch.exp(math.log(lo_r) + u * (math.log(hi_r) - math.log(lo_r)))

    def randomize_physics(self, ids):
        m = len(ids)
        U = UNMEASURED
        sc = self.cfg.scene
        kp = self._logu(m, *(self.cfg.kp_range or U['kp_nm_per_rad']['range']), sc.kp)
        fl = self._logu(m, *(self.cfg.force_range or U['force_limit_nm']['range']), sc.force_limit)
        dm = self._logu(m, *U['joint_damping']['range'], sc.damping)
        ar = self._logu(m, *U['joint_armature']['range'], sc.armature)
        fr = self._logu(m, *U['joint_frictionloss']['range'], sc.frictionloss)
        mu = self._logu(m, *U['object_friction']['range'], sc.friction)
        mr = self._logu(m, *U['object_mass_rel']['range'], 1.0)
        a, v = self.ai, self.vi
        self.gain[ids[:, None], a[None], 0] = kp[:, None]
        self.bias[ids[:, None], a[None], 1] = -kp[:, None]
        js = self.force_scale[None].expand(m, -1)
        if self.cfg.force_joint_spread < 1.0 and self.cfg.randomize > 0:
            lo_ = math.log(self.cfg.force_joint_spread) * self.cfg.randomize
            js = js * torch.exp(lo_ * torch.rand(m, self.J, device=self.device, generator=self.gen))
        self.frange[ids[:, None], a[None], 0] = -fl[:, None] * js
        self.frange[ids[:, None], a[None], 1] = fl[:, None] * js
        self.damp[ids[:, None], v[None]] = dm[:, None]
        self.arm[ids[:, None], v[None]] = ar[:, None]
        self.floss[ids[:, None], v[None]] = fr[:, None]
        # MuJoCo takes the max friction of the two geoms: set hand and object geoms together.
        self.friction[ids[:, None], self.coll_geoms[None], 0] = mu[:, None]
        if self.cfg.skin_friction_range and len(self.skin_geoms):
            mu_s = self._logu(m, *self.cfg.skin_friction_range, float(sum(self.cfg.skin_friction_range)) / 2)
            mu_b = self._logu(m, *self.cfg.bone_friction_range, float(sum(self.cfg.bone_friction_range)) / 2)
            self.friction[ids[:, None], self.skin_geoms[None], 0] = mu_s[:, None]
            self.friction[ids[:, None], self.bone_geoms[None], 0] = mu_b[:, None]
            if len(self.obj_geoms):
                self.friction[ids[:, None], self.obj_geoms[None], 0] = 0.05
            mu = mu_s
        if self.info.obody >= 0:
            b = self.info.obody
            self.mass[ids, b] = self.nom['mass'][0, b] * mr
            self.inertia[ids, b] = self.nom['inertia'][0, b] * mr[:, None]
            self.sync_subtreemass(ids)
        self.phys[ids] = torch.stack((kp / 8, fl / .3, mu, mr, dm / .03,
                                      self.servo.k[ids].float() * self.m.opt.timestep / .045), -1)
        r = self.cfg.randomize
        po = torch.as_tensor(self.p.encoder_offset_rad, device=self.device, dtype=torch.float32)
        ps = torch.as_tensor(self.p.encoder_scale_rel, device=self.device, dtype=torch.float32)
        r_ = r * self.cfg.map_err_scale
        self.enc_off[ids] = r_ * po * (2 * torch.rand(m, self.J, device=self.device, generator=self.gen) - 1)
        self.enc_scale[ids] = 1 + r_ * ps * (2 * torch.rand(m, self.J, device=self.device, generator=self.gen) - 1)

    # ---------- physics ----------
    def set_state(self, ids, qpos, qvel, joint_target):
        self.q[ids] = qpos; self.v[ids] = qvel
        self.qacc_ws[ids] = 0; self.time[ids] = 0
        self.servo.reset(ids, joint_target)
        self.target[ids] = joint_target
        self.ctrl[ids[:, None], self.ai[None]] = joint_target

    def physics(self):
        if self.cfg.map_err_consistent:   # the policy's target is in its (mis-mapped) frame
            self.servo.command((self.target - self.enc_off) / self.enc_scale)
        else:
            self.servo.command(self.target)
        with wp.ScopedStream(self.stream):
            if self.cfg.servo_stall:
                dmax = self.cfg.stall_factor * self.frange[:, self.ai, 1] / self.gain[:, self.ai, 0].clamp_min(1e-3) + .01
            for _ in range(self.cfg.substeps):
                self.ctrl[:, self.ai] = (self.servo.substep(self.joint_pos(), dmax) if self.cfg.servo_stall
                                         else self.servo.substep())
                wp.capture_launch(self.graph)
        bad = ~(torch.isfinite(self.q).all(-1) & torch.isfinite(self.v).all(-1))
        if bool(bad.any()):   # tasks treat these worlds as failed and reset them
            self.nonfinite_count += int(bad.sum())

    def joint_pos(self):
        return self.q[:, self.qi]

    def encoder(self):
        """What the policy reads: mapping error (offset/scale) + white noise."""
        q = self.servo.y.clamp(self.servo.lo, self.servo.hi) if self.cfg.encoder_servo_side else self.joint_pos()
        noise = self.cfg.obs_joint_noise * self.cfg.randomize * torch.randn(q.shape, device=self.device, generator=self.gen)
        return q * self.enc_scale + self.enc_off + noise

    def norm_joint(self, q):
        return 2 * (q - self.lo) / (self.hi - self.lo) - 1

    def touches(self, dist_tol=.001):
        """(n, 5) finger-object contact, (n,) palm-object contact."""
        geom = wp.to_torch(self.wd.contact.geom).long()
        world = wp.to_torch(self.wd.contact.worldid).long()
        dist = wp.to_torch(self.wd.contact.dist)
        nacon = wp.to_torch(self.wd.nacon)[0]
        valid = (self.contact_rows < nacon) & (dist < dist_tol)
        g0, g1 = geom[:, 0].clamp(0, self.m.ngeom - 1), geom[:, 1].clamp(0, self.m.ngeom - 1)
        obj0, obj1 = self.is_object_geom[g0], self.is_object_geom[g1]
        valid &= obj0 ^ obj1
        other = torch.where(obj0, g1, g0)
        finger = self.finger_of_geom[other]
        w = world.clamp(0, self.n - 1)
        out = torch.zeros(self.n * 6, device=self.device)
        slot = torch.where(finger >= 0, finger, torch.full_like(finger, 5))
        palm = torch.zeros(self.m.ngeom, dtype=torch.bool, device=self.device)
        if len(self.info.palm_geoms):
            palm[torch.as_tensor(self.info.palm_geoms, device=self.device)] = True
        keep = valid & ((finger >= 0) | palm[other])
        out.scatter_add_(0, w * 6 + slot, keep.float())
        out = out.reshape(self.n, 6) > 0
        return out[:, :5], out[:, 5]

    def overflow(self):
        return int((wp.to_torch(self.wd.nacon)[0] >= self.wd.contact.dist.shape[0]).item())

    def object_pose(self):
        o = self.info.oq
        return self.q[:, o:o + 3], self.q[:, o + 3:o + 7]

    def object_vel(self):
        o = self.info.ov
        return self.v[:, o:o + 3], self.v[:, o + 3:o + 6]
