"""Batched STS3215 servo model (torch, GPU), updated every physics substep.

Measured by real2sim (unloaded): policy target -> pure delay (45 ms, 30-70) -> firmware trapezoid
(accel cap 5000 ticks/s^2, peak ~1900 ticks/s) -> settles within a few ticks (deadband) with ~5 ticks
of direction-dependent backlash between servo and finger. The output is the setpoint of a stiff
MuJoCo position actuator whose force limit stands in for the (unmeasured) servo torque limit.
"""
from __future__ import annotations

import math

import torch

from .params import HandParams


class ServoModel:
    def __init__(self, n: int, params: HandParams, dt: float, device='cuda', randomize: float = 1.0,
                 generator: torch.Generator | None = None):
        self.n, self.dt, self.device = n, dt, device
        self.r = float(randomize)
        self.g = generator
        J = len(params.joints)
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        self.nom_acc, self.nom_vmax = t(params.accel), t(params.vmax)
        self.nom_db, self.nom_bl = t(params.deadband), t(params.backlash)
        self.lo, self.hi = t(params.lower), t(params.upper)
        self.delay_nom = params.delay_s
        self.delay_range = params.delay_range_s
        self.accel_rel, self.vmax_rel = params.accel_rel, params.vmax_rel
        self.L = int(math.ceil(self.delay_range[1] / dt)) + 2
        self.buf = torch.zeros(self.L, n, J, device=device)
        self.idx = 0
        self.k = torch.zeros(n, dtype=torch.long, device=device)
        self.acc = torch.zeros(n, J, device=device); self.vmax = torch.zeros_like(self.acc)
        self.bias = torch.zeros_like(self.acc); self.bw = torch.zeros_like(self.acc)
        self.p = torch.zeros_like(self.acc); self.v = torch.zeros_like(self.acc); self.y = torch.zeros_like(self.acc)
        self.cmd = torch.zeros_like(self.acc)
        self.arange = torch.arange(n, device=device)
        self.sample(torch.arange(n, device=device))

    def _u(self, shape, lo, hi):
        return lo + (hi - lo) * torch.rand(shape, device=self.device, generator=self.g)

    def sample(self, ids):
        """Draw per-episode servo parameters (randomize=0 gives the nominal measured model)."""
        m, J = len(ids), self.acc.shape[1]
        r = self.r
        if r > 0:
            d = self._u((m,), self.delay_nom + r * (self.delay_range[0] - self.delay_nom),
                        self.delay_nom + r * (self.delay_range[1] - self.delay_nom))
            self.acc[ids] = self.nom_acc * self._u((m, J), 1 - r * self.accel_rel, 1 + r * self.accel_rel)
            self.vmax[ids] = self.nom_vmax * self._u((m, J), 1 - r * self.vmax_rel, 1 + r * self.vmax_rel)
            self.bias[ids] = self.nom_db * self._u((m, J), -r, r)
            self.bw[ids] = self.nom_bl * self._u((m, J), 1 - .5 * r, 1 + .5 * r)
            if getattr(self, "extra_bw", 0.0) > 0:      # loose tendons: extra free play, U(0, extra) per joint
                self.bw[ids] = self.bw[ids] + self._u((m, J), 0.0, self.extra_bw)
        else:
            d = torch.full((m,), self.delay_nom, device=self.device)
            self.acc[ids] = self.nom_acc; self.vmax[ids] = self.nom_vmax
            self.bias[ids] = 0; self.bw[ids] = self.nom_bl
        self.k[ids] = torch.round(d / self.dt).long().clamp(0, self.L - 1)

    def reset(self, ids, q):
        """Servo state at rest at joint angles q (ids x J)."""
        self.sample(ids)
        self.p[ids] = q; self.v[ids] = 0; self.y[ids] = q; self.cmd[ids] = q
        self.buf[:, ids] = q

    def command(self, target):
        self.cmd = target.clamp(self.lo, self.hi)

    def substep(self, q=None, dmax=None):
        """Advance one physics substep; returns the actuator setpoint (n x J). With q (joint angles) and dmax, the
        motor cannot wind up more than dmax past the joint (a blocked finger stalls the servo: its torque limit can
        only stretch the tendon by force_limit / stiffness), as the real servo-side encoders show."""
        self.buf[self.idx % self.L] = self.cmd
        delayed = self.buf[(self.idx - self.k) % self.L, self.arange]
        self.idx += 1
        e = delayed + self.bias - self.p
        speed = torch.minimum(torch.minimum(self.vmax, torch.sqrt(2 * self.acc * e.abs())), e.abs() / self.dt)
        vdes = torch.sign(e) * speed
        dv = (vdes - self.v).clamp(-self.acc * self.dt, self.acc * self.dt)
        self.v = self.v + dv
        self.p = self.p + self.v * self.dt
        if q is not None:
            pc = torch.minimum(torch.maximum(self.p, q - dmax), q + dmax)
            self.v = torch.where(pc != self.p, torch.zeros_like(self.v), self.v)
            self.p = pc
        half = .5 * self.bw
        self.y = torch.minimum(torch.maximum(self.y, self.p - half), self.p + half)   # backlash play
        return self.y.clamp(self.lo, self.hi)
