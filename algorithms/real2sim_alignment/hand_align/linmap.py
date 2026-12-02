"""The fitted quantity: one straight line per joint, q = a + b (ticks - t_ref), and its parameter layout.

Pure numpy (no rendering), so it is cheap to import and to test.
"""
import math

import numpy as np


class Layout:
    """Parameter vector: [camera poses 24 (4 slots x 6) | boundary bias 4 | a 16 | b 16 | hysteresis 16 (optional)].

    `a` is the angle at the reference ticks (rad), `b` the slope in rad per 1000 ticks (better conditioned).
    The boundary bias is a per-view constant added to every residual (observed outline dilated by beta px).
    """

    def __init__(self, hyst=False):
        c = 24
        self.beta = c
        c += 4
        self.a = c
        c += 16
        self.b = c
        c += 16
        self.hyst = hyst
        self.e = c if hyst else None
        c += 16 if hyst else 0
        self.P = c

    def A_of(self, ticks, tref, down_k=None):
        """q (16) = A @ x_map, x_map = parameters from index 24 on."""
        A = np.zeros((16, self.P - 24))
        dt = np.asarray(ticks, float) - tref
        for k in range(16):
            A[k, self.a - 24 + k] = 1.0
            A[k, self.b - 24 + k] = dt[k] / 1000.0
        if self.hyst and down_k is not None:
            A[down_k, self.e - 24 + down_k] = 1.0
        return A


def xm_init(lay, a0, b0):
    xm = np.zeros(lay.P - 24)
    xm[lay.a - 24:lay.a - 8] = a0
    xm[lay.b - 24:lay.b - 8] = np.asarray(b0) * 1000.0
    return xm


def mapping_table(lay, xm):
    """-> (a, b): angle at t_ref (rad) and slope (rad / tick) per joint."""
    return xm[lay.a - 24:lay.a - 8].copy(), xm[lay.b - 24:lay.b - 8] / 1000.0


def joint_angle(entry, ticks, clip=True):
    """Angle (rad) of one mapping entry {rad_per_tick, offset_rad, mujoco_range_deg} at the given ticks."""
    q = entry["rad_per_tick"] * ticks + entry["offset_rad"]
    if clip:
        lo, hi = (math.radians(x) for x in entry["mujoco_range_deg"])
        q = min(max(q, lo), hi)
    return q


def usable_ticks(rad_per_tick, offset_rad, saved_range, model_range_rad):
    """Intersection of the saved travel (ticks) with the ticks that map inside the model's joint range."""
    lo_t, hi_t = sorted(saved_range)
    ta, tb = sorted([(model_range_rad[0] - offset_rad) / rad_per_tick, (model_range_rad[1] - offset_rad) / rad_per_tick])
    return [int(round(max(lo_t, ta))), int(round(min(hi_t, tb)))]


def trapezoid(dist, tau, acc=5000.0, vmax=1900.0):
    """Distance covered after tau seconds by a servo move of |dist| ticks (measured STS3215 profile)."""
    if tau <= 0:
        return 0.0
    dist = abs(dist)
    t_acc = vmax / acc
    if dist < vmax * t_acc:
        t_half = math.sqrt(dist / acc)
        T = 2 * t_half
        if tau >= T:
            return dist
        return 0.5 * acc * tau ** 2 if tau < t_half else dist - 0.5 * acc * (T - tau) ** 2
    T = dist / vmax + t_acc
    if tau >= T:
        return dist
    if tau < t_acc:
        return 0.5 * acc * tau ** 2
    if tau < T - t_acc:
        return 0.5 * vmax * t_acc + vmax * (tau - t_acc)
    return dist - 0.5 * acc * (T - tau) ** 2
