import math

import numpy as np
import pytest

from hand_align.linmap import Layout, joint_angle, mapping_table, trapezoid, usable_ticks, xm_init


def test_layout_round_trip_and_linear_model():
    lay = Layout()
    tref = np.linspace(1000, 2500, 16)
    a0, b0 = np.linspace(-0.5, 0.5, 16), np.full(16, -0.002)
    xm = xm_init(lay, a0, b0)
    a, b = mapping_table(lay, xm)
    assert np.allclose(a, a0) and np.allclose(b, b0)
    ticks = tref + 100
    q = lay.A_of(ticks, tref) @ xm
    assert np.allclose(q, a0 + b0 * 100)


def test_hysteresis_term_only_on_the_down_joint():
    lay = Layout(hyst=True)
    A = lay.A_of(np.zeros(16), np.zeros(16), down_k=3)
    assert A[3, lay.e - 24 + 3] == 1.0
    assert A[:, lay.e - 24:].sum() == 1.0


def test_joint_angle_clips_to_model_range():
    e = {"rad_per_tick": 0.001, "offset_rad": 0.0, "mujoco_range_deg": [-10, 10]}
    assert joint_angle(e, 100) == pytest.approx(0.1)
    assert joint_angle(e, 1000) == pytest.approx(math.radians(10))
    assert joint_angle(e, 1000, clip=False) == pytest.approx(1.0)


def test_usable_ticks_is_the_intersection_with_the_model_range():
    # negative slope: 0 ticks -> +0.5 rad, 1000 ticks -> -0.5 rad; model allows [-0.2, 0.4]
    use = usable_ticks(-0.001, 0.5, (0, 1000), (-0.2, 0.4))
    assert use == [100, 700]


def test_trapezoid_profile_is_monotonic_and_reaches_the_target():
    for dist in (50, 400, 2000):
        ts = np.linspace(0, 3, 600)
        x = np.array([trapezoid(dist, t) for t in ts])
        assert np.all(np.diff(x) >= -1e-9)
        assert x[-1] == pytest.approx(dist)
    # long move cruises at the speed limit
    assert (trapezoid(2000, 0.6) - trapezoid(2000, 0.5)) / 0.1 == pytest.approx(1900, rel=1e-6)
