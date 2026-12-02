import math

import numpy as np

from analyze import sine_fit, steps_metrics


def rows(t, tgt, pos):
    n = len(t)
    return np.column_stack([t, t, tgt, pos, np.zeros(n), np.full(n, 50.0), np.full(n, 12.0)])


def test_step_metrics_dead_time_and_speed():
    t = np.arange(0, 1.5, 0.001)
    tgt = np.where(t < 0.2, 1000.0, 2000.0)
    # 80 ms dead time, then 1900 ticks/s ramp
    pos = np.clip(1000 + 1900 * np.clip(t - 0.28, 0, None), 1000, 1998)
    (s,) = steps_metrics(rows(t, tgt, pos))
    assert abs(s["dead_ms"] - 80) <= 2
    assert abs(s["vpeak"] - 1900) <= 20
    assert s["final_err"] == -2.0


def test_sine_fit_gain_and_lag():
    t = np.arange(0, 2.0, 0.001)
    f, lag = 2.0, 0.1
    tgt = 1000 + 60 * np.sin(2 * math.pi * f * t)
    pos = 1000 + 0.8 * 60 * np.sin(2 * math.pi * f * (t - lag))
    r = sine_fit(rows(t, tgt, pos), f)
    assert abs(r["gain"] - 0.8) < 1e-3
    assert abs(r["lag_ms"] - 100) < 1
