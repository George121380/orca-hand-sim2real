"""Wrist servo (id 17) response test: small steps and sines around the current position, logged at the bus rate.
Fingers stay as they are (torque off). Remove the cube first and keep hands clear.
  python tools/wrist_response.py [--amp 100] [--tl 500]
Saves runs/wrist-<time>/wrist.npz and prints delay / rise time / steady error per step and gain / lag per sine."""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402
from cube_deploy.hand import WRIST_ID, ADDR_STATE, signed_magnitude  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--amp', type=int, default=100, help='step / sine amplitude in ticks (100 ticks = 8.8 deg)')
ap.add_argument('--tl', type=int, default=500, help='wrist torque limit register (1000 = 100 %%)')
ap.add_argument('--acc', type=int, default=0); ap.add_argument('--speed', type=int, default=0)
ap.add_argument('--limit', type=int, default=260, help='abort if the wrist leaves start +- this many ticks')
a = ap.parse_args()

const = R.load_constants()
hand = R.open_hand(const)
out = HERE / 'runs' / f'wrist-{time.strftime("%Y%m%d-%H%M%S")}'
out.mkdir(parents=True)


def read():
    got = hand._sync_read([WRIST_ID], ADDR_STATE, 15, wait=0.01)
    if WRIST_ID not in got:
        return None
    d, _ = got[WRIST_ID]
    if not 80 <= d[6] <= 140:      # implausible voltage byte = corrupted frame (as hand.read_state)
        return None
    return (signed_magnitude(int.from_bytes(d[0:2], 'little'), 15), signed_magnitude(int.from_bytes(d[4:6], 'little'), 10),
            int.from_bytes(d[13:15], 'little') * 6.5, d[7])


s0 = None
for _ in range(10):
    s0 = read()
    if s0:
        break
assert s0, 'wrist servo does not answer'
t0_ticks = s0[0]
A = a.amp
plan = [('hold', 0, 1.0)]
for k in (A // 2, A):
    plan += [('step', +k, 1.2), ('step', 0, 1.2), ('step', -k, 1.2), ('step', 0, 1.2)]
plan += [('sine', A * 0.6, f) for f in (0.5, 1.0, 2.0)] + [('step', 0, 1.0)]
print(f'wrist start {t0_ticks} ticks; amplitude {A} ticks ({A * 360 / 4096:.1f} deg); torque limit {a.tl}', flush=True)

T, G, P, L, C, SEG = [], [], [], [], [], []
hot = 0
try:
    hand.set_torque_limit([WRIST_ID], a.tl)
    hand.profile(WRIST_ID, t0_ticks, a.speed, a.acc)
    hand.torque_on([WRIST_ID])
    t_start = time.monotonic()
    for si, (kind, v, dur) in enumerate(plan):
        ts = time.monotonic(); last_goal = None
        while time.monotonic() - ts < (3.0 if kind == 'sine' else dur):     # sine entries: (amp, freq Hz), 3 s each
            tt = time.monotonic() - ts
            goal = t0_ticks + (int(round(v * math.sin(2 * math.pi * dur * tt))) if kind == 'sine' else v)
            if goal != last_goal:
                hand.profile(WRIST_ID, goal, a.speed, a.acc); last_goal = goal
            s = read()
            if s is None:
                continue
            T.append(time.monotonic() - t_start); G.append(goal); P.append(s[0]); L.append(s[1]); C.append(s[2]); SEG.append(si)
            if abs(s[0] - t0_ticks) > a.limit:
                raise RuntimeError(f'wrist left the allowed band: {s[0]} vs start {t0_ticks}')
            hot = hot + 1 if s[3] > 65 else 0
            if hot >= 3:
                raise RuntimeError(f'wrist temperature {s[3]} C')
finally:
    try:
        hand.profile(WRIST_ID, t0_ticks, 300, 20); time.sleep(0.8)
    except Exception:   # noqa: BLE001
        pass
    hand.restore_safe(); hand.close()
    T, G, P, L, C, SEG = map(np.array, (T, G, P, L, C, SEG))
    np.savez(out / 'wrist.npz', t=T, goal=G, pos=P, load=L, cur=C, seg=SEG, start=t0_ticks, plan=json.dumps(plan))
    print(f'saved {out}/wrist.npz ({len(T)} samples, {len(T) / max(T[-1], 1e-6):.0f} Hz)' if len(T) else 'no samples', flush=True)

# ---- summary
for si, (kind, v, dur) in enumerate(plan):
    m = SEG == si
    if m.sum() < 5:
        continue
    t, g, p = T[m] - T[m][0], G[m], P[m]
    if kind == 'step':
        p0 = P[np.nonzero(SEG == si - 1)[0][-1]] if si > 0 and (SEG == si - 1).any() else p[0]
        dg = g[0] - p0
        if abs(dg) < 5:
            continue
        frac = (p - p0) / dg
        moved = np.nonzero(np.abs(p - p0) > 3)[0]; r90 = np.nonzero(frac > .9)[0]
        print(f'step {dg:+5d} ticks: delay {1000 * t[moved[0]] if len(moved) else float("nan"):5.0f} ms  '
              f'90% at {1000 * t[r90[0]] if len(r90) else float("nan"):5.0f} ms  overshoot {100 * max(frac.max() - 1, 0):4.0f}%  '
              f'final error {g[-1] - p[-1]:+4d} ticks  peak current {C[m].max():.0f} mA')
    elif kind == 'sine':
        w = 2 * math.pi * dur
        X = np.stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)], 1)
        cg = np.linalg.lstsq(X, g - t0_ticks, rcond=None)[0]; cp = np.linalg.lstsq(X, p - t0_ticks, rcond=None)[0]
        gain = math.hypot(*cp[:2]) / max(math.hypot(*cg[:2]), 1e-9)
        lag = (math.atan2(cg[1], cg[0]) - math.atan2(cp[1], cp[0])) % (2 * math.pi)
        print(f'sine {dur:.1f} Hz: gain {gain:.2f}  lag {math.degrees(lag):5.1f} deg ({1000 * lag / w:.0f} ms)  peak current {C[m].max():.0f} mA')
