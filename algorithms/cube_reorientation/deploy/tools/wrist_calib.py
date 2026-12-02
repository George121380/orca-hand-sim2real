"""Wrist direction / scale calibration: fingers hold the cupped rest pose with the cube in the palm; the wrist servo
(id 17) moves slowly to a few offsets; the tracked cube rotation (world frame) tells which way and how far the palm tilts.
  python tools/wrist_calib.py [--offsets 0,60,120,0,-60,-120,0]
Prints per offset: cube rotation angle and axis, position shift; fits degrees per tick and the rotation axis."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402
from cube_deploy.hand import WRIST_ID  # noqa: E402
from cube_deploy.tracker import CubeTracker  # noqa: E402
from cube_deploy.core import quat_to_mat  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--offsets', default='0,60,120,0,-60,-120,0')
ap.add_argument('--tl', type=int, default=500)
ap.add_argument('--limit', type=int, default=200)
a2 = ap.parse_args()
offs = [int(x) for x in a2.offsets.split(',')]
assert max(abs(o) for o in offs) <= a2.limit
a = R.parse(['rest'])
const = R.load_constants()
hand = R.open_hand(const)
guard = R.make_guard(hand, a)
out = HERE / 'runs' / f'wristcal-{time.strftime("%Y%m%d-%H%M%S")}'
out.mkdir(parents=True)
res = []
with CubeTracker(str(HERE / 'calib/latest.json')) as tr:
    try:
        st, goal = hand.go_to(const['rest'], guard, tl_move=a.move_tl)
        hand.arm_for_policy(goal, a.torque_limit)
        w0 = hand.read_state(include_wrist=True)['wrist_ticks']
        hand.set_torque_limit([WRIST_ID], a2.tl)
        hand.profile(WRIST_ID, w0, 150, 10)
        hand.torque_on([WRIST_ID])
        print(f'wrist start {w0}', flush=True)
        for o in offs:
            hand.profile(WRIST_ID, w0 + o, 150, 10)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.8:
                st = hand.read_state(include_wrist=False); guard.check(st, hand.joints, time.monotonic() - t0); time.sleep(.05)
            P, Q, W = [], [], []
            t0 = time.monotonic(); last = None
            while time.monotonic() - t0 < 1.2:
                c = tr.latest()
                if c is not None and c['seq'] != last:
                    last = c['seq']; P.append(c['pos']); Q.append(c['quat'])
                W.append(hand.read_state(include_wrist=True)['wrist_ticks']); time.sleep(.03)
            if not P:
                print(f'offset {o:+4d}: cube not seen'); continue
            Rm = np.mean([quat_to_mat(q) for q in Q], 0); U, _, Vt = np.linalg.svd(Rm); Rm = U @ Vt
            res.append(dict(off=o, wrist=float(np.median([w for w in W if w is not None])), pos=np.median(P, 0).tolist(), R=Rm.tolist()))
            print(f'offset {o:+4d}: wrist at {res[-1]["wrist"]:.0f}, cube pos {np.round(1000 * np.array(res[-1]["pos"]), 1)} mm', flush=True)
        hand.profile(WRIST_ID, w0, 150, 10); time.sleep(1.5)
    finally:
        hand.restore_safe(); hand.close()
json.dump(res, open(out / 'wristcal.json', 'w'), indent=1)
ref = [r for r in res if r['off'] == 0]
if ref:
    R0 = np.array(ref[0]['R']); p0 = np.array(ref[0]['pos'])
    xs, ys = [], []
    for r in res:
        dR = np.array(r['R']) @ R0.T
        ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        ax = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]); ax = ax / (np.linalg.norm(ax) + 1e-9)
        dp = 1000 * (np.array(r['pos']) - p0)
        sgn = np.sign(ax[1]) if abs(ax[1]) > .5 else 0
        print(f'offset {r["off"]:+4d} (wrist {r["wrist"] - ref[0]["wrist"]:+5.0f}): cube rotated {ang:5.1f} deg about {np.round(ax, 2)}, moved {np.round(dp, 1)} mm')
        if r['off'] != 0:
            xs.append(r['wrist'] - ref[0]['wrist']); ys.append(sgn * ang)
    if len(xs) >= 2:
        k = np.polyfit(xs, ys, 1)[0]
        print(f'fit: {k:+.4f} deg about +world_y per wrist tick ({k * 4096 / 360:+.3f} deg per servo deg)')
print('saved', out / 'wristcal.json')
