"""Summarise a live/shadow run: per-joint command vs encoder (tracking error, lag, clipping), cube motion, tracker age.
  python tools/analyze_live.py runs/live-YYYYmmdd-HHMMSS"""
import json
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from cube_deploy.core import quat_to_mat, quat_mul, quat_conj, load_constants  # noqa: E402
from cube_deploy.hand import HandIO  # noqa: E402

run = Path(sys.argv[1])
z = np.load(run / 'steps.npz'); meta = json.loads((run / 'events.json').read_text())['meta']
const = load_constants(); J = const['joints']; lo = np.array(const['lower']); hi = np.array(const['upper'])
h = HandIO(J, HERE / 'assets/joint_mapping_20261201.json', stop_margin=meta['args'].get('stop_margin', 20))
q, tg, t, sent, a = z['q'], z['target'], z['t'], z['sent'], z['action']
cmd_q = h.ticks_to_rad(sent)               # what the servo was actually asked for, after clipping
clip_lo, clip_hi = sent <= h.cmd_lo, sent >= h.cmd_hi
print('steps', len(t), 'dt %.4f s' % np.diff(t).mean())
print(f"{'joint':11s} {'policy target (deg)':>20s} {'encoder (deg)':>17s} {'|sent-q| med/p90':>17s} {'lag':>5s} {'clip lo/hi':>11s} {'train range':>16s}")
for i, n in enumerate(J):
    e = np.degrees(np.abs(cmd_q[:, i] - q[:, i]))
    if np.std(cmd_q[:, i]) > 1e-4 and np.std(q[:, i]) > 1e-4:
        best = max(range(0, 10), key=lambda s: np.corrcoef(cmd_q[:len(t) - s, i], q[s:, i])[0, 1])
    else:
        best = -1
    print(f"{n:11s} [{np.degrees(tg[:, i].min()):6.1f},{np.degrees(tg[:, i].max()):6.1f}]   [{np.degrees(q[:, i].min()):6.1f},{np.degrees(q[:, i].max()):6.1f}]  "
          f"{np.median(e):6.1f}/{np.percentile(e, 90):5.1f}   {best * 50:4d}ms  {clip_lo[:, i].mean():.2f}/{clip_hi[:, i].mean():.2f}  [{np.degrees(lo[i]):6.1f},{np.degrees(hi[i]):6.1f}]")
cp, cq = z['cube_pos'], z['cube_quat']; home = np.array(const['home_m'])
yaw = []
for k in range(len(t)):
    R = quat_to_mat(quat_mul(cq[k], quat_conj(cq[0])))
    yaw.append(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
yaw = np.array(yaw)
print('cube yaw vs start, every 1 s (deg):', yaw[::20].round(0).tolist())
print('cube pos - home, every 2 s (mm):', (1000 * (cp[::40] - home)).round(0).astype(int).tolist())
print('error to goal, every 1 s (deg):', np.degrees(z['dist'][::20]).round(0).tolist())
print('ID4 tilt from up, every 1 s (deg):', [int(round(float(np.degrees(np.arccos(np.clip(quat_to_mat(c)[2, 2], -1, 1)))))) for c in cq[::20]])
print('|action| mean per joint:', dict(zip(J, np.abs(a).mean(0).round(2))))
print('|action| saturation (>=0.99) frac:', round(float((np.abs(a) >= .99).mean()), 3))
print('tracker age histogram:', np.bincount(z['age'].astype(int))[:8].tolist())
print('current max per joint (mA):', dict(zip(J, z['cur_ma'].max(0).astype(int))))
