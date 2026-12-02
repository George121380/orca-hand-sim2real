"""Replay the real servo tests (tools/bench/data/raw/joint_XX.npz) in simulation, unloaded.

For every finger joint the recorded target ticks drive the sim servo model + MuJoCo joint; the sim
joint angle is converted back to ticks and compared with the real encoder:
  * dead time on large steps (target change -> 10 ticks of motion)
  * sine tracking gain and lag at 1/2/3 Hz (+-60 ticks)
  * RMS error over the stroke and sine segments
Acceptance (plan): dead-time difference <= 15 ms, sine gain difference <= 0.1.
Usage: python scripts/servo_check.py --out runs/servo-check
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orca_rl import params as P  # noqa: E402
from orca_rl.scene import SceneConfig, build, rest_pose  # noqa: E402
from orca_rl.servo import ServoModel  # noqa: E402

RAW = P.ROOT.parents[1] / 'tools/bench/data/raw'
sys.path.insert(0, str(RAW.parents[1]))
from analyze import load as load_recording  # noqa: E402
SEGMENTS = ['stroke', 'sine_a60_f1', 'sine_a60_f2', 'sine_a60_f3']


def simulate(m, info, hp, joint_idx, t_real, target_ticks, start_ticks):
    """Run one segment; returns sim ticks resampled at t_real."""
    name = hp.joints[joint_idx]
    d = mujoco.MjData(m)
    rest = rest_pose('cupped')
    q0 = rest.copy(); q0[joint_idx] = hp.ticks_to_rad(name, start_ticks)
    d.qpos[info.q] = q0; d.ctrl[info.act] = q0
    mujoco.mj_forward(m, d)
    servo = ServoModel(1, hp, m.opt.timestep, device='cpu', randomize=0.0)
    servo.reset(torch.tensor([0]), torch.tensor(q0, dtype=torch.float32)[None])
    dt = m.opt.timestep
    T = t_real[-1]
    n = int(T / dt) + 1
    ts = np.arange(n) * dt
    tgt_idx = np.searchsorted(t_real, ts, side='right') - 1
    out = np.empty(n)
    cmd = torch.tensor(q0, dtype=torch.float32)[None].clone()
    for k in range(n):
        cmd[0, joint_idx] = float(hp.ticks_to_rad(name, target_ticks[max(tgt_idx[k], 0)]))
        servo.command(cmd)
        d.ctrl[info.act] = servo.substep()[0].numpy()
        mujoco.mj_step(m, d)
        out[k] = d.qpos[info.q[joint_idx]]
    sim_ticks = hp.rad_to_ticks(name, out)
    return np.interp(t_real, ts, sim_ticks)


def dead_times(t, tgt, pos, thresh=10):
    res = []
    ch = np.nonzero(np.abs(np.diff(tgt)) > 100)[0] + 1
    for i in ch:
        base = pos[i]
        after = np.nonzero(np.abs(pos[i:] - base) > thresh)[0]
        if len(after):
            res.append(t[i + after[0]] - t[i])
    return float(np.median(res)) if res else float('nan')


def sine_fit(t, x, f, skip=.5):
    sel = t > skip
    A = np.stack([np.sin(2 * np.pi * f * t[sel]), np.cos(2 * np.pi * f * t[sel]), np.ones(sel.sum())], 1)
    c, *_ = np.linalg.lstsq(A, x[sel], rcond=None)
    return np.hypot(c[0], c[1]), np.arctan2(c[1], c[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='runs/servo-check')
    ap.add_argument('--params', default=str(P.DEFAULT_PACKAGE))
    ap.add_argument('--set', default='', help='JSON overrides for SceneConfig, e.g. {"kp": 6}')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mm = mujoco.MjModel.from_xml_path(str(P.MODEL))
    hp = P.load(a.params, {j: tuple(mm.joint('right_' + j).range) for j in P.JOINTS})
    sc = SceneConfig(obj='none', timestep=.005)
    for k, v in (json.loads(a.set) if a.set else {}).items():
        setattr(sc, k, v)
    m, info = build(hp, sc)
    rows, traces = [], {}
    sid_of = {r['joint'].replace('right_', ''): r for r in (load_recording(RAW / f'joint_{i:02d}.npz') for i in range(1, 17))}
    for ji, name in enumerate(hp.joints):
        rec = sid_of[name]
        row = dict(joint=name)
        for seg in SEGMENTS:
            data = np.asarray(rec['segments'][seg], dtype=float)
            t, tgt, pos = data[:, 1], data[:, 2], data[:, 3]
            sim = simulate(m, info, hp, ji, t, tgt, pos[0])
            row[f'{seg}_rms_ticks'] = float(np.sqrt(np.mean((sim - pos) ** 2)))
            if seg == 'stroke':
                row['dead_real_ms'] = 1000 * dead_times(t, tgt, pos)
                row['dead_sim_ms'] = 1000 * dead_times(t, tgt, sim)
            else:
                f = float(seg.split('_f')[1])
                at, pt = sine_fit(t, tgt, f)
                ar, pr = sine_fit(t, pos, f)
                asim, ps = sine_fit(t, sim, f)
                row[f'gain_real_{f:g}hz'] = ar / at
                row[f'gain_sim_{f:g}hz'] = asim / at
                row[f'lag_real_{f:g}hz_ms'] = 1000 * ((pt - pr) % (2 * np.pi)) / (2 * np.pi * f)
                row[f'lag_sim_{f:g}hz_ms'] = 1000 * ((pt - ps) % (2 * np.pi)) / (2 * np.pi * f)
            if name in ('index_mcp', 'thumb_abd'):
                traces[f'{name}/{seg}'] = dict(t=t[::4].round(4).tolist(), target=tgt[::4].tolist(),
                                               real=pos[::4].tolist(), sim=sim[::4].round(1).tolist())
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    def med(k):
        return float(np.nanmedian([r[k] for r in rows]))
    summary = dict(
        dead_real_ms=med('dead_real_ms'), dead_sim_ms=med('dead_sim_ms'),
        **{f'gain_{w}_{f}hz': med(f'gain_{w}_{f}hz') for w in ('real', 'sim') for f in (1, 2, 3)},
        **{f'lag_{w}_{f}hz_ms': med(f'lag_{w}_{f}hz_ms') for w in ('real', 'sim') for f in (1, 2)},
        stroke_rms_ticks=med('stroke_rms_ticks'), scene=vars(sc))
    summary['pass_dead_time'] = abs(summary['dead_real_ms'] - summary['dead_sim_ms']) <= 15
    summary['pass_gain'] = all(abs(summary[f'gain_real_{f}hz'] - summary[f'gain_sim_{f}hz']) <= .1 for f in (1, 2, 3))
    (out / 'servo_check.json').write_text(json.dumps(dict(summary=summary, joints=rows), indent=1))
    (out / 'traces.json').write_text(json.dumps(traces))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
