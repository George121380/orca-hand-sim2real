"""Real-to-sim replay: start the simulator from real states (servo positions + tracked cube pose), replay the joint
commands that were sent to the real hand, and compare how the cube moves (relative to the window start) in sim vs real.
Every world gets one (window, parameter set) pair, so thousands of parameter sets are scored in parallel.

  python deploy/tests/replay_sysid.py --logs deploy/runs --set '{...scene variant...}' --nparams 24 --batches 4
Prints, per parameter set, the mean position / rotation error over all windows next to the "cube stays still" baseline.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'deploy')); sys.path.insert(0, str(ROOT / 'deploy/tests'))
from cube_deploy.core import load_constants, quat_to_mat  # noqa: E402
from test_core_vs_sim import build  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--logs', default=str(ROOT / 'deploy/runs'), help='folder with recorded live-* runs')
ap.add_argument('--checkpoint', default='runs/cube-p6/final-0640.pt', help='env config only')
ap.add_argument('--set', default='{}')
ap.add_argument('--window', type=int, default=40); ap.add_argument('--stride', type=int, default=10)
ap.add_argument('--nparams', type=int, default=16); ap.add_argument('--batches', type=int, default=1)
ap.add_argument('--nominal', action='store_true', help='score only the nominal parameters')
ap.add_argument('--params', default=None, help='json overriding the nominal parameter set (with --nominal)')
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default=None)
ap.add_argument('--force-min', type=float, default=None)
ap.add_argument('--mode', default='free', choices=['free', 'slow', 'soft'],
                help='slow: kp fixed 8, search joint damping (finger lags but is stiff); soft: kp searched, damping nominal')
ap.add_argument('--per-part', action='store_true', help='separate friction for silicone skin and PLA bone geoms (cube set low)')
ap.add_argument('--settle', type=int, default=0, help='hold the hand at the start pose this many steps before replaying')
ap.add_argument('--fric-lo', type=float, default=None); ap.add_argument('--mass-hi', type=float, default=None)
ap.add_argument('--lift-mm', type=float, default=0.0, help='raise the cube start pose (reduces initial overlap with the sim hand)')
a = ap.parse_args()
torch.cuda.set_stream(torch.cuda.Stream())
const = load_constants(); J = const['joints']; home = np.array(const['home_m'])
rng = np.random.default_rng(a.seed)

# ---------------- real windows
L = Path(a.logs)
MAPPING = ROOT / 'deploy/assets/joint_mapping_20261201b.json'      # the mapping every recorded run used
maps = {'evening': {j['joint'].replace('right_', ''): j for j in json.loads(MAPPING.read_text())['joints']}}
W = []
for run in sorted(L.glob('live-*')):
    z = np.load(run / 'steps.npz'); hhmm = int(run.name.split('-')[-1][:4])
    mp = maps['evening']
    slope = np.array([mp[j]['rad_per_tick'] for j in J]); off = np.array([mp[j]['offset_rad'] for j in J])
    cmd = z['sent'] * slope + off
    q, P, Q, fr = z['q'], z['cube_pos'], z['cube_quat'], z['fresh'].astype(bool)
    for k0 in range(0, len(q) - a.window - 1, a.stride):
        sl = slice(k0, k0 + a.window + 1)
        if not fr[k0] or fr[sl].mean() < .6 or np.linalg.norm(P[k0] - home) > .05:
            continue
        W.append(dict(run=run.name, k0=k0, q0=q[k0], qr=q[sl], cmd=cmd[k0 + 1:k0 + 1 + a.window], P=P[sl], Q=Q[sl], fresh=fr[sl]))
print(f'{len(W)} real windows of {a.window * .05:.1f} s from {len(list(L.glob("live-*")))} runs', flush=True)


def rel_err(Ps, Qs, w):
    """Mean |dp_sim - dp_real| (mm) and angle(dR_sim, dR_real) (deg) over fresh real frames; dp/dR relative to frame 0."""
    R0s, R0r = quat_to_mat(Qs[0]), quat_to_mat(w['Q'][0])
    ep, er = [], []
    for t in range(1, len(Ps)):
        if not w['fresh'][t]:
            continue
        dps, dpr = Ps[t] - Ps[0], w['P'][t] - w['P'][0]
        dRs, dRr = quat_to_mat(Qs[t]) @ R0s.T, quat_to_mat(w['Q'][t]) @ R0r.T
        ep.append(1000 * np.linalg.norm(dps - dpr))
        er.append(math.degrees(math.acos(np.clip((np.trace(dRs @ dRr.T) - 1) / 2, -1, 1))))
    return float(np.mean(ep)), float(np.mean(er))


def _ang(Qa, k):
    R0 = quat_to_mat(Qa[0]); R1 = quat_to_mat(Qa[k]); return math.degrees(math.acos(np.clip((np.trace(R1 @ R0.T) - 1) / 2, -1, 1)))


REAL_ROT = float(np.median([_ang(w['Q'], a.window) for w in W]))
REAL_DISP = float(np.median([1000 * np.linalg.norm(w['P'][a.window] - w['P'][0]) for w in W]))
REAL_F30 = float(np.mean([_ang(w['Q'], a.window) > 30 for w in W]))
print(f'real over {a.window * .05:.1f} s: median move {REAL_DISP:.1f} mm, median rotation {REAL_ROT:.1f} deg, rotated >30 deg {REAL_F30:.2f}', flush=True)
static = np.array([rel_err(np.repeat(w['P'][:1], len(w['P']), 0), np.repeat(w['Q'][:1], len(w['Q']), 0), w) for w in W])
print(f'baseline "cube stays still": pos {static[:, 0].mean():.1f} mm, rot {static[:, 1].mean():.1f} deg', flush=True)

# ---------------- parameter sets
RANGES = dict(friction=(0.3, 2.0), torsion=(0.001, 0.03), kp=(0.2, 8.0), force=(0.008, 0.3), mass=(0.8, 1.6), delay=(0.02, 0.1))
LIN = dict(dx=(-10, 10), dy=(-6, 6), dz=(-3, 8))            # start-pose offset of the cube (mm): calibration / geometry bias
NOM = dict(friction=0.8, torsion=0.005, kp=8.0, force=0.3, mass=1.0, delay=0.045, dx=0.0, dy=0.0, dz=0.0)


if a.mode == 'slow':
    RANGES['kp'] = (7.99, 8.01); RANGES['damp'] = (0.03, 3.0)
elif a.mode == 'soft':
    RANGES['kp'] = (0.05, 2.0)
if a.fric_lo:
    RANGES['friction'] = (a.fric_lo, RANGES['friction'][1])
if a.mass_hi:
    RANGES['mass'] = (RANGES['mass'][0], a.mass_hi)
if a.force_min:
    RANGES['force'] = (a.force_min, max(a.force_min * 1.5, RANGES['force'][1]))
if a.per_part:
    RANGES.pop('friction'); RANGES.update(mu_skin=(0.5, 2.5), mu_bone=(0.15, 0.8))
    NOM.pop('friction'); NOM.update(mu_skin=1.2, mu_bone=0.35)


def sample():
    d = {k: float(math.exp(rng.uniform(math.log(lo), math.log(hi)))) for k, (lo, hi) in RANGES.items()}
    d.update({k: float(rng.uniform(lo, hi)) for k, (lo, hi) in LIN.items()})
    return d


ck = torch.load(ROOT / a.checkpoint, map_location='cpu', weights_only=False)
old = ck['config']['args'].get('set'); ck['config']['args']['set'] = json.dumps({**(json.loads(old) if old else {}), **json.loads(a.set)})
nW = len(W)
per_batch = 1 if a.nominal else a.nparams
env = build(ck, nW * per_batch, 0.0, 777, 10)
e = env.e; dev = e.q.device
qi, ai, oq, ov, ob = e.qi, e.ai, e.info.oq, e.info.ov, e.info.obody
results = []
for b in range(1 if a.nominal else a.batches):
    psets = [{**NOM, **(json.loads(a.params) if a.params else {})}] if a.nominal else [sample() for _ in range(per_batch)]
    n = e.n; ids = torch.arange(n, device=dev)
    widx = np.tile(np.arange(nW), per_batch); pidx = np.repeat(np.arange(per_batch), nW)
    col = lambda key: torch.as_tensor([psets[p][key] for p in pidx], device=dev, dtype=torch.float32)
    # physical parameters per world
    if a.per_part:
        mm = e.m
        skin = torch.as_tensor([g for g in e.coll_geoms.tolist() if mm.geom_type[g] == 7 and '_skin' in mm.mesh(mm.geom_dataid[g]).name], device=dev)
        bone = torch.as_tensor([g for g in e.coll_geoms.tolist() if not e.is_object_geom[g] and g not in set(skin.tolist())], device=dev)
        e.friction[:, skin, 0] = col('mu_skin')[:, None]; e.friction[:, bone, 0] = col('mu_bone')[:, None]
        e.friction[:, torch.as_tensor(e.info.ogeoms, device=dev), 0] = 0.05      # MuJoCo takes the larger of the two
        if b == 0:
            print(f'per-part friction: {len(skin)} skin geoms, {len(bone)} bone geoms', flush=True)
    else:
        e.friction[:, e.coll_geoms, 0] = col('friction')[:, None]
    e.friction[:, e.coll_geoms, 1] = col('torsion')[:, None]
    kp = col('kp'); e.gain[:, ai, 0] = kp[:, None]; e.bias[:, ai, 1] = -kp[:, None]
    fl = col('force'); e.frange[:, ai, 0] = -fl[:, None]; e.frange[:, ai, 1] = fl[:, None]
    if 'damp' in psets[0]:
        e.damp[:, e.vi] = col('damp')[:, None]
    ms = col('mass'); e.mass[:, ob] = e.nom['mass'][:, ob] * ms; e.inertia[:, ob] = e.nom['inertia'][:, ob] * ms[:, None]; e.sync_subtreemass()
    # initial states from the real windows
    qpos = e.q.clone(); q0 = torch.as_tensor(np.stack([W[i]['q0'] for i in widx]), device=dev, dtype=torch.float32)
    qpos[:, qi] = q0
    qpos[:, oq:oq + 3] = torch.as_tensor(np.stack([W[i]['P'][0] for i in widx]), device=dev, dtype=torch.float32)
    qpos[:, oq + 2] += a.lift_mm / 1000
    qpos[:, oq] += col('dx') / 1000; qpos[:, oq + 1] += col('dy') / 1000; qpos[:, oq + 2] += col('dz') / 1000
    qpos[:, oq + 3:oq + 7] = torch.as_tensor(np.stack([W[i]['Q'][0] for i in widx]), device=dev, dtype=torch.float32)
    e.set_state(ids, qpos, torch.zeros_like(e.v), q0)
    e.servo.k[:] = torch.round(col('delay') / e.servo.dt).long().clamp(0, e.servo.L - 1)
    cmds = torch.as_tensor(np.stack([W[i]['cmd'] for i in widx]), device=dev, dtype=torch.float32)   # (n, T, J)
    p_init, _ = e.object_pose(); p_init = p_init.cpu().numpy().copy()
    for _ in range(a.settle):
        e.target = q0; e.physics()
    Ps, Qs, QJ = [], [], []
    p, qq = e.object_pose(); Ps.append(p.cpu().numpy().copy()); Qs.append(qq.cpu().numpy().copy()); QJ.append(e.q[:, qi].cpu().numpy().copy())
    jump = 1000 * np.linalg.norm(Ps[0] - p_init, axis=1)
    t0 = time.time()
    for t in range(a.window):
        e.target = cmds[:, t]
        e.physics()
        p, qq = e.object_pose(); Ps.append(p.cpu().numpy().copy()); Qs.append(qq.cpu().numpy().copy()); QJ.append(e.q[:, qi].cpu().numpy().copy())
    Ps, Qs = np.stack(Ps, 1), np.stack(Qs, 1)
    if a.nominal:
        QJ = np.stack(QJ, 1); QR = np.stack([W[i]['qr'] for i in widx]); CM = cmds.cpu().numpy()
        es = np.abs(CM - QJ[:, 1:]).mean((0, 1)); er_ = np.abs(CM - QR[:, 1:]).mean((0, 1)); d_ = np.abs(QJ - QR).mean((0, 1))
        print('  joint        |cmd-q| sim  real   |q_sim-q_real|')
        for j_, nm in enumerate(J):
            print(f'  {nm:12s} {es[j_]:8.3f} {er_[j_]:6.3f} {d_[j_]:10.3f}')
    # motion magnitude over time: sim vs real (how much does the cube move at all?)
    for tt in ((2, 10, 20, 40) if a.nominal else ()):
        if tt < Ps.shape[1]:
            ds = 1000 * np.linalg.norm(Ps[:, tt] - Ps[:, 0], axis=1)
            dr = np.array([1000 * np.linalg.norm(W[widx[k]]['P'][tt] - W[widx[k]]['P'][0]) for k in range(n)])
            def ang(Qa, k):
                R0 = quat_to_mat(Qa[0]); R1 = quat_to_mat(Qa[k]); return math.degrees(math.acos(np.clip((np.trace(R1 @ R0.T) - 1) / 2, -1, 1)))
            asim = np.array([ang(Qs[k_], tt) for k_ in range(n)]); areal = np.array([ang(W[widx[k_]]['Q'], tt) for k_ in range(n)])
            print(f'  t={tt * .05:.1f}s  moved: sim {np.median(ds):5.1f} mm / {np.median(asim):5.1f} deg   real {np.median(dr):5.1f} mm / {np.median(areal):5.1f} deg  (medians)'
                  f'   rotated >30 deg: sim {np.mean(asim > 30):.2f} real {np.mean(areal > 30):.2f}', flush=True)
    if a.nominal:
        print(f'  start overlap jump during settle: median {np.median(jump):.1f} mm, p90 {np.percentile(jump, 90):.1f} mm', flush=True)
        dv = 1000 * (Ps[:, 0] - p_init); print('  settle displacement (mm, world) median', np.round(np.median(dv, 0), 1), ' mean', np.round(dv.mean(0), 1), ' frac dz>3mm', round(float(np.mean(dv[:, 2] > 3)), 2), flush=True)
        st0 = np.array([W[i]['P'][0] for i in widx]); print('  real start pos - home (mm) median', np.round(1000 * np.median(st0 - home, 0), 1), flush=True)
    err = np.array([rel_err(Ps[k], Qs[k], W[widx[k]]) for k in range(n)])
    err = np.where(np.isfinite(err), err, np.array([60.0, 120.0]))       # cube flew away / non-finite: large error
    for p_ in range(per_batch):
        m_ = pidx == p_
        ks = np.nonzero(m_)[0]
        rot2 = np.array([_ang(Qs[k_], a.window) for k_ in ks]); disp2 = 1000 * np.linalg.norm(Ps[ks, a.window] - Ps[ks, 0], axis=1)
        rot2 = np.where(np.isfinite(rot2), rot2, 180.0); disp2 = np.where(np.isfinite(disp2), disp2, 100.0)
        stat = abs(math.log(max(np.median(rot2), .1) / REAL_ROT)) + abs(math.log(max(np.median(disp2), .1) / REAL_DISP)) + abs(np.mean(rot2 > 30) - REAL_F30)
        results.append(dict(params=psets[p_], pos=float(err[m_, 0].mean()), rot=float(err[m_, 1].mean()), jump=float(np.median(jump[m_])),
                            rot2=float(np.median(rot2)), disp2=float(np.median(disp2)), f30=float(np.mean(rot2 > 30)), stat=float(stat),
                            move1s=float(np.median(1000 * np.linalg.norm(Ps[m_, min(20, Ps.shape[1] - 1)] - Ps[m_, 0], axis=1))),
                            pos_med=float(np.median(err[m_, 0])), rot_med=float(np.median(err[m_, 1]))))
    print(f'batch {b}: {time.time() - t0:.1f}s physics', flush=True)
results.sort(key=lambda r: r['stat'] + (10 if r['params'].get('force', 1) < 0.08 else 0))
print(f'\nbaseline (static): pos {static[:, 0].mean():.1f} mm  rot {static[:, 1].mean():.1f} deg   [lower is better]')
for r in results[:12]:
    print(f"stat {r['stat']:.2f}  2s: move {r['disp2']:4.1f} mm rot {r['rot2']:4.1f} deg >30 {r['f30']:.2f} | traj err {r['pos']:4.1f} mm {r['rot']:4.1f} deg | " +
          '  '.join(f'{k} {v:.3g}' for k, v in r['params'].items()))
if len(results) > 12:
    print('... worst:', f"pos {results[-1]['pos']:.1f} rot {results[-1]['rot']:.1f}")
if a.out:
    json.dump(dict(static=dict(pos=float(static[:, 0].mean()), rot=float(static[:, 1].mean())), windows=nW, results=results), open(a.out, 'w'), indent=1)
