"""Camera -> world calibration with the cube resting in the cupped hand ("cube-in-cup").

The world frame is the palm-up training frame. In simulation every episode starts with the cube settled in
the cupped rest pose at a known pose (deploy_constants.json: settled_start.randomize_0, leaning ~12 deg toward
the fingertips). Put the real cube there the same way (gently at the palm centre, ID4 up, ID0 toward the
fingertips, faces parallel to the fingers, let it settle) and each camera's extrinsic follows from its view
of the cube:  T_world_cam = T_world_cube_settled @ inv(T_cam_cube).

  python -m cube_deploy.calib calibrate            # writes calib/cameras_<stamp>.json and calib/latest.json
  python -m cube_deploy.calib verify               # re-place the cube (any face-aligned way) and check
  python -m cube_deploy.calib level                # cube flat on the TABLE: palm frame tilt vs gravity
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

from .core import ASSETS, Planner, mat_to_quat, quat_to_mat
from .tracker import CubeTracker, _rot_angle_deg, face_labels

CALIB_DIR = Path(__file__).resolve().parents[1] / 'calib'
FALLBACK_POS = [0.149, 0.05, 0.1859]


def nominal_pose(const_path=ASSETS / 'deploy_constants.json'):
    """(T_world_cube 4x4, info) of the settled start pose used by every training episode."""
    info = {}
    try:
        c = json.loads(Path(const_path).read_text())
        s = c['settled_start']['randomize_0']
        pos, quat = np.array(s['pos_mean'], float), np.array(s['quat_mean'], float)
        info = dict(source='settled_start.randomize_0', pos_m=pos.tolist(), quat_wxyz=(quat / np.linalg.norm(quat)).tolist())
        r1 = c['settled_start'].get('randomize_1')
        if r1:
            info['sim_spread'] = dict(pos_std_mm=[round(1000 * x, 2) for x in r1['pos_std']],
                                      tilt_deg_mean=r1.get('tilt_deg_mean'), tilt_deg_p90=r1.get('tilt_deg_p90'))
    except (OSError, KeyError, ValueError) as ex:
        pos, quat = np.array(FALLBACK_POS), np.array([1., 0, 0, 0])
        info = dict(source=f'FALLBACK palm home, identity ({ex!r})', pos_m=FALLBACK_POS, quat_wxyz=[1, 0, 0, 0])
    T = np.eye(4); T[:3, :3] = quat_to_mat(quat / np.linalg.norm(quat)); T[:3, 3] = pos
    return T, info


def average_poses(Ts, pos_tol_m=.003, rot_tol_deg=2.0):
    """Robust mean of 4x4 poses: median-based outlier rejection, then mean position + sign-aligned quaternion mean.
    Returns (T_mean, pos_std_mm, rot_std_deg, n_inliers)."""
    Ts = list(Ts)
    P = np.array([T[:3, 3] for T in Ts])
    med = np.median(P, axis=0)
    keep = [T for T, p in zip(Ts, P) if np.linalg.norm(p - med) <= pos_tol_m]
    if not keep:
        raise RuntimeError('no consistent poses')
    q0 = mat_to_quat(keep[len(keep) // 2][:3, :3])
    def qmean(ts):
        acc = np.zeros(4)
        for T in ts:
            q = mat_to_quat(T[:3, :3]); acc += q if q @ q0 >= 0 else -q
        return quat_to_mat(acc / np.linalg.norm(acc))
    Rm = qmean(keep)
    keep = [T for T in keep if _rot_angle_deg(Rm, T[:3, :3]) <= rot_tol_deg]
    if not keep:
        raise RuntimeError('no consistent orientations')
    Rm = qmean(keep)
    Pk = np.array([T[:3, 3] for T in keep])
    out = np.eye(4); out[:3, :3] = Rm; out[:3, 3] = Pk.mean(0)
    pos_std = float(1000 * np.sqrt(np.mean(np.sum((Pk - Pk.mean(0)) ** 2, axis=1))))
    rot_std = float(np.sqrt(np.mean([_rot_angle_deg(Rm, T[:3, :3]) ** 2 for T in keep])))
    return out, pos_std, rot_std, len(keep)


def extrinsic(T_cam_cube, T_world_cube):
    return T_world_cube @ np.linalg.inv(T_cam_cube)


def collect(tr, serial, n, timeout=25.0, min_tags=2):
    """Distinct camera-frame poses of one camera with >= min_tags tags; also the fraction of frames that had one."""
    cam = tr.cams[serial]
    f0, t_last, Ts = cam.n_frames, None, []
    t0 = time.monotonic()
    while len(Ts) < n and time.monotonic() - t0 < timeout:
        time.sleep(.01)
        p = tr.camera_pose(serial)
        if p is None or p['t_capture'] == t_last:
            continue
        t_last = p['t_capture']
        if p['ntags'] >= min_tags and not p['ambiguous']:
            Ts.append(p['T'])
    frames = max(cam.n_frames - f0, 1)
    return Ts, len(Ts) / frames


def cmd_calibrate(a):
    T_wc_nom, info = nominal_pose()
    print('Reference cube pose (where the cube settles in the palm at the start of every simulated episode):', json.dumps(info))
    print('Check: hand in the curled rest pose, cube placed gently in the middle of the palm, ID4 up, ID0 toward the fingertips, faces parallel to the fingers, settled on its own.')
    serials = a.serials.split(',') if a.serials else None
    out = dict(method='cube_in_cup', nominal_pose=info, created=time.strftime('%Y-%m-%d %H:%M:%S'), frames_requested=a.frames)
    with CubeTracker(None, serials) as tr:
        time.sleep(1.0)
        for s in tr.serials:
            Ts, frac = collect(tr, s, a.frames)
            if len(Ts) < max(10, a.frames // 3) or frac < a.min_fraction:
                print(f'[{s}] failed: only {len(Ts)} frames saw >= 2 tags ({100 * frac:.0f}% of frames, need {100 * a.min_fraction:.0f}%). '
                      'Aim the camera so it sees at least two faces of the cube.')
                continue
            T_cc, pos_std, rot_std, n_in = average_poses(Ts)
            T_wc = extrinsic(T_cc, T_wc_nom)
            dist = float(np.linalg.norm(T_cc[:3, 3]))
            out[s] = dict(T_world_cam=T_wc.round(9).tolist(), T_cam_cube=T_cc.round(9).tolist(), intrinsics=tr.intrinsics(s),
                          frames_used=n_in, frames_with_2tags_fraction=round(frac, 3), pos_std_mm=round(pos_std, 3),
                          rot_std_deg=round(rot_std, 3), camera_to_cube_m=round(dist, 3))
            up, tip = face_labels(T_wc_nom[:3, :3])
            print(f'[{s}] OK  {n_in} frames  camera to cube {100 * dist:.1f} cm  jitter {pos_std:.2f} mm / {rot_std:.2f} deg')
    cams = [k for k, v in out.items() if isinstance(v, dict) and 'T_world_cam' in v]
    if not cams:
        raise SystemExit('No camera calibrated; nothing written.')
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    path = CALIB_DIR / f'cameras_{time.strftime("%Y%m%d-%H%M")}.json'
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    shutil.copyfile(path, CALIB_DIR / 'latest.json')
    if len(cams) >= 2:
        a1, a2 = (np.array(out[c]['T_world_cam']) for c in cams[:2])
        print(f'Relative pose of the two cameras: {100 * np.linalg.norm(a1[:3, 3] - a2[:3, 3]):.1f} cm, {_rot_angle_deg(a1[:3, :3], a2[:3, :3]):.1f} deg')
    print('Wrote', path, 'and', CALIB_DIR / 'latest.json', '- next: python -m cube_deploy.calib verify')


def _collect_fused(tr, seconds):
    t0, seq, got = time.monotonic(), None, []
    while time.monotonic() - t0 < seconds:
        time.sleep(.01)
        L = tr.latest()
        if L is not None and L['seq'] != seq:
            seq = L['seq']; got.append(L)
    return got


def cmd_verify(a):
    T_nom, info = nominal_pose()
    R_set = T_nom[:3, :3]
    A = Planner().A
    calib = a.calib or CALIB_DIR / 'latest.json'
    print('Pick the cube up and put it back as for calibration (any face up, faces parallel to the fingers); keep still once it settles.')
    with CubeTracker(calib) as tr:
        time.sleep(1.0)
        got = _collect_fused(tr, a.seconds)
        st = tr.stats()
    if not got:
        raise SystemExit(f'Cube not seen within {a.seconds:.0f} s. Camera status: {st}')
    L = got[-1]
    P = np.array([g['pos'] for g in got])
    R = quat_to_mat(L['quat'])
    k = int(np.argmin([_rot_angle_deg(R, R_set @ quat_to_mat(q)) for q in A]))
    dev_set = _rot_angle_deg(R, R_set @ quat_to_mat(A[k]))
    dev_aligned = min(_rot_angle_deg(R, quat_to_mat(q)) for q in A)
    d_set = 1000 * float(np.linalg.norm(P.mean(0) - T_nom[:3, 3]))
    up, tip = face_labels(R)
    dis = [(g['disagree_mm'], g['disagree_deg']) for g in got if g['disagree_mm'] is not None]
    dmm = float(np.median([d[0] for d in dis])) if dis else None
    ddeg = float(np.median([d[1] for d in dis])) if dis else None
    jitter = 1000 * float(np.sqrt(np.mean(np.sum((P - P.mean(0)) ** 2, axis=1))))
    print(f'Cube: ID{up} up, ID{tip} toward the fingertips; {len(got)} updates / {a.seconds:.0f} s; position jitter {jitter:.2f} mm')
    checks = [('distance from the settled pose in sim', d_set, 15.0, 'mm'),
              ('angle from the settled pose in sim', dev_set, 10.0, 'deg')]
    if dmm is not None:
        checks += [('position disagreement between cameras', dmm, 5.0, 'mm'), ('angle disagreement between cameras', ddeg, 3.0, 'deg')]
    ok = True
    for name, val, lim, unit in checks:
        good = val < lim
        ok &= good
        print(f'  {"pass" if good else "FAIL"}  {name} {val:.1f} {unit} (need < {lim:g} {unit})')
    print(f'  For reference: {dev_aligned:.1f} deg from the nearest face-aligned pose (about 14 deg after settling in sim); {len(got) / a.seconds:.0f} updates/s.')
    print('Result:', 'OK to continue' if ok else 'do not run the policy yet: re-place the cube and verify again; recalibrate if it still fails.')
    return ok


def cmd_level(a):
    calib = a.calib or CALIB_DIR / 'latest.json'
    print('Put the cube flat on the table (not in the hand) and keep it still. This step assumes the table is level.')
    with CubeTracker(calib) as tr:
        time.sleep(1.0)
        got = _collect_fused(tr, a.seconds)
    if not got:
        raise SystemExit('Cube not seen.')
    acc = np.zeros(3)
    for g in got:
        R = quat_to_mat(g['quat'])
        cols = [R[:, ax] * sg for ax, sg in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1))]
        acc += max(cols, key=lambda c: c[2])
    n = acc / np.linalg.norm(acc)          # true "up" in the world (palm) frame
    tx, ty = math.degrees(math.atan2(n[0], n[2])), math.degrees(math.atan2(n[1], n[2]))
    total = math.degrees(math.acos(min(1, n[2])))
    print(f'True vertical in the palm frame: {tx:+.1f} deg toward the fingertips, {ty:+.1f} deg toward the pinky ({total:.1f} deg in total).')
    print('In simulation it is exactly 0/0 deg.', 'Small enough (< 5 deg).' if total < 5 else 'More than 5 deg: level the hand base and calibrate again.')


SERIAL_OF = {'cam5': '216122070002', 'cam6': '346222073068', 'c5': '216122070002', 'c6': '346222073068'}


def cmd_from_palm(a):
    """Camera extrinsics from a hand-registration result (T_cam_from_palm, palm = MuJoCo right_palm body), e.g. the
    real2sim agent's silhouette alignment. Independent of how the cube settles in the cup."""
    c = json.loads((ASSETS / 'deploy_constants.json').read_text())
    T_wp = np.array(c['T_world_palm'], float)
    d = json.loads(Path(a.palm_json).read_text())
    table = d.get('T_cam_from_palm') or d.get('T_cam_palm') or d      # 11-30 package / 12-01 alignment (final_registration.json)
    explicit = dict(kv.split('=', 1) for kv in (a.map or []))          # SERIAL=key
    chosen = {}
    for serial, key in explicit.items():
        chosen[serial] = key
    if not chosen:
        for key, T in table.items():
            if not (isinstance(T, list) and len(T) == 4):
                continue
            for prefix, serial in SERIAL_OF.items():
                if key.startswith(prefix):
                    if serial in chosen:
                        raise SystemExit(f'several entries for {prefix} ({chosen[serial]}, {key}): pass --map {serial}=<key>')
                    chosen[serial] = key
    if not chosen:
        raise SystemExit(f'no camera poses found in {a.palm_json}; keys: {list(table)[:10]}')
    out = dict(method='palm_registration', source=str(Path(a.palm_json).resolve()), created=time.strftime('%Y-%m-%d %H:%M:%S'),
               note='T_world_cam = T_world_palm (training scene, wrist at ref) @ inv(T_cam_from_palm)')
    for serial, key in chosen.items():
        T_cp = np.array(table[key], float)
        T_wc = T_wp @ np.linalg.inv(T_cp)
        home = np.array(c['home_m'])
        pc = np.linalg.inv(T_wc) @ np.append(home, 1)
        out[serial] = dict(T_world_cam=T_wc.round(9).tolist(), source_key=key, camera_to_home_m=round(float(np.linalg.norm(pc[:3])), 3),
                           home_in_front=bool(pc[2] > 0))
        print(f'[{serial}] from {key}: camera {100 * np.linalg.norm(pc[:3]):.1f} cm from the palm home, '
              f'{"in front of" if pc[2] > 0 else "BEHIND"} the camera')
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    path = CALIB_DIR / f'cameras_palm_{time.strftime("%Y%m%d-%H%M")}.json'
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    if a.make_latest:
        shutil.copyfile(path, CALIB_DIR / 'latest.json')
    print('wrote', path, '(and calib/latest.json)' if a.make_latest else '(use --calib to try it, or --make-latest)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['calibrate', 'verify', 'level', 'from-palm'])
    ap.add_argument('--palm-json', default=None, help='from-palm: JSON with T_cam_from_palm per camera')
    ap.add_argument('--map', nargs='*', help='from-palm: SERIAL=key pairs when the keys are ambiguous')
    ap.add_argument('--make-latest', action='store_true', help='from-palm: also write calib/latest.json')
    ap.add_argument('--serials', default=None, help='comma-separated camera serials (default: cam5, cam6)')
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--min-fraction', type=float, default=.7, help='fraction of frames that must show >=2 cube tags')
    ap.add_argument('--seconds', type=float, default=4.0)
    ap.add_argument('--calib', default=None)
    a = ap.parse_args()
    {'calibrate': cmd_calibrate, 'verify': cmd_verify, 'level': cmd_level, 'from-palm': cmd_from_palm}[a.cmd](a)


if __name__ == '__main__':
    main()
