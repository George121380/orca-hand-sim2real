"""Synthetic test of the cube tracker + cube-in-cup calibration (no cameras needed).

Renders camera images with OpenCV (each visible cube face: PLA-coloured square + the real sticker image,
warped by the homography of its projected corners, painter's order, 2x supersampled, blur + noise) using the
real D435/D435i intrinsics, and runs them through the SAME detection + PnP + fusion + calibration code.

  python tests/test_tracker_synthetic.py [--n 300] [--timing img1.jpg img2.jpg ...]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cube_deploy.core import ASSETS, Planner, axis_angle_quat, quat_to_mat  # noqa: E402
from cube_deploy.tracker import (_rot_angle_deg, detect_tags, estimate_pose, face_labels, fuse, load_cube,  # noqa: E402
                                 make_detector)
from cube_deploy.calib import average_poses, extrinsic, nominal_pose  # noqa: E402

W, H = 1280, 720
HOME = np.array([.149, .05, .1859])


def intrinsics():
    d = json.loads((ASSETS / 'cameras_20261130.json').read_text())
    out = {}
    for s in ('216122070002', '346222073068'):
        i = d[s]['intrinsics_1280x720']
        out[s] = np.array([[i['fx'], 0, i['ppx']], [0, i['fy'], i['ppy']], [0, 0, 1]])
    return out


def sticker(tag_id):
    """52 mm paper, 40 mm tag, 10 px/mm, image top = sticker top (as printed)."""
    m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), tag_id, 400)
    img = np.full((520, 520), 245, np.uint8)
    img[60:460, 60:460] = np.where(m > 127, 245, 22).astype(np.uint8)
    return img


def look_at(pos, target, up=(0, 0, 1)):
    z = np.asarray(target, float) - pos; z /= np.linalg.norm(z)
    x = np.cross(z, up); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, pos
    return T


def cam_pose(rng, d=None, el=None, az=None, target=HOME):
    d = rng.uniform(.30, .45) if d is None else d
    el = math.radians(rng.uniform(30, 60) if el is None else el)
    az = math.radians(rng.uniform(-135, 135) if az is None else az)
    pos = target + d * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    up = (0, 0, 1) if el < math.radians(85) else (1, 0, 0)
    return look_at(pos, target, up)


class Renderer:
    def __init__(self, cube_json=ASSETS / 'cube_55mm.json'):
        d = json.loads(Path(cube_json).read_text())
        self.size = d['dimensions_m'][0]
        self.faces = []
        for t in d['tags']:
            u, v, c = (np.array(t[k], float) for k in ('u', 'v', 'center_m'))
            self.faces.append(dict(id=t['id'], u=u, v=v, c=c, n=np.cross(u, v), paper=t['paper_size_m'], img=sticker(t['id'])))

    def render(self, T_cam_cube, K, rng, s=2):
        K2 = K.copy(); K2[0, 0] *= s; K2[1, 1] *= s; K2[0, 2] = s * K[0, 2] + (s - 1) / 2; K2[1, 2] = s * K[1, 2] + (s - 1) / 2
        W2, H2 = W * s, H * s
        bg = rng.normal(0, 1, (H // 40 + 2, W // 40 + 2)).astype(np.float32)
        img = (95 + 25 * cv2.resize(bg, (W2, H2), interpolation=cv2.INTER_CUBIC)).astype(np.float32)
        R, t = T_cam_cube[:3, :3], T_cam_cube[:3, 3]
        proj = lambda P: (K2 @ (R @ np.asarray(P).T + t[:, None])).T
        vis = []
        for f in self.faces:
            cc = R @ f['c'] + t
            nc = R @ f['n']
            if nc @ cc < 0:
                vis.append((cc[2], f, max(.25, float(-nc @ cc / np.linalg.norm(cc)))))
        vis.sort(key=lambda x: -x[0])
        visible = []
        for _, f, shade in vis:
            h = self.size / 2
            face = [f['c'] - f['u'] * h + f['v'] * h, f['c'] + f['u'] * h + f['v'] * h, f['c'] + f['u'] * h - f['v'] * h, f['c'] - f['u'] * h - f['v'] * h]
            p = proj(face); p = p[:, :2] / p[:, 2:]
            cv2.fillConvexPoly(img, np.round(p * 16).astype(np.int32), 222 * (.55 + .45 * shade), lineType=cv2.LINE_AA, shift=4)
            b = f['paper'] / 2
            paper = [f['c'] - f['u'] * b + f['v'] * b, f['c'] + f['u'] * b + f['v'] * b, f['c'] + f['u'] * b - f['v'] * b, f['c'] - f['u'] * b - f['v'] * b]
            q = proj(paper); q = (q[:, :2] / q[:, 2:]).astype(np.float32)
            S = f['img'].shape[0]
            src = np.array([[-.5, -.5], [S - .5, -.5], [S - .5, S - .5], [-.5, S - .5]], np.float32)
            Hm = cv2.getPerspectiveTransform(src, q)
            warped = cv2.warpPerspective(f['img'].astype(np.float32) * (.55 + .45 * shade), Hm, (W2, H2), flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.ones_like(f['img'], np.float32), Hm, (W2, H2), flags=cv2.INTER_LINEAR)
            img = img * (1 - mask) + warped
            area = cv2.contourArea(q / s)
            visible.append((f['id'], area))
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        img = cv2.GaussianBlur(img, (0, 0), .6) + rng.normal(0, 2.5, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8), visible


def random_cube_pose(rng, A, aligned_frac=.7):
    if rng.random() < aligned_frac:
        q = A[rng.integers(24)]
        lean = axis_angle_quat(rng.normal(size=3), math.radians(rng.uniform(0, 25)))
        from cube_deploy.core import quat_mul
        q = quat_mul(lean, q)
    else:
        q = rng.normal(size=4); q /= np.linalg.norm(q)
    T = np.eye(4); T[:3, :3] = quat_to_mat(q)
    T[:3, 3] = HOME + rng.uniform([-.02, -.02, -.01], [.02, .02, .01])
    return T


def err(Ta, Tb):
    return 1000 * float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])), _rot_angle_deg(Ta[:3, :3], Tb[:3, :3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--timing', nargs='*', default=None, help='measure detection time on these images (+ a synthetic one)')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    Ks = intrinsics(); serials = list(Ks)
    cube, det, ren, A = load_cube(), make_detector(), Renderer(), Planner().A
    res = {}

    if a.timing is not None:
        T_wc = cam_pose(rng, .38, 45, 20); T_wcube = random_cube_pose(rng, A)
        syn, _ = ren.render(np.linalg.inv(T_wc) @ T_wcube, Ks[serials[1]], rng)
        imgs = [('synthetic_cube', syn)] + [(Path(p).name, cv2.imread(p, cv2.IMREAD_GRAYSCALE)) for p in a.timing]
        for name, g in imgs:
            detect_tags(g, det)
            t0 = time.perf_counter()
            for _ in range(20):
                d = detect_tags(g, det)
            ms = 1000 * (time.perf_counter() - t0) / 20
            t0 = time.perf_counter()
            for _ in range(20):
                if d:
                    estimate_pose(d, Ks[serials[1]], cube)
            pose_ms = 1000 * (time.perf_counter() - t0) / 20
            res[f'timing_{name}'] = dict(detect_ms=round(ms, 1), pose_ms=round(pose_ms, 2), tags=sorted(d))
            print(f'timing {name}: detect {ms:.1f} ms, pose {pose_ms:.2f} ms, tags {sorted(d)}')
        print(json.dumps(res)); return

    # ---- 1. random poses, random camera placements, no prior
    rows, wrong_ids, missed = [], 0, 0
    for k in range(a.n):
        s = serials[k % 2]
        T_wc = cam_pose(rng); T_wcube = random_cube_pose(rng, A)
        T_cc = np.linalg.inv(T_wc) @ T_wcube
        img, visible = ren.render(T_cc, Ks[s], rng)
        dets = detect_tags(img, det)
        if set(dets) - {i for i, _ in visible}:
            wrong_ids += 1
        e = estimate_pose(dets, Ks[s], cube)
        if e is None:
            missed += 1; continue
        pe, re = err(e['T'], T_cc)
        rows.append((e['ntags'], pe, re, e['ambiguous'], e['reproj_px']))
    R = np.array([(r[0], r[1], r[2], r[3], r[4]) for r in rows], float)
    multi = R[R[:, 0] >= 2]; single = R[R[:, 0] == 1]
    res['random'] = dict(n=a.n, estimated=len(rows), missed=missed, frames_with_wrong_ids=wrong_ids,
                         multi_n=len(multi), multi_pos_mm_p50=float(np.percentile(multi[:, 1], 50)), multi_pos_mm_p95=float(np.percentile(multi[:, 1], 95)),
                         multi_rot_deg_p50=float(np.percentile(multi[:, 2], 50)), multi_rot_deg_p95=float(np.percentile(multi[:, 2], 95)),
                         multi_reproj_px_p95=float(np.percentile(multi[:, 4], 95)),
                         single_n=len(single), single_ambiguous=int(single[:, 3].sum()) if len(single) else 0,
                         single_rot_deg_p95_unflagged=float(np.percentile(single[single[:, 3] == 0][:, 2], 95)) if (single[:, 3] == 0).any() else None)
    print('random:', json.dumps(res['random']))

    # ---- 2. single-tag views (camera above the top face), with and without a prior
    no_prior, with_prior, flagged = [], [], 0
    for k in range(80):
        s = serials[k % 2]
        T_wc = cam_pose(rng, rng.uniform(.30, .42), rng.uniform(80, 89.5), rng.uniform(-180, 180))
        q = A[rng.integers(24)]
        from cube_deploy.core import quat_mul
        q = quat_mul(axis_angle_quat(rng.normal(size=3), math.radians(rng.uniform(0, 6))), q)
        T_wcube = np.eye(4); T_wcube[:3, :3] = quat_to_mat(q); T_wcube[:3, 3] = HOME + rng.uniform(-.01, .01, 3)
        T_cc = np.linalg.inv(T_wc) @ T_wcube
        img, _ = ren.render(T_cc, Ks[s], rng)
        dets = detect_tags(img, det)
        if len([i for i in dets if i < 6]) != 1:
            continue
        e0 = estimate_pose(dets, Ks[s], cube)
        prior = T_cc[:3, :3] @ quat_to_mat(axis_angle_quat(rng.normal(size=3), math.radians(10)))
        e1 = estimate_pose(dets, Ks[s], cube, prior_R=prior)
        if e0 is not None:
            flagged += e0['ambiguous']
            no_prior.append(err(e0['T'], T_cc)[1])
        if e1 is not None:
            with_prior.append(err(e1['T'], T_cc))
    wp = np.array(with_prior)
    res['single_tag'] = dict(views=len(no_prior), flagged_ambiguous=flagged,
                             no_prior_rot_deg_max=float(max(no_prior)) if no_prior else None,
                             with_prior_rot_deg_p95=float(np.percentile(wp[:, 1], 95)) if len(wp) else None,
                             with_prior_pos_mm_p95=float(np.percentile(wp[:, 0], 95)) if len(wp) else None,
                             with_prior_wrong_flip=int((wp[:, 1] > 10).sum()) if len(wp) else None)
    print('single_tag:', json.dumps(res['single_tag']))

    # ---- 3. cube-in-cup calibration recovery for 2 cameras, then fusion of a moved cube
    T_nom, info = nominal_pose()
    truth = {serials[0]: cam_pose(rng, .38, 42, 25), serials[1]: cam_pose(rng, .33, 50, -95)}
    est_wc, cal = {}, {}
    for s in serials:
        T_cc = np.linalg.inv(truth[s]) @ T_nom
        Ts = []
        for _ in range(40):
            img, _ = ren.render(T_cc, Ks[s], rng)
            e = estimate_pose(detect_tags(img, det), Ks[s], cube)
            if e is not None and e['ntags'] >= 2:
                Ts.append(e['T'])
        T_avg, pstd, rstd, nin = average_poses(Ts)
        est_wc[s] = extrinsic(T_avg, T_nom)
        pe, re = err(est_wc[s], truth[s])
        cal[s] = dict(frames=len(Ts), inliers=nin, extrinsic_pos_err_mm=pe, extrinsic_rot_err_deg=re, jitter_mm=pstd, jitter_deg=rstd)
    fused = []
    for k in range(60):
        T_wcube = random_cube_pose(rng, A)
        ests = []
        for s in serials:
            T_cc = np.linalg.inv(truth[s]) @ T_wcube
            img, _ = ren.render(T_cc, Ks[s], rng)
            e = estimate_pose(detect_tags(img, det), Ks[s], cube)
            if e is not None:
                Tw = est_wc[s] @ e['T']
                ests.append(dict(pos=Tw[:3, 3], R=Tw[:3, :3], ntags=e['ntags'], reproj_px=e['reproj_px'], ambiguous=e['ambiguous']))
        if not ests:
            continue
        pos, Rf, dmm, ddeg = fuse(ests)
        Tf = np.eye(4); Tf[:3, :3] = Rf; Tf[:3, 3] = pos
        up, tip = face_labels(Rf); up_t, tip_t = face_labels(T_wcube[:3, :3])
        fused.append(err(Tf, T_wcube) + ((up, tip) == (up_t, tip_t), dmm or 0, ddeg or 0))
    F = np.array(fused, float)
    res['calibration'] = dict(nominal=info['source'], cams=cal, fused_n=len(F),
                              fused_pos_mm_p95=float(np.percentile(F[:, 0], 95)), fused_rot_deg_p95=float(np.percentile(F[:, 1], 95)),
                              face_labels_correct=float(F[:, 2].mean()), cam_disagree_mm_p95=float(np.percentile(F[:, 3], 95)),
                              cam_disagree_deg_p95=float(np.percentile(F[:, 4], 95)))
    print('calibration:', json.dumps(res['calibration']))

    checks = {
        'no wrong ids': wrong_ids == 0,
        'multi-tag pos p95 < 2 mm': res['random']['multi_pos_mm_p95'] < 2,
        'multi-tag rot p95 < 1.5 deg': res['random']['multi_rot_deg_p95'] < 1.5,
        'single-tag with prior: no wrong flip': res['single_tag']['with_prior_wrong_flip'] == 0,
        # absolute extrinsic carries the ~1 mm subpix range bias; it cancels for cube poses near the calibration pose
        'calib extrinsic < 2 mm / 0.5 deg': all(c['extrinsic_pos_err_mm'] < 2 and c['extrinsic_rot_err_deg'] < .5 for c in cal.values()),
        'fused moved cube p95 < 2 mm / 1.5 deg': res['calibration']['fused_pos_mm_p95'] < 2 and res['calibration']['fused_rot_deg_p95'] < 1.5,
        'face labels all correct': res['calibration']['face_labels_correct'] == 1.0,
    }
    res['checks'] = checks
    out = ROOT / 'tests' / 'tracker_synthetic_result.json'
    out.write_text(json.dumps(res, indent=1, default=float))
    for k, v in checks.items():
        print(('PASS ' if v else 'FAIL ') + k)
    print('wrote', out)
    if not all(checks.values()):
        sys.exit(1)


if __name__ == '__main__':
    main()
