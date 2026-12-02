"""Overlay video v2 (English) for a recorded live run.
 - The painted cube is re-estimated in every recorded frame from that camera's own tag detections, so it sits on the
   real cube (v1 drew the controller's fused pose, which lags the image by 50-150 ms).
 - Short captions: time + targets reached, error to goal.
 - Goal reached: the completed goal cube flies from the corner inset onto the real cube and the cube flashes green;
   the next goal fades into the inset.
  python tools/render_overlay2.py runs/live-YYYYmmdd-HHMMSS   -> <run>/overlay.mp4 (20 fps, H.264, faststart)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'tools'))
import render_overlay as RO                                                     # noqa: E402
from cube_deploy.core import Planner, quat_angle, quat_conj, quat_mul, quat_to_mat  # noqa: E402
from cube_deploy.tracker import DIM_MEAN, detect_tags, estimate_pose, load_cube, make_detector  # noqa: E402

FPS = 20
ANIM = 0.7            # s: goal cube flies to the hand
FLASH = 0.35          # s: green outline after arrival
HOLD = 0.25           # s: reuse the last per-frame pose when a frame has no detection
BG = 40
CAM_SHORT = {'216122070002': 'camera 5', '346222073068': 'camera 6'}
I3, Z3 = np.eye(3), np.zeros(3)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def detect_all(files, K, cube):
    """Per-frame cube pose (4x4 cam <- cube) or None, detected on the half-size recorded frames (upsampled x2)."""
    det = make_detector(); out = []; prior = None
    for f in files:
        g = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2GRAY)
        if g.mean() < DIM_MEAN:
            g = clahe.apply(g)
        up = cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        dets = {i: c / 2 for i, c in detect_tags(up, det).items()}
        est = estimate_pose(dets, K, cube, prior_R=prior) if dets else None
        if est is not None and not est['ambiguous']:
            prior = est['T'][:3, :3]; out.append(est['T'])
        else:
            out.append(None)
    return out


def goal_sprite(R_cw, t_cw, K, Rg, box=124):
    """The goal cube as seen from this camera (rotation only), centred in a box; returns (BGR canvas, alpha mask)."""
    canvas = np.full((box, box, 3), BG, np.uint8)
    dist = .40
    p_goal = R_cw.T @ (np.array([0, 0, dist]) - t_cw)
    cc = (K @ np.array([0, 0, dist]))[:2] / dist
    RO.draw_cube(canvas, R_cw, t_cw, K, Rg, p_goal, alpha=.95, outline=1, offset=(box / 2 - cc[0], box / 2 - cc[1]))
    mask = (np.abs(canvas.astype(int) - BG).sum(-1) > 6).astype(np.float32)
    return canvas, mask


def cube_px(K, R_cam_obj, p_cam_obj):
    """Projected centre and size (bbox diagonal, px) of the cube."""
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * RO.H
    P = corners @ R_cam_obj.T + p_cam_obj
    uv = (P @ K.T); uv = uv[:, :2] / uv[:, 2:]
    c = (K @ p_cam_obj)[:2] / p_cam_obj[2]
    return c, float(np.linalg.norm(uv.max(0) - uv.min(0)))


def paste(img, sprite, mask, centre, scale, alpha):
    if scale <= .05 or alpha <= .01:
        return
    s = max(4, int(round(sprite.shape[0] * scale)))
    sp = cv2.resize(sprite, (s, s), interpolation=cv2.INTER_LINEAR)
    m = cv2.resize(mask, (s, s), interpolation=cv2.INTER_LINEAR)[..., None] * alpha
    x0, y0 = int(round(centre[0] - s / 2)), int(round(centre[1] - s / 2))
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(img.shape[1], x0 + s), min(img.shape[0], y0 + s)
    if xb <= xa or yb <= ya:
        return
    roi = img[ya:yb, xa:xb].astype(np.float32)
    spr = sp[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.float32); mm = m[ya - y0:yb - y0, xa - x0:xb - x0]
    img[ya:yb, xa:xb] = (roi * (1 - mm) + spr * mm).astype(np.uint8)


def outline(img, K, R, p, col=(80, 255, 120), th=4):
    for fid, (pts, n) in RO.QUADS.items():
        Pc = pts @ R.T + p
        if (Pc[:, 2] <= .01).any() or (R @ n) @ Pc.mean(0) >= 0:
            continue
        uv = (Pc @ K.T); uv = (uv[:, :2] / uv[:, 2:]).astype(np.int32)
        cv2.polylines(img, [uv], True, col, th, lineType=cv2.LINE_AA)


def main(run):
    run = Path(run)
    ev = json.loads((run / 'events.json').read_text()); meta = ev['meta']
    z = np.load(run / 'steps.npz')
    t0 = meta['t_start_mono']; calib = meta['calib_data']; intr = meta['intrinsics']
    planner = Planner(); cube = load_cube()
    T = z['t'] + t0
    cams = RO.CAMS
    files = {c: sorted((run / 'frames').glob(f'{c}_*.jpg'), key=lambda p: float(p.stem.split('_')[1])) for c in cams}
    ts = {c: np.array([float(p.stem.split('_')[1]) for p in files[c]]) for c in cams}
    K = {c: np.array([[intr[c]['fx'], 0, intr[c]['ppx']], [0, intr[c]['fy'], intr[c]['ppy']], [0, 0, 1]]) * np.array([[RO.SCALE], [RO.SCALE], [1]]) for c in cams}
    Tcw = {c: np.linalg.inv(np.array(calib[c]['T_world_cam'])) for c in cams}
    poses = {c: detect_all(files[c], K[c], cube) for c in cams}
    for c in cams:
        print(f'{c}: per-frame detection {np.mean([p is not None for p in poses[c]]):.0%} of {len(poses[c])} frames', flush=True)
    start, end = max(ts[c][0] for c in cams), min(ts[c][-1] for c in cams)
    reach = [(T[k], int(z['target_idx'][k - 1])) for k in range(1, len(T)) if z['reached'][k] > z['reached'][k - 1]]
    with tempfile.TemporaryDirectory() as td:
        n = 0
        for t in np.arange(start, end, 1 / FPS):
            k = int(np.searchsorted(T, t)) - 1
            running = 0 <= k < len(T)
            anim = [(tr, g) for tr, g in reach if 0 <= t - tr < ANIM + FLASH]
            views = []
            for c in cams:
                i = int(np.argmin(np.abs(ts[c] - t))); img = cv2.imread(str(files[c][i]))
                R_cw, t_cw = Tcw[c][:3, :3], Tcw[c][:3, 3]
                # cube pose in this camera: this frame's detection, else a recent one, else the logged (fused) pose
                Tc = poses[c][i]
                if Tc is None:
                    for j in range(i - 1, -1, -1):
                        if ts[c][i] - ts[c][j] > HOLD:
                            break
                        if poses[c][j] is not None:
                            Tc = poses[c][j]; break
                if Tc is not None:
                    R_obj, p_obj = Tc[:3, :3], Tc[:3, 3]
                elif running:
                    R_obj, p_obj = R_cw @ quat_to_mat(z['cube_quat'][k]), R_cw @ z['cube_pos'][k] + t_cw
                else:
                    R_obj = None
                if running and R_obj is not None:
                    RO.draw_cube(img, I3, Z3, K[c], R_obj, p_obj, alpha=.45)
                if running:
                    box = 124; x0, y0 = img.shape[1] - box - 8, 8
                    spr, msk = goal_sprite(R_cw, t_cw, K[c], quat_to_mat(planner.A[int(z['target_idx'][k])]), box)
                    fade = 1.0
                    if anim:
                        u = (t - anim[-1][0]) / ANIM
                        fade = float(np.clip(u, 0, 1))                       # next goal fades in
                    inset = np.full((box, box, 3), BG, np.uint8)
                    paste(inset, spr, msk, (box / 2, box / 2), 1.0, fade)
                    img[y0:y0 + box, x0:x0 + box] = inset
                    cv2.rectangle(img, (x0, y0), (x0 + box, y0 + box), (255, 255, 255), 1)
                    RO.text(img, [('goal', None)], (x0 + box // 2 - 18, y0 + box - 24), size=13, bg=(0, 0, 0, 0))
                    for tr, gdone in anim:
                        u = (t - tr) / ANIM
                        if u < 1 and R_obj is not None:                       # completed goal flies onto the cube
                            s = .5 - .5 * np.cos(np.pi * u)
                            spr_d, msk_d = goal_sprite(R_cw, t_cw, K[c], quat_to_mat(planner.A[gdone]), box)
                            c_cube, size_cube = cube_px(K[c], R_obj, p_obj)
                            ys, xs = np.nonzero(msk_d)
                            size_sp = float(np.hypot(np.ptp(xs), np.ptp(ys))) if len(xs) else box
                            a0 = np.array([x0 + box / 2, y0 + box / 2])
                            ctr = (1 - s) * a0 + s * c_cube
                            sc = (1 - s) + s * size_cube / max(size_sp, 1)
                            paste(img, spr_d, msk_d, ctr, sc, 1.0 if u < .85 else (1 - u) / .15)
                        elif u >= 1 and R_obj is not None:                    # arrival flash
                            outline(img, K[c], R_obj, p_obj)
                RO.text(img, [(CAM_SHORT[c], None)], (img.shape[1] - 92, img.shape[0] - 30), size=13)
                views.append(img)
            row = np.hstack(views)
            if running:
                d = float(np.degrees(quat_angle(quat_mul(planner.A[int(z['target_idx'][k])], quat_conj(z['cube_quat'][k])))))
                if anim:
                    l2 = ('goal reached!', (120, 255, 140))
                else:
                    l2 = (f'error {d:3.0f}\N{DEGREE SIGN}', (120, 255, 140) if d < 23 else None)
                lines = [(f'{t - t0:5.1f} s   reached {int(z["reached"][k])}', None), l2]
            else:
                lines = [('waiting' if t < t0 else 'finished', None)]
            RO.text(row, lines, (8, 8), size=17)
            cv2.imwrite(f'{td}/{n:05d}.jpg', row, [cv2.IMWRITE_JPEG_QUALITY, 90]); n += 1
        out = run / 'overlay.mp4'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(FPS), '-i', f'{td}/%05d.jpg', '-c:v', 'libx264',
                        '-pix_fmt', 'yuv420p', '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-movflags', '+faststart', str(out)], check=True)
    print('wrote', out, n, 'frames')


if __name__ == '__main__':
    main(sys.argv[1])
