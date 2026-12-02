"""Overlay video for a recorded live run: the tracked cube's six faces painted in fixed colours on both camera views,
and a goal cube (same colours, seen from the same camera) in the corner. Match the colours = goal reached.
  python tools/render_overlay.py runs/live-YYYYmmdd-HHMMSS        -> <run>/overlay.mp4 (H.264, faststart)
Needs a run recorded with --record by a run.py that logs t_start_mono, calib_data and intrinsics.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from cube_deploy.core import Planner, quat_angle, quat_conj, quat_mul, quat_to_mat  # noqa: E402

CAMS = ['216122070002', '346222073068']
CAM_NAME = {'216122070002': 'cam5 (pinky side)', '346222073068': 'cam6 (fingertip side)'}
# face colours (RGB) by tag id: +x ID0, -x ID1, +y ID2, -y ID3, +z ID4, -z ID5
COLORS = {0: (230, 40, 40), 1: (255, 150, 0), 2: (40, 190, 60), 3: (40, 110, 240), 4: (250, 220, 0), 5: (180, 60, 210)}
FACES = {0: (0, 1), 1: (0, -1), 2: (1, 1), 3: (1, -1), 4: (2, 1), 5: (2, -1)}     # id -> (axis, sign)
H = .0275
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
SCALE = .5                                                                       # recorded frames are half size


def face_quads(h=H):
    out = {}
    for fid, (ax, sg) in FACES.items():
        u, v = [i for i in range(3) if i != ax]
        pts = []
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = np.zeros(3); p[ax] = sg * h; p[u] = a * h; p[v] = b * h; pts.append(p)
        n = np.zeros(3); n[ax] = sg
        out[fid] = (np.array(pts), n)
    return out


QUADS = face_quads()


def draw_cube(img, R_cw, t_cw, K, R_obj, p_obj, alpha=.5, outline=2, offset=(0, 0)):
    """Paint the visible faces of a cube with pose (R_obj, p_obj) in world, camera (R_cw, t_cw: world -> camera)."""
    polys = []
    for fid, (pts, n) in QUADS.items():
        Pw = pts @ R_obj.T + p_obj
        Pc = Pw @ R_cw.T + t_cw
        if (Pc[:, 2] <= .01).any():
            continue
        nc = R_cw @ (R_obj @ n)
        if nc @ Pc.mean(0) >= 0:          # facing away from the camera
            continue
        uv = (Pc @ K.T); uv = uv[:, :2] / uv[:, 2:] + np.array(offset)
        polys.append((Pc[:, 2].mean(), fid, uv.astype(np.int32)))
    polys.sort(key=lambda x: -x[0])
    over = img.copy()
    for _, fid, uv in polys:
        cv2.fillConvexPoly(over, uv, COLORS[fid][::-1], lineType=cv2.LINE_AA)
    cv2.addWeighted(over, alpha, img, 1 - alpha, 0, img)
    for _, fid, uv in polys:
        cv2.polylines(img, [uv], True, (255, 255, 255), outline, lineType=cv2.LINE_AA)


def describe(R):
    """Chinese label of a face-aligned orientation: which tag faces up and which toward the fingertips."""
    def toward(w):
        d = R.T @ w
        k = int(np.argmax(np.abs(d))); return {(0, 1): 0, (0, -1): 1, (1, 1): 2, (1, -1): 3, (2, 1): 4, (2, -1): 5}[(k, int(np.sign(d[k])))]
    return f'ID{toward(np.array([0, 0, 1.]))} up, ID{toward(np.array([1., 0, 0]))} to fingertips'


def text(img, lines, xy, size=17, fill=(255, 255, 255), bg=(0, 0, 0, 150)):
    pil = Image.fromarray(img[..., ::-1]).convert('RGBA'); lay = Image.new('RGBA', pil.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay); f = ImageFont.truetype(FONT, size)
    x, y = xy
    w = max(d.textlength(s, font=f) for s, _ in lines) + 14; hgt = len(lines) * (size + 6) + 8
    d.rounded_rectangle([x, y, x + w, y + hgt], 6, fill=bg)
    for i, (s, col) in enumerate(lines):
        d.text((x + 7, y + 4 + i * (size + 6)), s, font=f, fill=col or fill)
    out = Image.alpha_composite(pil, lay).convert('RGB')
    img[:] = np.asarray(out)[..., ::-1]


def legend(img, y):
    pil = Image.fromarray(img[..., ::-1]); d = ImageDraw.Draw(pil); f = ImageFont.truetype(FONT, 15)
    x = 10
    for fid in range(6):
        d.rectangle([x, y, x + 16, y + 16], fill=COLORS[fid], outline=(255, 255, 255)); d.text((x + 21, y - 2), f'ID{fid}', font=f, fill=(255, 255, 255))
        x += 68
    img[:] = np.asarray(pil)[..., ::-1]


def main(run):
    run = Path(run)
    meta = json.loads((run / 'events.json').read_text())
    meta = meta["meta"]
    z = np.load(run / 'steps.npz')
    t0 = meta['t_start_mono']; calib = meta['calib_data']; intr = meta['intrinsics']
    planner = Planner()
    T = z['t'] + t0
    files = {c: sorted((run / 'frames').glob(f'{c}_*.jpg'), key=lambda p: float(p.stem.split('_')[1])) for c in CAMS}
    ts = {c: np.array([float(p.stem.split('_')[1]) for p in files[c]]) for c in CAMS}
    K = {c: np.array([[intr[c]['fx'], 0, intr[c]['ppx']], [0, intr[c]['fy'], intr[c]['ppy']], [0, 0, 1]]) * np.array([[SCALE], [SCALE], [1]]) for c in CAMS}
    Tcw = {c: np.linalg.inv(np.array(calib[c]['T_world_cam'])) for c in CAMS}
    start, end = max(ts[c][0] for c in CAMS), min(ts[c][-1] for c in CAMS)
    reached_t = [T[k] for k in range(1, len(T)) if z['reached'][k] > z['reached'][k - 1]]
    with tempfile.TemporaryDirectory() as td:
        n = 0
        for t in np.arange(start, end, .1):
            views = []
            k = int(np.searchsorted(T, t)) - 1
            running = 0 <= k < len(T)
            for c in CAMS:
                i = int(np.argmin(np.abs(ts[c] - t))); img = cv2.imread(str(files[c][i]))
                R_cw, t_cw = Tcw[c][:3, :3], Tcw[c][:3, 3]
                if running:
                    draw_cube(img, R_cw, t_cw, K[c], quat_to_mat(z['cube_quat'][k]), z['cube_pos'][k], alpha=.45)
                    # goal inset: final target, same camera rotation, fixed distance, top-right corner
                    Rg = quat_to_mat(planner.A[int(z['target_idx'][k])])
                    box = 124; x0, y0 = img.shape[1] - box - 8, 8
                    canvas = np.full((box, box, 3), 40, np.uint8)
                    dist = .40                                                  # goal cube on the optical axis, 40 cm away
                    p_goal = R_cw.T @ (np.array([0, 0, dist]) - t_cw)
                    cc = (K[c] @ np.array([0, 0, dist]))[:2] / dist
                    draw_cube(canvas, R_cw, t_cw, K[c], Rg, p_goal, alpha=.95, outline=1,
                              offset=(box / 2 - cc[0], box / 2 - 6 - cc[1]))
                    img[y0:y0 + box, x0:x0 + box] = canvas
                    cv2.rectangle(img, (x0, y0), (x0 + box, y0 + box), (255, 255, 255), 1)
                    text(img, [('goal', None)], (x0 + box // 2 - 22, y0 + box - 26), size=14, bg=(0, 0, 0, 0))
                text(img, [(CAM_NAME[c], None)], (img.shape[1] - 170, img.shape[0] - 34), size=14)
                views.append(img)
            row = np.hstack(views)
            if running:
                d = float(np.degrees(quat_angle(quat_mul(planner.A[int(z['target_idx'][k])], quat_conj(z['cube_quat'][k])))))
                lines = [(f'{t - t0:5.1f} s   targets reached: {int(z["reached"][k])}', None),
                         (f'goal: {describe(quat_to_mat(planner.A[int(z["target_idx"][k])]))}', None),
                         (f'{d:4.0f} deg from the goal (< 23 deg counts as reached)', (120, 255, 140) if d < 23 else None)]
                if any(0 <= t - r < 1.0 for r in reached_t):
                    lines.append(('reached - next goal', (120, 255, 140)))
            else:
                lines = [('waiting (starts once the cube has settled)' if t < t0 else 'finished', None)]
            text(row, lines, (8, 8), size=16)
            legend(row, row.shape[0] - 26)
            cv2.imwrite(f'{td}/{n:05d}.jpg', row, [cv2.IMWRITE_JPEG_QUALITY, 90]); n += 1
        out = run / 'overlay.mp4'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '10', '-i', f'{td}/%05d.jpg', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-movflags', '+faststart', str(out)], check=True)
    print('wrote', out, n, 'frames')


if __name__ == '__main__':
    main(sys.argv[1])
