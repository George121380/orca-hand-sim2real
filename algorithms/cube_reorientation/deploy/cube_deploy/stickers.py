"""Check that the six stickers are on the right faces and the right way round, by turning the cube in front of a camera.

  python -m cube_deploy.stickers                 # cam6 (346222073068), 40 s; turn the cube slowly so 2-3 faces show
  python -m cube_deploy.stickers --images a.png b.png ...   # offline, on saved frames

For every frame that shows two or more tags, each pair of tags is fitted with ONE rigid cube pose (joint PnP on
both tags' corners from cube_55mm.json). Correctly placed stickers reproject within a few pixels; a sticker that
is rotated or on the wrong face cannot be fitted together with its neighbours. For a failing pair the tool also
tries "this sticker is rotated by 90/180/270 deg" and "this sticker sits on another face" to say what to fix.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import time

import cv2
import numpy as np

from .tracker import MIN_SIDE_PX, _side_px, detect_tags, load_cube, make_detector

OK_PX, BAD_PX = 2.5, 6.0
FACE_NAME = {0: 'right', 1: 'left', 2: 'back', 3: 'front', 4: 'top', 5: 'bottom'}
ROT_TXT = {1: 'rotated 90 deg counter-clockwise', 2: 'rotated 180 deg', 3: 'rotated 90 deg clockwise'}     # fix for a sticker found rotated CW by k*90 deg


def fit(obj, img, K):
    """RMS reprojection error (px) of one rigid pose fitted to all points."""
    obj = np.asarray(obj, np.float64).reshape(-1, 3); img = np.asarray(img, np.float64).reshape(-1, 2)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return 1e9
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, None, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    if (cv2.Rodrigues(rvec)[0] @ obj.T + tvec)[2].min() <= 0:  # points behind the camera
        return 1e9
    return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, 1))))


def analyse_frame(dets, K, cube):
    """Per pair (i, j): dict(err, hyp) where hyp = best explanation if the pair does not fit."""
    ids = [i for i in sorted(dets) if i in cube and _side_px(dets[i]) >= MIN_SIDE_PX]
    out = {}
    for i, j in itertools.combinations(ids, 2):
        e = fit(np.vstack([cube[i]['corners'], cube[j]['corners']]), np.vstack([dets[i], dets[j]]), K)
        res = dict(err=e, hyp=None)
        if e > BAD_PX:
            best = (e, None)
            for moved, fixed in ((j, i), (i, j)):
                for face in range(6):
                    if face == fixed:
                        continue
                    for k in range(4):
                        if face == moved and k == 0:
                            continue
                        obj_m = np.roll(cube[face]['corners'], -k, axis=0)       # marker corner m at model corner (m+k)%4
                        ee = fit(np.vstack([cube[fixed]['corners'], obj_m]), np.vstack([dets[fixed], dets[moved]]), K)
                        if ee < best[0]:
                            best = (ee, (moved, face, k))
            if best[1] is not None and best[0] < OK_PX:
                res['hyp'] = best[1]
        out[(i, j)] = res
    return out


class Tally:
    def __init__(self):
        self.pair = collections.defaultdict(lambda: [0, 0])          # (i, j) -> [good, bad]
        self.hyp = collections.defaultdict(collections.Counter)      # tag -> Counter((face, k))
        self.frames = 0

    def add(self, res):
        if res:
            self.frames += 1
        for p, r in res.items():
            if r['err'] < OK_PX:
                self.pair[p][0] += 1
            elif r['err'] > BAD_PX:
                self.pair[p][1] += 1
                if r['hyp']:
                    m, face, k = r['hyp']
                    self.hyp[m][(face, k)] += 1

    def verdict(self, min_n=5):
        good_pairs = {p for p, (g, b) in self.pair.items() if g + b >= min_n and g >= 3 * b}
        bad_pairs = {p for p, (g, b) in self.pair.items() if g + b >= min_n and b > 3 * g}
        seen = {t for p in self.pair for t in p}
        lines, status = [], {}
        for t in range(6):
            ok_with = sorted({x for p in good_pairs if t in p for x in p if x != t})
            bad_with = sorted({x for p in bad_pairs if t in p for x in p if x != t})
            if t not in seen:
                status[t] = 'unseen'
            elif ok_with:
                status[t] = 'ok'
            elif bad_with:
                status[t] = 'bad'
            else:
                status[t] = 'unknown'
        for t in range(6):
            s = status[t]
            if s == 'ok':
                lines.append(f'  ID{t} ({FACE_NAME[t]}): correct')
            elif s == 'unseen':
                lines.append(f'  ID{t} ({FACE_NAME[t]}): not seen yet - turn the cube so it shows together with a neighbouring face')
            elif s == 'unknown':
                lines.append(f'  ID{t} ({FACE_NAME[t]}): not enough data yet - keep turning')
            else:
                fix = ''
                if self.hyp[t]:
                    (face, k), n = self.hyp[t].most_common(1)[0]
                    if face == t:
                        fix = f': sticker orientation is wrong, it should be {ROT_TXT[k]} (seen from outside)'
                    else:
                        fix = f': it seems to be on the {FACE_NAME[face]} face (where ID{face} belongs)' + (f', and {ROT_TXT[k]}' if k else '')
                lines.append(f'  ID{t} ({FACE_NAME[t]}): wrong{fix}')
        all_ok = all(status[t] == 'ok' for t in range(6))
        return all_ok, status, lines


def report(t, pairs=True):
    all_ok, status, lines = t.verdict()
    print(f'\nAnalysed {t.frames} frames (with at least two tags in view)')
    if pairs:
        for (i, j), (g, b) in sorted(t.pair.items()):
            print(f'    ID{i}-ID{j}: consistent in {g} frames, inconsistent in {b}')
    print('\n'.join(lines))
    print('Result:', 'all six stickers are correct.' if all_ok else 'not all confirmed yet (see above); page 2 of the sticker sheet shows the layout.')
    return all_ok


def from_camera(serial, seconds):
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    ctx = rs.context()
    usb = [d for d in ctx.devices if d.get_info(rs.camera_info.serial_number) == serial][0].get_info(rs.camera_info.usb_type_descriptor)
    cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15 if usb.startswith('2') else 30)
    prof = pipe.start(cfg)
    it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1]], float)
    return pipe, K


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--serial', default='346222073068')
    ap.add_argument('--seconds', type=float, default=40)
    ap.add_argument('--images', nargs='*', help='offline: image files (needs --K fx fy cx cy)')
    ap.add_argument('--K', nargs=4, type=float, default=[913.98, 913.32, 649.12, 381.01])
    a = ap.parse_args()
    cube, det, t = load_cube(), make_detector(), Tally()
    if a.images:
        K = np.array([[a.K[0], 0, a.K[2]], [0, a.K[1], a.K[3]], [0, 0, 1]])
        for p in a.images:
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            t.add(analyse_frame(detect_tags(g, det), K, cube))
        return report(t)
    print('Turn the cube slowly 25-50 cm in front of the camera so that every pair of neighbouring faces is seen together, especially top/bottom with each side.')
    pipe, K = from_camera(a.serial, a.seconds)
    t0 = last = time.monotonic()
    try:
        while time.monotonic() - t0 < a.seconds:
            fr = pipe.wait_for_frames(2000)
            g = cv2.cvtColor(np.asanyarray(fr.get_color_frame().get_data()), cv2.COLOR_BGR2GRAY)
            dets = detect_tags(g, det)
            t.add(analyse_frame(dets, K, cube))
            if time.monotonic() - last > 2:
                last = time.monotonic()
                _, status, _ = t.verdict()
                print(f'{last - t0:4.0f}s  in view {sorted(i for i in dets if i < 6)}  '
                      + '  '.join(f'ID{k}:{ {"ok": "ok", "bad": "BAD", "unseen": "-", "unknown": "?"}[v] }' for k, v in status.items()), flush=True)
                if all(v == 'ok' for v in status.values()) and t.frames > 60:
                    break
    finally:
        pipe.stop()
    return report(t, pairs=False)


if __name__ == '__main__':
    main()
