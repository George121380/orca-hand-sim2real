"""Cube pose from the six AprilTags (36h11, IDs 0-5) seen by one or more RealSense colour cameras.

Per camera: detect tags -> joint PnP over all visible cube-tag corners -> cube pose in the camera frame.
With a calibration file (cube_deploy.calib), poses go to the world frame (palm-up training frame) and the
cameras are fused. Pure functions (`detect_tags`, `estimate_pose`, `fuse`) work on plain images so the
synthetic test can drive exactly the same code path.

  python -m cube_deploy.tracker --calib calib/latest.json --seconds 20
  python -m cube_deploy.tracker --raw --seconds 10            # camera-frame poses, no calibration
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .core import ASSETS, FACE_AXES, mat_to_quat, quat_to_mat

CUBE_IDS = tuple(range(6))
BASE_TAG_ID, BASE_TAG_SIZE = 320, 0.020
DEFAULT_SERIALS = ('216122070002', '346222073068')   # cam5 D435 (USB2), cam6 D435i (USB3)
MIN_SIDE_PX = 18.0        # ignore tags smaller than this (unreliable corners)
MAX_REPROJ_PX = 3.0       # reject a camera pose whose RMS corner error exceeds this
FUSE_WINDOW_S = 0.07      # camera estimates closer in time than this are fused
PRIOR_MAX_AGE_S = 0.5     # single-tag ambiguity is resolved with a prior no older than this


# ---------------------------------------------------------------- model / detection
def load_cube(cube_json=ASSETS / 'cube_55mm.json'):
    """{tag id: dict(corners (4,3) cube frame, T_cube_tag 4x4, half=black/2)} from the cube geometry file."""
    d = json.loads(Path(cube_json).read_text())
    out = {}
    for t in d['tags']:
        u, v, c = (np.array(t[k], float) for k in ('u', 'v', 'center_m'))
        n = np.cross(u, v)
        assert n @ c > 0, f'tag {t["id"]}: u x v must point out of the cube'
        T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = u, v, n, c
        out[int(t['id'])] = dict(corners=np.array(t['corners_m'], float), T_cube_tag=T, half=t['black_size_m'] / 2)
    return out


# In a dark room (lab lights off) tag contrast is only a few grey levels and the detector's fixed adaptive-threshold
# constant (7) misses every tag; CLAHE first restores detection (2026-12-01 night: camera 6 0% -> 100% of frames).
# Only applied when the frame mean is below DIM_MEAN, so normal lighting is processed exactly as before.
DIM_MEAN = 40


def make_detector(refine='subpix'):
    """36h11 detector. 'subpix' (default): ~2-10 ms/frame, ~0.9 mm range bias that the cube-in-cup calibration
    absorbs; 'apriltag': ~0.1 mm bias but ~100 ms/frame (too slow for 30 fps)."""
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG if refine == 'apriltag' else cv2.aruco.CORNER_REFINE_SUBPIX
    p.cornerRefinementWinSize = 4
    p.cornerRefinementMaxIterations = 40
    p.cornerRefinementMinAccuracy = 0.01
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), p)


def detect_tags(gray, detector):
    """{id: (4,2) float corners in OpenCV order TL, TR, BR, BL} for every decoded 36h11 tag."""
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.flatten(), corners)}


def _side_px(c):
    return float(np.mean(np.linalg.norm(c - np.roll(c, 1, axis=0), axis=1)))


def _rt_to_T(rvec, tvec):
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, float).reshape(3, 1))[0]; T[:3, 3] = np.ravel(tvec)
    return T


def _rot_angle_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(min(1.0, max(-1.0, c))))


def _reproj_rms(obj, img, T, K):
    p, _ = cv2.projectPoints(obj, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, None)
    return float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - img) ** 2, axis=1))))


def _faces_camera(T, ids, cube):
    """Every used tag's outward normal points toward the camera."""
    for i in ids:
        Tt = T @ cube[i]['T_cube_tag']
        if Tt[:3, 2] @ Tt[:3, 3] >= 0:
            return False
    return True


def estimate_pose(dets, K, cube, prior_R=None, max_reproj=MAX_REPROJ_PX):
    """Cube pose in the camera frame from tag detections.

    prior_R: expected R_cam_cube (e.g. from the last fused pose) used to pick between the two planar
    solutions when only one tag is visible. Returns dict(T (4x4 cam<-cube), ntags, ids, reproj_px,
    ambiguous) or None."""
    ids = [i for i in sorted(dets) if i in cube and _side_px(dets[i]) >= MIN_SIDE_PX]
    if not ids:
        return None
    for _ in range(2):                      # second pass drops the worst tag if the fit is poor
        obj = np.concatenate([cube[i]['corners'] for i in ids])
        img = np.concatenate([dets[i] for i in ids])
        cands = []
        big = max(ids, key=lambda i: _side_px(dets[i]))
        h = cube[big]['half']
        sq = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(sq, dets[big], K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        for r, t in zip(rvecs[:n], tvecs[:n]):
            cands.append(_rt_to_T(r, t) @ np.linalg.inv(cube[big]['T_cube_tag']))
        if len(ids) >= 2:
            ok, r, t = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_SQPNP)
            if ok:
                cands.append(_rt_to_T(r, t))
        sols = []
        for T in cands:
            r, t = cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].reshape(3, 1).copy()
            r, t = cv2.solvePnPRefineLM(obj, img, K, None, r, t)
            Tr = _rt_to_T(r, t)
            if Tr[2, 3] <= 0 or not _faces_camera(Tr, ids, cube):
                continue
            sols.append((_reproj_rms(obj, img, Tr, K), Tr))
        if not sols:
            return None
        sols.sort(key=lambda s: s[0])
        err, T = sols[0]
        ambiguous = False
        if len(ids) == 1 and len(sols) > 1:
            other_err, other = sols[1]
            distinct = _rot_angle_deg(T[:3, :3], other[:3, :3]) > 5
            if distinct and other_err < max(2.0 * err, err + 0.3):
                if prior_R is not None:
                    da, db = _rot_angle_deg(prior_R, T[:3, :3]), _rot_angle_deg(prior_R, other[:3, :3])
                    if db < da:
                        err, T = other_err, other
                else:
                    ambiguous = True
        if err <= max_reproj:
            return dict(T=T, ntags=len(ids), ids=ids, reproj_px=err, ambiguous=ambiguous)
        if len(ids) < 3:
            return None
        per = [(_reproj_rms(cube[i]['corners'], dets[i], T, K), i) for i in ids]
        ids = [i for _, i in sorted(per)[:-1]]
    return None


def fuse(ests):
    """Fuse world-frame estimates [dict(pos, R, ntags, reproj_px, ambiguous)] -> (pos, R, disagree_mm, disagree_deg)."""
    good = [e for e in ests if not e['ambiguous']] or ests
    w = np.array([4 * e['ntags'] / (e['reproj_px'] ** 2 + .25) for e in good])
    w = w / w.sum()
    pos = sum(wi * e['pos'] for wi, e in zip(w, good))
    best = good[int(np.argmax(w))]
    q0 = mat_to_quat(best['R'])
    acc = np.zeros(4)
    for wi, e in zip(w, good):
        q = mat_to_quat(e['R'])
        acc += wi * (q if q @ q0 >= 0 else -q)
    R = quat_to_mat(acc / np.linalg.norm(acc))
    dmm = ddeg = None
    if len(good) >= 2:
        dmm = max(1000 * float(np.linalg.norm(a['pos'] - b['pos'])) for a in good for b in good)
        ddeg = max(_rot_angle_deg(a['R'], b['R']) for a in good for b in good)
    return pos, R, dmm, ddeg


def face_labels(R):
    """(tag facing world +z, tag facing world +x) for a world-frame cube rotation."""
    def toward(world_axis):
        best, tag = -2, -1
        for t, (ax, sg) in FACE_AXES.items():
            if R[world_axis, ax] * sg > best:
                best, tag = R[world_axis, ax] * sg, t
        return tag
    return toward(2), toward(0)


def load_calib(path):
    d = json.loads(Path(path).read_text())
    return {s: np.array(v['T_world_cam'], float) for s, v in d.items() if isinstance(v, dict) and 'T_world_cam' in v}


# ---------------------------------------------------------------- live cameras
class _Camera(threading.Thread):
    def __init__(self, serial, owner, exposure=None, save_dir=None, save_every=1.0, save_scale=1.0, save_raw=False):
        super().__init__(daemon=True, name=f'cam-{serial}')
        self.serial, self.owner, self.exposure, self.save_dir = serial, owner, exposure, save_dir
        self.save_every, self.save_scale, self.save_raw = save_every, save_scale, save_raw
        self.n_saved = self.n_save_dropped = 0
        self.save_q = None
        if save_dir:
            import queue
            self.save_q = queue.Queue(maxsize=40)
            threading.Thread(target=self._writer, daemon=True, name=f'save-{serial}').start()
        self.running = True
        self.K = None
        self.last = None            # latest camera-frame estimate
        self.base_tag = None        # latest tag-320 detection (debug)
        self.n_frames = self.n_poses = 0
        self.fps = self.detect_ms = 0.0
        self.error = ''
        self.ready = threading.Event()

    def run(self):
        import pyrealsense2 as rs
        try:
            ctx = rs.context()
            dev = [d for d in ctx.devices if d.get_info(rs.camera_info.serial_number) == self.serial]
            if not dev:
                raise RuntimeError(f'camera {self.serial} not connected')
            usb = dev[0].get_info(rs.camera_info.usb_type_descriptor)
            fps = 15 if usb.startswith('2') else 30
            pipe, cfg = rs.pipeline(), rs.config()
            cfg.enable_device(self.serial)
            cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, fps)
            prof = pipe.start(cfg)
            sensor = prof.get_device().first_color_sensor()
            if sensor.supports(rs.option.auto_exposure_priority):
                sensor.set_option(rs.option.auto_exposure_priority, 0)   # keep the frame rate in dim light
            if self.exposure:
                sensor.set_option(rs.option.enable_auto_exposure, 0)
                sensor.set_option(rs.option.exposure, float(self.exposure))
            it = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.K = np.array([[it.fx, 0, it.ppx], [0, it.fy, it.ppy], [0, 0, 1]], float)
            self.intrinsics = dict(width=it.width, height=it.height, fx=it.fx, fy=it.fy, ppx=it.ppx, ppy=it.ppy,
                                   model=str(it.model), coeffs=list(it.coeffs), fps=fps, usb=usb)
        except Exception as ex:      # noqa: BLE001
            self.error = repr(ex); self.ready.set(); return
        self.ready.set()
        det, t_prev, last_save = make_detector(), None, 0.0
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))      # per thread (not shared between cameras)
        try:
            while self.running:
                try:
                    fr = pipe.wait_for_frames(2000)
                except RuntimeError as ex:
                    self.error = f'no frame: {ex}'; continue
                t_cap = time.monotonic()
                img = np.asanyarray(fr.get_color_frame().get_data())
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                t0 = time.perf_counter()
                self.dim = DIM_MEAN > 0 and gray[::8, ::8].mean() < DIM_MEAN
                dets = detect_tags(clahe.apply(gray) if self.dim else gray, det)   # dark room: local contrast first
                prior = self.owner._prior_cam(self.serial, self.last)
                est = estimate_pose(dets, self.K, self.owner.cube, prior)
                self.detect_ms = .9 * self.detect_ms + .1 * 1000 * (time.perf_counter() - t0) if self.n_frames else 1000 * (time.perf_counter() - t0)
                if t_prev is not None:
                    dt = t_cap - t_prev
                    self.fps = .9 * self.fps + .1 / max(dt, 1e-3) if self.fps else 1 / max(dt, 1e-3)
                t_prev = t_cap
                self.n_frames += 1
                if BASE_TAG_ID in dets:
                    self.base_tag = dict(t_capture=t_cap, corners=dets[BASE_TAG_ID])
                if est is not None:
                    est['t_capture'] = t_cap
                    self.last = est; self.n_poses += 1
                    self.owner._on_estimate(self.serial, est)
                if self.save_q is not None and t_cap - last_save >= self.save_every:
                    last_save = t_cap
                    try:                         # written by a separate thread so tracking never waits for the disk
                        self.save_q.put_nowait((img.copy(), dets, est, t_cap))
                    except Exception:            # noqa: BLE001  queue full: drop this frame
                        self.n_save_dropped += 1
        finally:
            pipe.stop()

    def _writer(self):
        while True:
            item = self.save_q.get()
            try:
                self._save(*item); self.n_saved += 1
            except Exception as ex:      # noqa: BLE001  (debug output must never stop tracking)
                self.error = f'save failed: {ex!r}'

    def _save(self, img, dets, est, t):
        vis = img
        for i, c in ({} if self.save_raw else dets).items():
            cv2.polylines(vis, [c.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0) if i in CUBE_IDS else (255, 0, 0), 2)
            cv2.putText(vis, str(i), tuple(int(x) for x in c[0]), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2)
        if est is not None and not self.save_raw:
            T = est['T']
            cv2.drawFrameAxes(vis, self.K, None, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], .04, 2)
        if self.save_scale != 1.0:
            vis = cv2.resize(vis, None, fx=self.save_scale, fy=self.save_scale, interpolation=cv2.INTER_AREA)
        Path(self.save_dir).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(self.save_dir) / f'{self.serial}_{t:.3f}.jpg'), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])


class CubeTracker:
    """Live multi-camera cube tracker. latest() gives the fused world pose (needs a calibration)."""

    def __init__(self, calib_path=None, serials=None, cube_json=ASSETS / 'cube_55mm.json', exposure=None, save_dir=None,
                 save_every=1.0, save_scale=1.0, save_raw=False):
        self.cube = load_cube(cube_json)
        self.T_world_cam = load_calib(calib_path) if calib_path else {}
        if serials is None:
            serials = list(self.T_world_cam) or list(DEFAULT_SERIALS)
        self.serials = list(serials)
        missing = [s for s in self.serials if self.T_world_cam and s not in self.T_world_cam]
        if missing:
            raise ValueError(f'cameras {missing} are not in the calibration {calib_path}')
        self.cams = {s: _Camera(s, self, exposure, save_dir, save_every, save_scale, save_raw) for s in self.serials}
        self.lock = threading.Lock()
        self.world = {}            # serial -> latest world-frame estimate
        self._latest = None
        self.seq = 0

    def start(self, timeout=8.0):
        for c in self.cams.values():
            c.start()
        for c in self.cams.values():
            c.ready.wait(timeout)
        bad = {s: c.error or 'timeout' for s, c in self.cams.items() if c.K is None}
        if bad:
            self.stop()
            raise RuntimeError(f'camera start failed: {bad}')
        return self

    def stop(self):
        for c in self.cams.values():
            c.running = False
        for c in self.cams.values():
            if c.is_alive():
                c.join(timeout=3)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # called from camera threads
    def _prior_cam(self, serial, own_last):
        now = time.monotonic()
        with self.lock:
            lat = self._latest
        if lat is not None and serial in self.T_world_cam and now - lat['t_capture'] < PRIOR_MAX_AGE_S:
            return self.T_world_cam[serial][:3, :3].T @ quat_to_mat(lat['quat'])
        if own_last is not None and now - own_last['t_capture'] < PRIOR_MAX_AGE_S:
            return own_last['T'][:3, :3]
        return None

    def _on_estimate(self, serial, est):
        if serial not in self.T_world_cam:
            return
        Tw = self.T_world_cam[serial] @ est['T']
        e = dict(pos=Tw[:3, 3].copy(), R=Tw[:3, :3].copy(), ntags=est['ntags'], reproj_px=est['reproj_px'],
                 ambiguous=est['ambiguous'], t_capture=est['t_capture'])
        with self.lock:
            self.world[serial] = e
            keys = [s for s, x in self.world.items() if abs(x['t_capture'] - e['t_capture']) <= FUSE_WINDOW_S]
            group = [self.world[s] for s in keys]
            if all(x['ambiguous'] for x in group) and self._latest is None:
                return                                   # no prior and only flip-ambiguous views: skip
            pos, R, dmm, ddeg = fuse(group)
            self.seq += 1
            self._latest = dict(seq=self.seq, t_capture=max(x['t_capture'] for x in group), pos=pos, quat=mat_to_quat(R),
                                ntags=sum(x['ntags'] for x in group), disagree_mm=dmm, disagree_deg=ddeg,
                                cams={s: dict(ntags=self.world[s]['ntags'], reproj_px=self.world[s]['reproj_px'],
                                              pos=self.world[s]['pos'], quat=mat_to_quat(self.world[s]['R'])) for s in keys})

    # public
    def latest(self):
        with self.lock:
            return None if self._latest is None else dict(self._latest)

    def camera_pose(self, serial):
        e = self.cams[serial].last
        if e is None:
            return None
        return dict(pos=e['T'][:3, 3].copy(), quat=mat_to_quat(e['T'][:3, :3]), ntags=e['ntags'], reproj_px=e['reproj_px'],
                    t_capture=e['t_capture'], ambiguous=e['ambiguous'], T=e['T'].copy())

    def intrinsics(self, serial):
        return getattr(self.cams[serial], 'intrinsics', None)

    def stats(self):
        return {s: dict(fps=round(c.fps, 1), detect_ms=round(c.detect_ms, 1), frames=c.n_frames, poses=c.n_poses,
                        error=c.error, base_tag_seen=c.base_tag is not None) for s, c in self.cams.items()}


def main():
    ap = argparse.ArgumentParser(description='Live cube tracking (prints at ~5 Hz)')
    ap.add_argument('--calib', default=None, help='calibration JSON from cube_deploy.calib (world-frame output)')
    ap.add_argument('--raw', action='store_true', help='camera-frame poses only (no calibration needed)')
    ap.add_argument('--serials', default=None, help='comma-separated camera serials')
    ap.add_argument('--seconds', type=float, default=20)
    ap.add_argument('--exposure', type=float, default=None, help='manual RGB exposure (default: auto)')
    ap.add_argument('--save-frames', default=None, help='save an annotated frame per camera every second here')
    a = ap.parse_args()
    serials = a.serials.split(',') if a.serials else None
    calib = None if a.raw else a.calib
    if not a.raw and not calib:
        raise SystemExit('give --calib calib/latest.json, or --raw for camera-frame poses')
    home = np.array(json.loads((ASSETS / 'deploy_constants.json').read_text())['home_m']) if (ASSETS / 'deploy_constants.json').exists() else np.array([.149, .05, .1859])
    with CubeTracker(calib, serials, exposure=a.exposure, save_dir=a.save_frames) as tr:
        t0 = time.monotonic()
        while time.monotonic() - t0 < a.seconds:
            time.sleep(.2)
            st = tr.stats()
            sline = '  '.join(f'{s[-4:]}:{v["fps"]:.0f}fps/{v["detect_ms"]:.0f}ms' for s, v in st.items())
            if a.raw:
                for s in tr.serials:
                    p = tr.camera_pose(s)
                    if p is None:
                        print(f'{s}: no cube   [{sline}]'); continue
                    up, tip = face_labels(p['T'][:3, :3])
                    print(f'{s}: cam xyz {np.round(1000 * p["pos"], 1)} mm  tags {p["ntags"]}  err {p["reproj_px"]:.2f}px'
                          f'{"  AMBIGUOUS" if p["ambiguous"] else ""}  [{sline}]')
                continue
            L = tr.latest()
            if L is None or time.monotonic() - L['t_capture'] > .5:
                print(f'no cube   [{sline}]'); continue
            up, tip = face_labels(quat_to_mat(L['quat']))
            d = 1000 * (L['pos'] - home)
            dis = '' if L['disagree_mm'] is None else f'  cams differ {L["disagree_mm"]:.1f} mm / {L["disagree_deg"]:.1f} deg'
            print(f'pos-home {np.round(d, 1)} mm  ID{up} up, ID{tip} to fingertips  tags {L["ntags"]}  '
                  f'age {1000 * (time.monotonic() - L["t_capture"]):.0f} ms{dis}   [{sline}]')


if __name__ == '__main__':
    main()
