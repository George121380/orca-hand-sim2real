"""White-hand segmentation on a dark table, with per-view zones where the background itself looks white."""
import cv2
import numpy as np

from . import config as C

cv2.setNumThreads(1)


def plain_white(im):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    return (hsv[..., 2] > C.PLAIN_V) & (hsv[..., 1] < C.PLAIN_S)


class Segmenter:
    """mask, ignore = Segmenter(...)(bgr)

    bright        bool image: static zone where the background passes the plain rule -> strict rule there
    tag_corners   4x2 corners of the wrist tag: a quad around it is ignored (white tag border)
    static_polys  polygons that are never hand (labels, white parts of the base next to the fingers): masked out and
                  ignored with a margin
    """

    def __init__(self, bright=None, tag_corners=None, static_polys=()):
        shape = (C.IMG_H, C.IMG_W)
        self.bright = np.zeros(shape, bool) if bright is None else np.asarray(bright, bool)
        ign = np.zeros(shape, np.uint8)
        if tag_corners is not None:
            c = np.asarray(tag_corners, float)
            cc = c.mean(0)
            cv2.fillPoly(ign, [np.round(cc + (c - cc) * C.TAG_IGNORE_SCALE).astype(np.int32)], 1)
        st = np.zeros(shape, np.uint8)
        for poly in static_polys:
            cv2.fillPoly(st, [np.array(poly, np.int32)], 1)
        ign = ign | cv2.dilate(st, np.ones((C.STATIC_IGNORE_MARGIN_PX, C.STATIC_IGNORE_MARGIN_PX), np.uint8))
        self.ign = ign > 0
        self.static = st > 0

    def __call__(self, im):
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        V, S = hsv[..., 2].astype(np.int16), hsv[..., 1].astype(np.int16)
        strict = (V > C.STRICT_V) & (S < C.STRICT_S)
        mk = np.where(self.bright, strict, (V > C.PLAIN_V) & (S < C.PLAIN_S)) & ~self.static
        mk = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
        big = np.zeros(n, bool)
        big[1:] = st[1:, cv2.CC_STAT_AREA] >= C.MIN_BLOB_PX
        mk = big[lab].astype(np.uint8)
        # fill small holes (screw heads, joint gaps) but keep the real gaps between fingers
        n, lab, st, _ = cv2.connectedComponentsWithStats((1 - mk).astype(np.uint8), connectivity=4)
        small = np.zeros(n, bool)
        small[1:] = st[1:, cv2.CC_STAT_AREA] < C.HOLE_FILL_PX
        return (mk > 0) | small[lab], self.ign


def segmenter_params(run, view, fit_dir=None, tag_corners=None, use_bright=True):
    """Keyword arguments for Segmenter for one view of a run (picklable, sent to worker processes)."""
    fit_dir = fit_dir or run.fit_dir
    bright = None
    fz = fit_dir / f"bright_{view.key}.png"
    if use_bright and fz.exists():
        bright = cv2.imread(str(fz), 0) > 0
    if tag_corners is None:
        import json
        tc = fit_dir / "tag_corners.json"
        tag_corners = json.load(open(tc)).get(view.key) if tc.exists() else None
    polys = run.scene.get("static_ignore", {}).get(view.key, [])
    return dict(bright=bright, tag_corners=tag_corners, static_polys=polys)


def bright_zone(run, fit, view, T, mapping, every=2):
    """Pixels where the background itself passes the plain white rule: counted over photos where the model (current
    guess, dilated) says there is no hand. Returns (zone, number of photos used)."""
    from .linmap import joint_angle
    serial, K = view.serial, run.K[view.serial]
    unc = np.zeros((C.IMG_H, C.IMG_W), np.int32)
    hit = np.zeros((C.IMG_H, C.IMG_W), np.int32)
    n = 0
    ker = np.ones((2 * C.BRIGHT_MARGIN_PX + 1, 2 * C.BRIGHT_MARGIN_PX + 1), np.uint8)
    for i, h in enumerate(run.holds):
        if i % every:
            continue
        fn = run.frame_for(serial, h)
        if not fn:
            continue
        q = {C.SID2J[s]: joint_angle(mapping[C.SID2J[s]], h["pos"][str(s)]) for s in range(1, 17)}
        cover = cv2.dilate((fit.M.seg(T, q, K) > 0).astype(np.uint8), ker) > 0
        plain = plain_white(cv2.imread(fn))
        unc += ~cover
        hit += (~cover) & plain
        n += 1
    frac = hit / np.maximum(unc, 1)
    zone = (frac >= C.BRIGHT_MIN_FRACTION) & (unc >= max(5, C.BRIGHT_MIN_UNCOVERED * n))
    zone = cv2.dilate(zone.astype(np.uint8), np.ones((7, 7), np.uint8))
    near = cv2.dilate((unc < n).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0     # only where the hand can be
    return (zone > 0) & near, n
