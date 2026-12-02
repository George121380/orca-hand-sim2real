"""Initial guess for the solver.

Camera poses: the wrist tag (both IPPE solutions) composed with the tag->palm transform of a previous result, searched
over the tag's rotation about its normal (in case it was re-stuck) and the wrist hinge angle, then refined by a local
6-DoF silhouette-IoU search. Joint lines: the previous mapping (optionally re-searched at neutral, for a hand whose
tendons were re-tightened). Finally a short LM over all neutral photos refines cameras + neutral angles.
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import config as C
from .model import Fit, Obs, T_, contours_overlay, huber_cost, huber_w, left_update
from .segment import Segmenter

QUAD = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float)
_DET = None


def detector():
    global _DET
    if _DET is None:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        _DET = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), p)
    return _DET


def tag_corners(gray, tag_id=C.TAG_ID):
    q, ids, _ = detector().detectMarkers(gray)
    for i, c in zip([] if ids is None else ids.ravel(), q):
        if int(i) == tag_id:
            return c[0].astype(float)
    return None


def tag_solutions(corners, K, side=C.TAG_SIDE_M):
    """Both planar-PnP solutions T_cam_tag (a small tag is often ambiguous)."""
    sq = QUAD * side / 2
    c = np.asarray(corners, float)
    _, rvs, ts, _ = cv2.solvePnPGeneric(sq, c, K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    out = []
    for rv, t in zip(rvs, ts):
        rv, t = cv2.solvePnPRefineLM(sq, c, K, None, rv, t)
        out.append(T_(cv2.Rodrigues(rv)[0], t))
    return out


def hinge_motion(theta):
    """Rigid motion of the palm (in the tag frame) when the wrist hinge turns by theta."""
    h = json.load(open(C.WRIST_HINGE))
    axis, foot = np.array(h["direction"]), np.array(h["point_m"])
    R = Rotation.from_rotvec(theta * axis / np.linalg.norm(axis)).as_matrix()
    return T_(R, foot - R @ foot)


def load_prior(path):
    """A previous result: a run's result/ folder or any folder with the two JSON files."""
    p = Path(path)
    for sub in (p, p / "result"):
        mp = next((sub / n for n in ("final_mapping.json", "joint_mapping.json") if (sub / n).exists()), None)
        rp = next((sub / n for n in ("final_registration.json", "registration.json") if (sub / n).exists()), None)
        if mp and rp:
            mapping = {j["joint"]: j for j in json.load(open(mp))["joints"]}
            reg = json.load(open(rp))
            return dict(mapping=mapping, reg=reg, source=str(sub))
    raise FileNotFoundError(f"no final_mapping.json + final_registration.json in {p}")


def prior_tag_palm(prior, K_now):
    """T_tag_palm candidates (2 views x 2 IPPE solutions) from the prior's tag corners and camera poses."""
    reg = prior["reg"]
    out = []
    for v in C.VIEWS:
        corners = (reg.get("tag_corners") or {}).get(v.key)
        if corners is None:
            continue
        intr = (reg.get("intrinsics") or {}).get(v.serial)
        K = (np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1.0]]) if intr else K_now[v.serial])
        for Tct in tag_solutions(corners, K):
            out.append((v.key, np.linalg.inv(Tct) @ np.array(reg["T_cam_palm"][v.key])))
    return out


def iou_score(F, K, ob, T, q, pad=60):
    """Silhouette IoU inside the padded model bounding box (far background does not count)."""
    lab = F.M.seg(T, q, K)
    wh = F.white[lab]
    ys, xs = np.nonzero(wh)
    if len(xs) < 100:
        return 0.0
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, C.IMG_W - 1)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, C.IMG_H - 1)
    a = (wh & ~ob.ign)[y0:y1 + 1, x0:x1 + 1]
    o = (ob.mask & ~ob.ign)[y0:y1 + 1, x0:x1 + 1]
    return np.count_nonzero(a & o) / max(np.count_nonzero(a | o), 1)


def finger_iou(F, K, ob, T, q, fcode, pad=40):
    lab = F.M.seg(T, q, K)
    fm = (F.M.cls_code[lab] == fcode) & F.white[lab]
    ys, xs = np.nonzero(fm)
    if len(xs) < 50:
        return 0.0
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, C.IMG_W - 1)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, C.IMG_H - 1)
    wh = (F.white[lab] & ~ob.ign)[y0:y1 + 1, x0:x1 + 1]
    o = (ob.mask & ~ob.ign)[y0:y1 + 1, x0:x1 + 1]
    return np.count_nonzero(wh & o) / max(np.count_nonzero(wh | o), 1)


def detect_tags(run):
    """Wrist-tag corners in the first neutral photo of each view."""
    out = {}
    nh = run.neutral_hold()
    for v in C.VIEWS:
        c = tag_corners(cv2.cvtColor(cv2.imread(run.frame_for(v.serial, nh)), cv2.COLOR_BGR2GRAY))
        if c is not None:
            out[v.key] = c.tolist()
    return out


def run_init(run, prior, log, search_neutral=False, xml=C.MODEL_XML):
    fit_dir = run.fit_dir
    fit_dir.mkdir(parents=True, exist_ok=True)
    (fit_dir / "img").mkdir(exist_ok=True)
    tags = detect_tags(run)
    json.dump(tags, open(fit_dir / "tag_corners.json", "w"), indent=1)
    log("wrist tag found in", sorted(tags) or "no view")
    F = Fit(xml)
    pm = prior["mapping"]
    segs = {v.key: Segmenter(tag_corners=tags.get(v.key), static_polys=run.scene.get("static_ignore", {}).get(v.key, []))
            for v in C.VIEWS}
    nf = run.neutral_like_holds()
    h0 = run.holds[nf[0][0]]
    q0 = {j: pm[j]["rad_per_tick"] * float(h0["pos"][str(C.SID2J_INV[j])]) + pm[j]["offset_rad"] for j in C.JOINTS16}
    obs0 = {v.key: Obs.from_file(run.frame_for(v.serial, h0), segs[v.key]) for v in C.VIEWS}
    cands = prior_tag_palm(prior, run.K)
    Ts = {}
    for v in C.VIEWS:
        K, ob = run.K[v.serial], obs0[v.key]
        best = (-1.0, None, None)
        sols = tag_solutions(tags[v.key], K) if v.key in tags else []
        for si, Tct in enumerate(sols):
            for ovs, Ttp in cands:
                for phi in (0, 90, 180, 270):                 # the tag may have been re-stuck rotated
                    Rz = T_(Rotation.from_euler("z", -phi, degrees=True).as_matrix(), np.zeros(3))
                    for th in np.arange(-40, 41, 4):           # wrist hinge angle
                        T = Tct @ Rz @ hinge_motion(math.radians(th)) @ Ttp
                        if T[2, 3] <= 0.05:
                            continue
                        s = iou_score(F, K, ob, T, q0)
                        if s > best[0]:
                            best = (s, T, (si, ovs, phi, int(th)))
        if best[1] is None:                                   # no tag: start from the previous camera pose
            T = np.array(prior["reg"]["T_cam_palm"][v.key])
            best = (iou_score(F, K, ob, T, q0), T, "previous pose")
        log(f"{v.key}: tag-based start IoU {best[0]:.3f} (tag solution, prior view, tag rotation, wrist deg) = {best[2]}")
        T, sc = best[1], best[0]
        for step in (6.0, 3.0, 1.5, 0.75):                    # local 6-DoF search, mm / deg
            improved = True
            while improved:
                improved = False
                for k in range(6):
                    for sg in (1, -1):
                        dx = np.zeros(6)
                        dx[k] = sg * (step * 1e-3 if k < 3 else math.radians(step))
                        Tn = left_update(T, dx)
                        s = iou_score(F, K, ob, Tn, q0)
                        if s > sc + 1e-4:
                            T, sc, improved = Tn, s, True
        log(f"{v.key}: after local search IoU {sc:.3f}")
        Ts[v.key] = T
    if search_neutral:                                        # tendons re-tightened: neutral angles may have moved a lot
        for step, span in ((4.0, 40.0), (1.5, 8.0)):
            for _ in range(2):
                for j in C.JOINTS16:
                    fc = C.CODE[j.split("_")[1]]
                    lo, hi = F.M.jrange(j)
                    c0, best = q0[j], (-1.0, q0[j])
                    for dd in np.arange(-span, span + 1e-6, step):
                        val = min(max(c0 + math.radians(dd), lo - math.radians(15)), hi + math.radians(15))
                        qq = dict(q0)
                        qq[j] = val
                        s = sum(finger_iou(F, run.K[v.serial], obs0[v.key], Ts[v.key], qq, fc) for v in C.VIEWS)
                        if s > best[0]:
                            best = (s, val)
                    q0[j] = best[1]
            log(f"neutral grid step {step}:", {v.key: round(iou_score(F, run.K[v.serial], obs0[v.key], Ts[v.key], q0), 3) for v in C.VIEWS})
    # LM over all neutral photos: 2 cameras + 16 neutral angles, wide window then narrow
    obs = []
    for hi, h in nf:
        for s, v in enumerate(C.VIEWS):
            fn = run.frame_for(v.serial, h)
            if fn:
                obs.append((s, v, Obs.from_file(fn, segs[v.key])))
    x = np.array([q0[j] for j in C.JOINTS16])
    Tl = [Ts[v.key] for v in C.VIEWS]

    def total(Tl, x, maxd):
        A, b, cost, n, meds = np.zeros((28, 28)), np.zeros(28), 0.0, 0, []
        for s, v, ob in obs:
            r, JC, JQ, fg, tt, c = F.contrib(run.K[v.serial], ob, Tl[s], {j: float(x[k]) for k, j in enumerate(C.JOINTS16)},
                                             maxd=maxd, roi_pad=int(maxd))
            J = np.zeros((len(r), 28))
            J[:, 6 * s:6 * s + 6] = JC
            J[:, 12:] = JQ
            w = huber_w(r, 3.0)
            A += (J * w[:, None]).T @ J
            b += (J * w[:, None]).T @ r
            cost += huber_cost(r, 3.0)
            n += len(r)
            meds.append(np.median(np.abs(r)))
        return cost / max(n, 1), A, b, float(np.median(meds))
    for maxd in (60, 25):
        c, A, b, md = total(Tl, x, maxd)
        lam = 1e-2
        log(f"neutral LM window {maxd}: start cost {c:.3f} median {md:.2f}px over {len(obs)} photos")
        for it in range(25):
            dg = np.diag(A).copy()
            dg[dg < 1e-9] = 1
            dx = -np.linalg.solve(A + lam * np.diag(dg), b)
            Tn = [left_update(Tl[s], dx[6 * s:6 * s + 6]) for s in range(len(Tl))]
            xn = x + dx[12:]
            c2, A2, b2, md2 = total(Tn, xn, maxd)
            if c2 < c - 1e-7:
                rel = (c - c2) / c
                Tl, x, c, A, b, md = Tn, xn, c2, A2, b2, md2
                lam = max(lam / 3, 1e-6)
                log(f"  it {it} cost {c:.3f} median {md:.2f}px")
                if rel < 1e-4:
                    break
            else:
                lam *= 5
                if lam > 1e3:
                    break
    qn = {j: float(x[k]) for k, j in enumerate(C.JOINTS16)}
    log("neutral fit minus prior mapping (deg):", {j.replace("right_", ""): round(math.degrees(qn[j] - q0[j]), 1) for j in C.JOINTS16})
    reg = {"T_cam_palm": {v.key: Tl[s].tolist() for s, v in enumerate(C.VIEWS)}, "neutral_fit_rad": qn}
    json.dump(reg, open(fit_dir / "reg_init.json", "w"), indent=1)
    joints = []
    for s in range(1, 17):
        j = C.SID2J[s]
        lo, hi = F.M.jrange(j)
        e = pm[j]
        if search_neutral:                                    # keep the slope, move the offset to the new neutral fit
            off = qn[j] - e["rad_per_tick"] * run.jr[s]["neutral_ticks"]
        else:
            off = e["offset_rad"]
        joints.append(dict(servo_id=s, joint=j, rad_per_tick=e["rad_per_tick"], offset_rad=off,
                           mujoco_range_deg=[math.degrees(lo), math.degrees(hi)]))
    json.dump({"joints": joints, "source": prior["source"]}, open(fit_dir / "map_init.json", "w"), indent=1)
    for s, v in enumerate(C.VIEWS):
        im = cv2.imread(run.frame_for(v.serial, h0))
        cv2.imwrite(str(fit_dir / "img" / f"init_{v.key}.jpg"), contours_overlay(im, F.M.seg(Tl[s], qn, run.K[v.serial]), F.M.cls_code))
    return reg, {j["joint"]: j for j in joints}
