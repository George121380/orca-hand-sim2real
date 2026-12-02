"""MuJoCo side: segmentation / depth renders of the official model and the silhouette residuals with analytic
Jacobians w.r.t. the camera pose and the 16 finger joints."""
import cv2
import mujoco
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from . import config as C

cv2.setNumThreads(1)
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


def T_(R, t):
    M = np.eye(4)
    M[:3, :3] = np.asarray(R).reshape(3, 3)
    M[:3, 3] = np.asarray(t).ravel()
    return M


def left_update(T, dx):
    """T_cam_palm <- exp(dx) T, dx = [rho (m), phi (rad)] in the camera frame."""
    D = np.eye(4)
    D[:3, :3] = Rotation.from_rotvec(dx[3:6]).as_matrix()
    D[:3, 3] = dx[:3]
    return D @ T


def huber_w(r, delta=C.HUBER):
    a = np.abs(r)
    w = np.ones_like(a)
    big = a > delta
    w[big] = delta / a[big]
    return w


def huber_cost(r, delta=C.HUBER):
    a = np.abs(r)
    return float(np.sum(np.where(a <= delta, 0.5 * r ** 2, delta * (a - 0.5 * delta))))


def interp(img, p):
    mx = p[:, 0].astype(np.float32).reshape(1, -1)
    my = p[:, 1].astype(np.float32).reshape(1, -1)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


class Model:
    """Official model + one offscreen renderer. Only the visual meshes of the palm and fingers are drawn."""

    def __init__(self, xml=C.MODEL_XML, W=C.IMG_W, H=C.IMG_H):
        spec = mujoco.MjSpec.from_file(str(xml))
        spec.worldbody.add_camera(name="fitcam", pos=[0, 0, 1])
        spec.visual.global_.offwidth = max(int(W), 640)
        spec.visual.global_.offheight = max(int(H), 480)
        spec.visual.quality.offsamples = 0
        self.m = m = spec.compile()
        self.d = mujoco.MjData(m)
        self.cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "fitcam")
        self.W, self.H = W, H
        self.palm = m.body("right_palm").id
        self.geoms, cls = [], {}
        for g in range(m.ngeom):
            b = m.body(int(m.geom_bodyid[g])).name
            k = b.split("_")[1] if "_" in b else b
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_group[g] == 2 and (k in C.FINGERS or b == "right_palm"):
                self.geoms.append(g)
                cls[g] = k if k in C.FINGERS else "palm"
            elif m.geom_group[g] != 1:
                m.geom_group[g] = 5
        self.lut = np.zeros(m.ngeom + 1, np.int32)
        for i, g in enumerate(self.geoms):
            self.lut[g + 1] = i + 1
        self.cls_code = np.zeros(len(self.geoms) + 1, np.uint8)
        self.geom_body = np.zeros(len(self.geoms) + 1, np.int32)
        for i, g in enumerate(self.geoms):
            self.cls_code[i + 1] = C.CODE[cls[g]]
            self.geom_body[i + 1] = int(m.geom_bodyid[g])
        self.r = mujoco.Renderer(m, H, W)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[2] = 1
        self.jadr = {m.joint(j).name: int(m.jnt_qposadr[j]) for j in range(m.njnt)}
        self.jid = {m.joint(j).name: j for j in range(m.njnt)}

    def jrange(self, j):
        return tuple(self.m.jnt_range[self.jid[j]])

    def set_K(self, K):
        m, pix = self.m, 1e-5
        fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
        m.cam_resolution[self.cid] = [self.W, self.H]
        m.cam_sensorsize[self.cid] = [self.W * pix, self.H * pix]
        m.cam_intrinsic[self.cid] = [fx * pix, fy * pix, (self.W / 2 - cx) * pix, (self.H / 2 - cy) * pix]

    def pose(self, q):
        m, d = self.m, self.d
        d.qpos[:] = m.qpos0
        for j, v in q.items():
            if j in self.jadr:
                d.qpos[self.jadr[j]] = v
        mujoco.mj_kinematics(m, d)

    def _place_cam(self, T_cam_palm):
        m, d = self.m, self.d
        Wc = T_(d.xmat[self.palm], d.xpos[self.palm]) @ np.linalg.inv(T_cam_palm)
        q_ = Rotation.from_matrix(Wc[:3, :3] @ np.diag([1, -1, -1])).as_quat()
        m.cam_pos[self.cid] = Wc[:3, 3]
        m.cam_quat[self.cid] = [q_[3], q_[0], q_[1], q_[2]]
        mujoco.mj_camlight(m, d)

    def seg(self, T_cam_palm, q, K=None):
        """-> label image: 0 background, i+1 for self.geoms[i]."""
        if K is not None:
            self.set_K(K)
        self.pose(q)
        self._place_cam(T_cam_palm)
        self.r.enable_segmentation_rendering()
        self.r.update_scene(self.d, camera=self.cid, scene_option=self.opt)
        s = self.r.render()
        self.r.disable_segmentation_rendering()
        ids = s[..., 0].astype(np.int64)
        ids[(s[..., 1] != int(mujoco.mjtObj.mjOBJ_GEOM)) | (ids < 0) | (ids >= self.m.ngeom)] = -1
        return self.lut[ids + 1]

    def depth(self, T_cam_palm, q, K=None):
        if K is not None:
            self.set_K(K)
        self.pose(q)
        self._place_cam(T_cam_palm)
        self.r.enable_depth_rendering()
        self.r.update_scene(self.d, camera=self.cid, scene_option=self.opt)
        z = self.r.render().copy()
        self.r.disable_depth_rendering()
        return z


class Obs:
    """Observed silhouette of one photo: signed distance to the hand boundary, its gradient and boundary points."""

    def __init__(self, im, segmenter, path=None):
        mk, ign = segmenter(im)
        self.path, self.mask, self.ign = path, mk, ign
        m8 = mk.astype(np.uint8)
        d_out = cv2.distanceTransform(1 - m8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        d_in = cv2.distanceTransform(m8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        sdt = np.where(mk, -(d_in - 0.5), d_out - 0.5).astype(np.float32)
        self.sdt = cv2.GaussianBlur(np.clip(sdt, -40, 40), (0, 0), 0.8)
        self.gx = cv2.Sobel(self.sdt, cv2.CV_32F, 1, 0, ksize=3) / 8
        self.gy = cv2.Sobel(self.sdt, cv2.CV_32F, 0, 1, ksize=3) / 8
        b = (m8 > 0) & (cv2.erode(m8, CROSS) == 0) & ~ign
        b[:2, :] = b[-2:, :] = b[:, :2] = b[:, -2:] = False
        ys, xs = np.nonzero(b)
        g = np.stack([self.gx[ys, xs], self.gy[ys, xs]], 1)
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
        self.bpix = np.stack([xs, ys], 1)
        self.bpt = self.bpix + 0.5 * g          # boundary half a pixel outward of the pixel centre

    @classmethod
    def from_file(cls, path, segmenter):
        return cls(cv2.imread(str(path)), segmenter, path)


class Fit:
    """Residuals between the rendered model outline and an observed silhouette."""

    def __init__(self, xml=C.MODEL_XML):
        self.M = M = Model(xml)
        m = M.m
        self.white = np.zeros(len(M.geoms) + 1, bool)        # the dark palm cover is not part of the white outline
        for i, g in enumerate(M.geoms):
            self.white[i + 1] = m.mesh(int(m.geom_dataid[g])).name != "right_visual_palm_mesh"
        jbody = [int(m.jnt_bodyid[M.jid[j]]) for j in C.JOINTS16]
        self.affect = np.zeros((m.nbody, 16), bool)            # affect[b, k]: joint k moves body b
        for b in range(m.nbody):
            bb = b
            while bb > 0:
                for k, jb in enumerate(jbody):
                    if jb == bb:
                        self.affect[b, k] = True
                bb = int(m.body_parentid[bb])
        fob = []
        for b in range(m.nbody):
            nm = m.body(b).name
            k = nm.split("_")[1] if "_" in nm else nm
            fob.append(C.CODE.get(k, 1 if nm == "right_palm" else 0))
        self.fob = np.array(fob)

    def contour(self, K, T, q):
        """Model outline pixels with outward normals and the 3D point (camera frame) on the occluding surface."""
        M = self.M
        lab = M.seg(T, q, K)
        z = M.depth(T, q)
        wh = self.white[lab]
        anym = lab > 0
        w8 = wh.astype(np.uint8)
        b = (w8 > 0) & (cv2.erode(w8, CROSS) == 0)
        b[:2, :] = b[-2:, :] = b[:, :2] = b[:, -2:] = False
        ys, xs = np.nonzero(b)
        bl = cv2.GaussianBlur(w8.astype(np.float32), (0, 0), 1.2)
        gx = cv2.Sobel(bl, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(bl, cv2.CV_32F, 0, 1, ksize=3)
        n = -np.stack([gx[ys, xs], gy[ys, xs]], 1)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        ox, oy = xs.copy(), ys.copy()
        zbest = z[ys, xs] - 0.002
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):      # a nearer non-white neighbour occludes this edge
            nx, ny = xs + dx, ys + dy
            zn = z[ny, nx]
            cand = (~wh[ny, nx]) & anym[ny, nx] & (zn < zbest)
            ox[cand], oy[cand], zbest[cand] = nx[cand], ny[cand], zn[cand]
        zz = z[oy, ox]
        Xc = np.stack([(ox - K[0, 2]) / K[0, 0] * zz, (oy - K[1, 2]) / K[1, 1] * zz, zz], 1)
        body = M.geom_body[lab[oy, ox]]
        p = np.stack([xs, ys], 1) + 0.5 * n
        return dict(p=p, pix=np.stack([xs, ys], 1), n=n, Xc=Xc, body=body, lab=lab, wh=wh, fing=self.fob[body])

    def jac(self, K, T, q, Xc, body):
        M, d = self.M, self.M.d
        M.pose(q)
        N = len(Xc)
        X, Y, Z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
        Jp = np.zeros((N, 2, 3))
        Jp[:, 0, 0] = K[0, 0] / Z
        Jp[:, 0, 2] = -K[0, 0] * X / Z ** 2
        Jp[:, 1, 1] = K[1, 1] / Z
        Jp[:, 1, 2] = -K[1, 1] * Y / Z ** 2
        Jcam = np.zeros((N, 2, 6))
        Jcam[:, :, :3] = Jp
        for k in range(3):                                    # dXc/dphi = -[Xc]x
            e = np.zeros(3)
            e[k] = 1
            Jcam[:, :, 3 + k] = np.einsum("nij,nj->ni", Jp, np.cross(e, Xc))
        Tcw = T @ np.linalg.inv(T_(d.xmat[M.palm], d.xpos[M.palm]))
        Jq = np.zeros((N, 2, 16))
        for k, j in enumerate(C.JOINTS16):
            sel = self.affect[body, k]
            if not sel.any():
                continue
            jid = M.jid[j]
            a = Tcw[:3, :3] @ d.xaxis[jid]
            o = Tcw[:3, :3] @ d.xanchor[jid] + Tcw[:3, 3]
            Jq[sel, :, k] = np.einsum("nij,nj->ni", Jp[sel], np.cross(a, Xc[sel] - o))
        return Jcam, Jq

    def contrib(self, K, obs, T, q, maxd=C.WINDOW_PX, roi_pad=20):
        """Symmetric residuals (px): model outline -> observed boundary (signed distance) and observed boundary ->
        nearest model outline point. Returns r, Jcam (n, 6), Jq (n, 16), finger code, term id, contour."""
        c = self.contour(K, T, q)
        p, n = c["p"], c["n"]
        keep = ~obs.ign[c["pix"][:, 1], c["pix"][:, 0]]
        Jcam, Jq = self.jac(K, T, q, c["Xc"], c["body"])
        rA = interp(obs.sdt, p)
        g = np.stack([interp(obs.gx, p), interp(obs.gy, p)], 1)
        okA = keep & (np.abs(rA) < maxd)
        R, JC = [rA[okA]], [np.einsum("ni,nij->nj", g, Jcam)[okA]]
        JQ, F = [np.einsum("ni,nij->nj", g, Jq)[okA]], [c["fing"][okA]]
        TT = [np.zeros(okA.sum(), np.int8)]
        if len(p):
            x0, y0 = c["pix"].min(0) - roi_pad - 2
            x1, y1 = c["pix"].max(0) + roi_pad + 2
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(C.IMG_W - 1, x1), min(C.IMG_H - 1, y1)
            sub = np.ones((y1 - y0 + 1, x1 - x0 + 1), bool)
            pl = c["pix"] - [x0, y0]
            sub[pl[keep, 1], pl[keep, 0]] = False
            if (~sub).any():
                dist, (iy, ix) = ndimage.distance_transform_edt(sub, return_indices=True)
                idx = -np.ones(sub.shape, np.int64)
                idx[pl[:, 1], pl[:, 0]] = np.arange(len(pl))
                ob = obs.bpix
                inb = (ob[:, 0] >= x0) & (ob[:, 0] <= x1) & (ob[:, 1] >= y0) & (ob[:, 1] <= y1)
                ob_l, obp = ob[inb] - [x0, y0], obs.bpt[inb]
                ok = dist[ob_l[:, 1], ob_l[:, 0]] < min(maxd, roi_pad)
                k = idx[iy[ob_l[ok, 1], ob_l[ok, 0]], ix[ob_l[ok, 1], ob_l[ok, 0]]]
                nk = n[k]
                rB = np.einsum("ni,ni->n", nk, p[k] - obp[ok])
                R.append(rB)
                JC.append(np.einsum("ni,nij->nj", nk, Jcam[k]))
                JQ.append(np.einsum("ni,nij->nj", nk, Jq[k]))
                F.append(c["fing"][k])
                TT.append(np.ones(len(rB), np.int8))
        return np.concatenate(R), np.vstack(JC), np.vstack(JQ), np.concatenate(F), np.concatenate(TT), c

    def outline_metric(self, K, obs, T, q, fcode, tipbody):
        """Per-frame |outline error| (px) of one finger: (median, p90, clipped mean) for all of it and its tip."""
        c = self.contour(K, T, q)
        keep = ~obs.ign[c["pix"][:, 1], c["pix"][:, 0]]
        rA = interp(obs.sdt, c["p"])
        selA = keep & ((c["fing"] == fcode) if fcode else (c["fing"] > 1))
        x0, y0 = np.maximum(c["pix"].min(0) - 32, 0)
        x1, y1 = np.minimum(c["pix"].max(0) + 32, [C.IMG_W - 1, C.IMG_H - 1])
        sub = np.ones((y1 - y0 + 1, x1 - x0 + 1), bool)
        pl = c["pix"] - [x0, y0]
        sub[pl[keep, 1], pl[keep, 0]] = False
        dist, (iy, ix) = ndimage.distance_transform_edt(sub, return_indices=True)
        idx = -np.ones(sub.shape, np.int64)
        idx[pl[:, 1], pl[:, 0]] = np.arange(len(pl))
        ob = obs.bpix
        inb = (ob[:, 0] >= x0) & (ob[:, 0] <= x1) & (ob[:, 1] >= y0) & (ob[:, 1] <= y1)
        obl, obp = ob[inb] - [x0, y0], obs.bpt[inb]
        ok = dist[obl[:, 1], obl[:, 0]] < 30
        k = idx[iy[obl[ok, 1], obl[ok, 0]], ix[obl[ok, 1], obl[ok, 0]]]
        rB = np.einsum("ni,ni->n", c["n"][k], c["p"][k] - obp[ok])
        selB = (c["fing"][k] == fcode) if fcode else (c["fing"][k] > 1)
        allr = np.abs(np.r_[rA[selA], rB[selB]])
        tA = selA & (c["body"] == tipbody) if tipbody is not None else selA
        tB = selB & (c["body"][k] == tipbody) if tipbody is not None else selB
        tipr = np.abs(np.r_[rA[tA], rB[tB]])

        def st(a):
            if len(a) <= 10:
                return (np.nan,) * 3
            return float(np.median(a)), float(np.percentile(a, 90)), float(np.mean(np.minimum(a, 40)))
        return st(allr), st(tipr), float(np.mean(rA[selA])) if selA.any() else np.nan


def contours_overlay(im, lab, cls_code, highlight=None, thick=1, colors=None):
    """Draw the model outline per finger on a photo (highlighted finger thicker, others grey if highlight is set)."""
    col = colors or {1: (230, 230, 230), 2: (60, 60, 255), 3: (60, 220, 60), 4: (255, 140, 40), 5: (40, 220, 255),
                     6: (255, 80, 255)}
    cls = cls_code[lab]
    out = im.copy()
    for k, c in col.items():
        cnts, _ = cv2.findContours((cls == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if highlight is not None and k not in (highlight, 1):
            c = (170, 170, 170)
        cv2.drawContours(out, cnts, -1, c, 2 if k == highlight else thick, cv2.LINE_AA)
    return out
