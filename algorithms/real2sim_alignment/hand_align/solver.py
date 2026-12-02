"""Bundle adjustment over all photos: 2 camera poses + 16 joint lines + per-view boundary bias.

Persistent worker processes each own a fixed set of photos (both views of a hold in the same worker) and keep the
observed silhouettes in memory, so one Levenberg-Marquardt evaluation only re-renders the model. Workers are spawned
(not forked): an OpenGL context inherited through fork deadlocks the software renderer.
"""
import math
import multiprocessing as mpr
import time

import mujoco
import numpy as np

from . import config as C
from .linmap import Layout, mapping_table, xm_init
from .model import Fit, Obs, huber_cost, huber_w, left_update
from .segment import Segmenter


class Log:
    def __init__(self, path=None):
        self.t0 = time.time()
        self.f = open(path, "a") if path else None

    def __call__(self, *a):
        line = f"[{time.time() - self.t0:6.1f}s] " + " ".join(str(x) for x in a)
        print(line, flush=True)
        if self.f:
            self.f.write(line + "\n")
            self.f.flush()


def build_frames(run):
    """Every usable photo: neutral holds, single-joint levels (flagged ok / not ok) and the held-out random poses."""
    out = []
    slot = {v.key: s for s, v in enumerate(C.VIEWS)}
    for hi, h in enumerate(run.holds):
        kind = run.kind(h)
        if kind is None:
            continue
        t = h["tag"]
        ok, why = run.level_ok(h) if kind == "level" else (True, [])
        down_k = (t["sid"] - 1) if (kind == "level" and t["dir"] == "down") else None
        for v in C.VIEWS:
            fn = run.frame_for(v.serial, h)
            if fn:
                out.append(dict(hi=hi, kind=kind, cam=v.serial, vs=v.key, slot=slot[v.key], fn=fn, ticks=run.ticks_of(h),
                                down_k=down_k, sid=t["sid"] if kind == "level" else 0, ok=ok, why=why))
    return out


def _selected(fr, sel):
    if fr["kind"] not in sel["kinds"]:
        return False
    if sel.get("views") and fr["vs"] not in sel["views"]:
        return False
    if fr["kind"] == "level" and (not fr["ok"] or fr["hi"] in sel.get("excl", ())):
        return False
    return True


def _worker(conn, frames, K, segp, tref, xml):
    F = Fit(xml)
    segs = {k: Segmenter(**p) for k, p in segp.items()}
    obs = {i: Obs.from_file(fr["fn"], segs[fr["vs"]]) for i, fr in enumerate(frames)}
    distal = {f: F.M.m.body(C.DISTAL[f]).id for f in C.FINGERS}
    conn.send(("ready", len(frames)))
    J16 = C.JOINTS16
    while True:
        cmd, arg = conn.recv()
        if cmd == "stop":
            break
        if cmd == "eval":
            Ts, xm, lay, delta, maxd, cam_free, sel = arg
            P = lay.P
            A, b, cost, n, meds = np.zeros((P, P)), np.zeros(P), 0.0, 0, []
            for i, fr in enumerate(frames):
                if not _selected(fr, sel):
                    continue
                Am = lay.A_of(fr["ticks"], tref, fr["down_k"])
                q = Am @ xm
                s = fr["slot"]
                r, JC, JQ, fg, tt, c = F.contrib(K[fr["cam"]], obs[i], Ts[s], {j: float(q[k]) for k, j in enumerate(J16)},
                                                 maxd=maxd, roi_pad=int(maxd))
                r = r + xm[lay.beta - 24 + s]
                Jm = JQ[:, :16] @ Am
                Jm[:, lay.beta - 24 + s] = 1.0
                J = np.hstack([JC if cam_free else np.zeros_like(JC), Jm])
                cols = np.r_[np.arange(6 * s, 6 * s + 6), np.arange(24, P)]
                w = huber_w(r, delta)
                A[np.ix_(cols, cols)] += (J * w[:, None]).T @ J
                b[cols] += (J * w[:, None]).T @ r
                cost += huber_cost(r, delta)
                n += len(r)
                meds.append((fr["hi"], fr["vs"], float(np.median(np.abs(r))) if len(r) else np.nan))
            conn.send((A, b, cost, n, meds))
        elif cmd == "free":
            # Per-hold free fit of the moving finger's joints (cameras and other joints fixed): how far each level
            # sits from the fitted line, i.e. linearity / coupling diagnostics.
            Ts, xm, lay, maxd = arg
            byhold = {}
            for i, fr in enumerate(frames):
                if fr["kind"] == "level":
                    byhold.setdefault(fr["hi"], []).append(i)
            out = {}
            for hi, idxs in byhold.items():
                fr0 = frames[idxs[0]]
                q0 = lay.A_of(fr0["ticks"], tref, fr0["down_k"]) @ xm
                f = C.SID2J[fr0["sid"]].split("_")[1]
                kk = [k for k, j in enumerate(J16) if j.split("_")[1] == f]
                x, lam = q0.copy(), 1e-3

                def ev(xx):
                    H, g, cst, nn = np.zeros((len(kk), len(kk))), np.zeros(len(kk)), 0.0, 0
                    for i in idxs:
                        fr = frames[i]
                        r, JC, JQ, fg, tt, c = F.contrib(K[fr["cam"]], obs[i], Ts[fr["slot"]],
                                                         {j: float(xx[k]) for k, j in enumerate(J16)}, maxd=maxd, roi_pad=int(maxd))
                        r = r + xm[lay.beta - 24 + fr["slot"]]
                        Jk, w = JQ[:, kk], huber_w(r, 3.0)
                        H += (Jk * w[:, None]).T @ Jk
                        g += (Jk * w[:, None]).T @ r
                        cst += huber_cost(r, 3.0)
                        nn += len(r)
                    return cst / max(nn, 1), H, g
                c, H, g = ev(x)
                for _ in range(10):
                    dg = np.diag(H).copy()
                    dg[dg < 1e-9] = 1
                    dx = -np.linalg.solve(H + lam * np.diag(dg), g)
                    xn = x.copy()
                    xn[kk] += dx
                    c2, H2, g2 = ev(xn)
                    if c2 < c:
                        x, c, H, g, lam = xn, c2, H2, g2, max(lam / 3, 1e-7)
                        if np.abs(dx).max() < 2e-5:
                            break
                    else:
                        lam *= 10
                        if lam > 1e4:
                            break
                out[hi] = dict(q=x, q_map=q0, kk=kk)
            conn.send(out)
        elif cmd == "metric":
            Ts, fin, kinds = arg
            out = []
            for i, fr in enumerate(frames):
                if fr["kind"] not in kinds:
                    continue
                q = {}
                for s in range(1, 17):
                    e = fin[s]
                    q[C.SID2J[s]] = min(max(e["rad_per_tick"] * fr["ticks"][s - 1] + e["offset_rad"], e["lo"]), e["hi"])
                fingers = [C.SID2J[fr["sid"]].split("_")[1]] if fr["kind"] == "level" else list(C.FINGERS)
                for f in fingers:
                    a, tip, sA = F.outline_metric(K[fr["cam"]], obs[i], Ts[fr["slot"]], q, C.CODE[f], distal[f])
                    out.append(dict(hi=fr["hi"], vs=fr["vs"], kind=fr["kind"], sid=fr["sid"], ok=fr["ok"], finger=f, all=a,
                                    tip=tip, signedA=sA))
            conn.send(out)


class Workers:
    def __init__(self, frames, nw, K, segp, tref, xml=C.MODEL_XML):
        groups = {}
        for fr in frames:
            groups.setdefault(fr["hi"], []).append(fr)
        his = sorted(groups)
        ctx = mpr.get_context("spawn")
        self.conns, self.procs = [], []
        for w in range(nw):
            part = [fr for hi in his[w::nw] for fr in groups[hi]]
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, part, K, segp, tref, str(xml)), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        for c in self.conns:
            c.recv()

    def call(self, cmd, arg):
        for c in self.conns:
            c.send((cmd, arg))
        return [c.recv() for c in self.conns]

    def stop(self):
        for c in self.conns:
            c.send(("stop", None))
        for p in self.procs:
            p.join(timeout=10)


def evaluate(W, Ts, xm, lay, sel, delta=C.HUBER, maxd=C.WINDOW_PX, cam_free=True):
    P = lay.P
    A, b, cost, n, meds = np.zeros((P, P)), np.zeros(P), 0.0, 0, []
    for A_, b_, c_, n_, m_ in W.call("eval", (Ts, xm, lay, delta, maxd, cam_free, sel)):
        A += A_
        b += b_
        cost += c_
        n += n_
        meds += m_
    return cost, n, A, b, meds


def lm(W, lay, Ts, xm, sel, log, maxd=C.WINDOW_PX, iters=25, lam=1e-2, tag="", free=None, rtol=1e-4):
    """Levenberg-Marquardt; `free` masks the parameters that move (default: all). Stops after two accepted steps
    in a row with relative improvement < rtol."""
    P = lay.P
    free = np.ones(P, bool) if free is None else free
    cost, n, A, b, meds = evaluate(W, Ts, xm, lay, sel, maxd=maxd)
    log(f"[{tag}] start cost/res {cost / n:.4f} n {n} median|r| {np.nanmedian([m[2] for m in meds]):.2f}px (window {maxd:g})")
    small = 0
    for it in range(iters):
        Af, bf = A[np.ix_(free, free)], b[free]
        dg = np.diag(Af).copy()
        dg[dg < 1e-9] = 1.0
        dx = np.zeros(P)
        dx[free] = -np.linalg.solve(Af + lam * np.diag(dg), bf)
        Tn = [left_update(Ts[s], dx[6 * s:6 * s + 6]) for s in range(len(Ts))]
        xn = xm + dx[24:]
        c2, n2, A2, b2, m2 = evaluate(W, Tn, xn, lay, sel, maxd=maxd)
        if c2 / n2 < cost / n - 1e-9:
            rel = (cost / n - c2 / n2) / (cost / n)
            Ts, xm, cost, n, A, b, meds = Tn, xn, c2, n2, A2, b2, m2
            lam = max(lam / 3, 1e-6)
            log(f"[{tag}] it {it} cost/res {cost / n:.4f} median|r| {np.nanmedian([m[2] for m in meds]):.2f}px rel {rel:.1e}")
            small = small + 1 if rel < rtol else 0
            if small >= 2 or np.abs(dx).max() < 1e-6:
                break
        else:
            lam *= 5
            log(f"[{tag}] it {it} rejected lam {lam:.0e}")
            if lam > 1e3:
                break
    return Ts, xm, cost / n, A, meds


def contact_check(a, b, holds, tref, xml=C.MODEL_XML):
    """Model finger-finger distance (collision meshes) and beyond-range flag for each hold under q = a + b (t - tref)."""
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)

    def finger_of(g):
        nm = m.body(int(m.geom_bodyid[g])).name.split("_")
        return nm[1] if len(nm) > 1 and nm[1] in C.FINGERS else None
    coll = [g for g in range(m.ngeom) if m.geom_group[g] == 1 and finger_of(g)]
    out, ft = [], np.zeros(6)
    for hi, h in holds:
        t = h["tag"]
        sid = t["sid"] if isinstance(t, dict) and "sid" in t else None
        ticks = np.array([h["pos"][str(s)] for s in range(1, 17)], float)
        q = a + b * (ticks - tref)
        d.qpos[:] = m.qpos0
        for k, j in enumerate(C.JOINTS16):
            d.qpos[m.joint(j).qposadr[0]] = q[k]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        best = (1.0, None, None)
        for f in ([C.SID2J[sid].split("_")[1]] if sid else list(C.FINGERS)):
            own = [g for g in coll if finger_of(g) == f]
            oth = [g for g in coll if finger_of(g) != f]
            for g1 in own:
                for g2 in oth:
                    dist = mujoco.mj_geomDistance(m, d, g1, g2, 0.05, ft)
                    if dist < best[0]:
                        best = (dist, f, finger_of(g2))
        beyond = []
        for k, j in enumerate(C.JOINTS16):
            if sid and k != sid - 1:
                continue
            lo, hi_ = m.jnt_range[m.joint(j).id]
            if q[k] < lo - 1e-3 or q[k] > hi_ + 1e-3:
                beyond.append(j)
        out.append(dict(hi=hi, sid=sid or 0, dist_mm=best[0] * 1000, fingers=(best[1], best[2]), beyond=beyond,
                        q_deg=float(np.degrees(q[sid - 1])) if sid else None, ticks=float(ticks[sid - 1]) if sid else None))
    return out


def _clipped_table(a, b, tref, xml=C.MODEL_XML):
    m = mujoco.MjModel.from_xml_path(str(xml))
    fin = {}
    for k, j in enumerate(C.JOINTS16):
        lo, hi = m.jnt_range[m.joint(j).id]
        fin[k + 1] = dict(rad_per_tick=float(b[k]), offset_rad=float(a[k] - b[k] * tref[k]), lo=float(lo), hi=float(hi))
    return fin


def run_ba(run, reg0, map0, segp, log, workers=C.WORKERS, prior_map=None, xml=C.MODEL_XML):
    """Full solve. reg0: {"T_cam_palm": {view: 4x4}}; map0 / prior_map: {joint: {rad_per_tick, offset_rad}}."""
    tref = run.tref
    frames = build_frames(run)
    log(f"photos {len(frames)}: " + str({k: sum(1 for f in frames if f['kind'] == k) for k in ('neutral', 'level', 'random')})
        + f"; workers {workers}")
    Ts0 = [np.array(reg0["T_cam_palm"][v.key]) for v in C.VIEWS]
    a0 = np.array([map0[j]["rad_per_tick"] * tref[k] + map0[j]["offset_rad"] for k, j in enumerate(C.JOINTS16)])
    b0 = np.array([map0[j]["rad_per_tick"] for j in C.JOINTS16])
    W = Workers(frames, workers, run.K, segp, tref, xml)
    log("workers ready (observations cached)")
    lay = Layout()
    sel = {"kinds": {"level", "neutral"}}
    # 1. all settled levels, wide window first (robust to the initial guess), then the working window
    Ts, xm, _, _, _ = lm(W, lay, Ts0, xm_init(lay, a0, b0), sel, log, maxd=C.WIDE_WINDOW_PX, iters=6, tag="map1-wide", rtol=1e-3)
    Ts1, xm1, _, _, _ = lm(W, lay, Ts, xm, sel, log, maxd=C.WINDOW_PX, iters=25, tag="map1")
    a1, b1 = mapping_table(lay, xm1)
    # 2. drop levels where the model fingers interpenetrate or the mapped angle leaves the model's range
    lev_holds = [(hi, h) for hi, h in enumerate(run.holds) if isinstance(h["tag"], dict) and "frac" in h["tag"]]
    con1 = contact_check(a1, b1, lev_holds, tref, xml)
    excl = {o["hi"] for o in con1 if o["dist_mm"] < C.CONTACT_MM or o["beyond"]}
    log(f"excluded levels (model contact / beyond range): {len(excl)}")
    sel2 = dict(sel, excl=excl)
    # 3. final solve
    Ts2, xm2, c2, _, meds2 = lm(W, lay, Ts1, xm1, sel2, log, maxd=C.WINDOW_PX, iters=25, tag="map2")
    a2, b2 = mapping_table(lay, xm2)
    # 4. independent single-view solves from the initial guess (consistency check -> confidence per joint)
    per_view = {}
    for v in C.VIEWS:
        sv = dict(sel2, views={v.key})
        Tv, xv, _, _, _ = lm(W, lay, Ts0, xm_init(lay, a0, b0), sv, log, maxd=C.WIDE_WINDOW_PX, iters=6, tag=f"{v.key}-wide", rtol=1e-3)
        Tv, xv, _, _, _ = lm(W, lay, Tv, xv, sv, log, maxd=C.WINDOW_PX, iters=25, tag=f"{v.key}-only")
        per_view[v.key] = mapping_table(lay, xv)
    # 5. hysteresis: extra offset on levels approached from above
    layh = Layout(hyst=True)
    xh = np.zeros(layh.P - 24)
    xh[:layh.e - 24] = xm2
    _, xh, _, _, _ = lm(W, layh, Ts2, xh, sel2, log, maxd=C.WINDOW_PX, iters=12, tag="hyst")
    hyst = xh[layh.e - 24:layh.e - 8]
    # 6. per-level free fits (diagnostic)
    free = {}
    for part in W.call("free", (Ts2, xm2, lay, C.WINDOW_PX)):
        free.update(part)
    log(f"free per-level fits: {len(free)} holds")
    # 7. metrics with the final map, clipped to the model range as a simulator would
    fin = _clipped_table(a2, b2, tref, xml)
    met = [r for part in W.call("metric", (Ts2, fin, {"level", "neutral", "random"})) for r in part]
    # 8. prior check: keep the previous mapping fixed, refit only the cameras -> did the hand itself change?
    prior = None
    if prior_map is not None:
        ap = np.array([prior_map[j]["rad_per_tick"] * tref[k] + prior_map[j]["offset_rad"] for k, j in enumerate(C.JOINTS16)])
        bp = np.array([prior_map[j]["rad_per_tick"] for j in C.JOINTS16])
        xp = xm_init(lay, ap, bp)
        xp[lay.beta - 24:lay.beta - 20] = xm2[lay.beta - 24:lay.beta - 20]
        mask = np.zeros(lay.P, bool)
        mask[:28] = True
        Tp, xp, _, _, _ = lm(W, lay, [t.copy() for t in Ts2], xp, sel2, log, maxd=C.WINDOW_PX, iters=15, tag="prior-map", free=mask)
        metp = [r for part in W.call("metric", (Tp, _clipped_table(ap, bp, tref, xml), {"level", "neutral", "random"})) for r in part]
        prior = dict(Ts=Tp, met=metp)
    W.stop()
    rnd_holds = [(hi, h) for hi, h in enumerate(run.holds) if isinstance(h["tag"], dict) and "random" in h["tag"]]
    return dict(Ts=Ts2, xm=xm2, lay=lay, a=a2, b=b2, per_view=per_view, hyst=hyst, free=free, met=met, con1=con1,
                con2=contact_check(a2, b2, lev_holds, tref, xml), con_r=contact_check(a2, b2, rnd_holds, tref, xml),
                EXC=excl, meds=meds2, cost=c2, prior=prior, tref=tref)


def stat(x):
    x = np.array([v for v in x if v == v])
    return [round(float(np.median(x)), 2), round(float(np.percentile(x, 90)), 2)] if len(x) else [None, None]


def summarize(run, D, met=None):
    """Outline / fingertip error (px): median and p90 of per-photo medians, overall, per view, neutral, random, per joint."""
    met = D["met"] if met is None else met
    exc = D["EXC"]
    lev = [r for r in met if r["kind"] == "level" and r["ok"] and r["hi"] not in exc]
    rcon = {o["hi"]: o for o in D["con_r"]}
    rnd = [r for r in met if r["kind"] == "random"]
    neu = [r for r in met if r["kind"] == "neutral"]
    return dict(
        levels=dict(n=len(lev), outline=stat([r["all"][0] for r in lev]), tip=stat([r["tip"][0] for r in lev])),
        per_view={v.key: dict(outline=stat([r["all"][0] for r in lev if r["vs"] == v.key]),
                              tip=stat([r["tip"][0] for r in lev if r["vs"] == v.key])) for v in C.VIEWS},
        neutral=dict(outline=stat([r["all"][0] for r in neu]), tip=stat([r["tip"][0] for r in neu])),
        random=dict(poses=len(rcon), poses_contact=sum(1 for o in rcon.values() if o["dist_mm"] < C.CONTACT_MM),
                    outline=stat([r["all"][0] for r in rnd]), tip=stat([r["tip"][0] for r in rnd])),
        per_joint={str(s): dict(outline=stat([r["all"][0] for r in lev if r["sid"] == s]),
                                tip=stat([r["tip"][0] for r in lev if r["sid"] == s])) for s in range(1, 17)},
        excluded=len(exc))


def deg(x):
    return math.degrees(x)
