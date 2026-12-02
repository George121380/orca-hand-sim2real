"""Overlay sheets and the fit video (model outline drawn on the real photos)."""
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np

from . import config as C
from .linmap import joint_angle, trapezoid

COL = {1: (230, 230, 230), 2: (60, 60, 255), 3: (60, 220, 60), 4: (255, 140, 40), 5: (40, 220, 255), 6: (255, 80, 255)}
NAMES = {"thumb_mcp": "thumb MCP", "thumb_abd": "thumb abduction", "thumb_pip": "thumb PIP", "thumb_dip": "thumb DIP",
         "index_abd": "index abduction", "index_mcp": "index MCP", "index_pip": "index PIP", "middle_abd": "middle abduction",
         "middle_mcp": "middle MCP", "middle_pip": "middle PIP", "ring_abd": "ring abduction", "ring_mcp": "ring MCP",
         "ring_pip": "ring PIP", "pinky_abd": "pinky abduction", "pinky_mcp": "pinky MCP", "pinky_pip": "pinky PIP"}
SERVO_DELAY_S = 0.045        # measured dead time before a commanded move starts


class Painter:
    def __init__(self, run):
        from .model import Model
        self.run = run
        self.M = Model()
        self.fin = {j["servo_id"]: j for j in json.load(open(run.result_dir / "final_mapping.json"))["joints"]}
        reg = json.load(open(run.result_dir / "final_registration.json"))
        self.T = {v.key: np.array(reg["T_cam_palm"][v.key]) for v in C.VIEWS}

    def q_of(self, pos):
        return {self.fin[s]["joint"]: joint_angle(self.fin[s], pos[str(s)] if str(s) in pos else pos[s]) for s in range(1, 17)}

    def draw(self, im, view, q, highlight=None, thick=1):
        lab = self.M.seg(self.T[view.key], q, self.run.K[view.serial])
        cls = self.M.cls_code[lab]
        out = im.copy()
        for k, c in COL.items():
            cnts, _ = cv2.findContours((cls == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if highlight is not None and k not in (highlight, 1):
                c = (170, 170, 170)
            cv2.drawContours(out, cnts, -1, c, thick + 2 if k == highlight else thick, cv2.LINE_AA)
        ys, xs = np.nonzero(lab)
        return out, (xs.min(), ys.min(), xs.max(), ys.max()), cls


def crop(im, box, pad=50, size=(400, 300)):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w = max(x1 - x0, (y1 - y0) * size[0] / size[1]) + 2 * pad
    h = w * size[1] / size[0]
    X0, Y0 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
    X1, Y1 = int(min(im.shape[1], cx + w / 2)), int(min(im.shape[0], cy + h / 2))
    return cv2.resize(im[Y0:Y1, X0:X1], size, interpolation=cv2.INTER_AREA)


def label(t, txt):
    cv2.putText(t, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(t, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def sheets(run):
    """jNN.jpg: per joint, rows = views, columns = lowest / middle / highest usable level. Plus neutral and the
    held-out random poses."""
    out = run.report_dir
    out.mkdir(parents=True, exist_ok=True)
    P = Painter(run)
    for sid in range(1, 17):
        j = P.fin[sid]["joint"]
        code = C.CODE[j.split("_")[1]]
        lv = sorted((h for h in run.holds if isinstance(h["tag"], dict) and h["tag"].get("sid") == sid
                     and h["tag"].get("dir") == "up" and run.level_ok(h)[0]), key=lambda h: h["pos"][str(sid)])
        if not lv:
            continue
        rows = []
        for v in C.VIEWS:
            row = []
            for h in (lv[0], lv[len(lv) // 2], lv[-1]):
                q = P.q_of(h["pos"])
                o, box, cls = P.draw(cv2.imread(run.frame_for(v.serial, h)), v, q, code)
                fb = np.nonzero(cls == code)
                fbox = (fb[1].min(), fb[0].min(), fb[1].max(), fb[0].max()) if len(fb[0]) else box
                row.append(label(crop(o, fbox, pad=60), f"{h['pos'][str(sid)]:.0f} ticks -> {math.degrees(q[j]):+.0f} deg  {v.label}"))
            rows.append(np.hstack(row))
        cv2.imwrite(str(out / f"j{sid:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
    nh = run.neutral_hold()
    for v in C.VIEWS:
        o, _, _ = P.draw(cv2.imread(run.frame_for(v.serial, nh)), v, P.q_of(nh["pos"]))
        cv2.imwrite(str(out / f"neutral_{v.key}.jpg"), o, [cv2.IMWRITE_JPEG_QUALITY, 85])
    rnd = [h for h in run.holds if isinstance(h["tag"], dict) and "random" in h["tag"]]
    rows = []
    for h in rnd[:24:4]:
        row = []
        for v in C.VIEWS:
            o, box, _ = P.draw(cv2.imread(run.frame_for(v.serial, h)), v, P.q_of(h["pos"]), None, 2)
            row.append(label(crop(o, box, pad=30, size=(480, 360)), f"random pose {h['tag']['random']}  {v.label}"))
        rows.append(np.hstack(row))
    if rows:
        cv2.imwrite(str(out / "random_poses.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def _font(size=22):
    from PIL import ImageFont
    for fp in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
               "/System/Library/Fonts/Helvetica.ttc"):
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def ticks_at(holds, t):
    """Servo positions at wall time t, interpolated between holds with the measured move profile."""
    k = 0
    while k + 1 < len(holds) and holds[k + 1]["t0"] <= t:
        k += 1
    cur = {int(s): v for s, v in holds[k]["pos"].items() if int(s) <= 16}
    if k == 0:
        return cur, holds[k]
    pre = {int(s): v for s, v in holds[k - 1]["pos"].items() if int(s) <= 16}
    tau = t - holds[k]["t0"] - SERVO_DELAY_S
    return {s: (pre[s] + math.copysign(trapezoid(cur[s] - pre[s], tau), cur[s] - pre[s]) if cur[s] != pre[s] else cur[s])
            for s in cur}, holds[k]


def video_chunk(run, ci, n):
    """Render chunk ci of n of the fit video (cam6 frames at half rate, nearest cam5 frame alongside)."""
    from PIL import Image, ImageDraw
    P, font = Painter(run), _font()
    H_ = run.holds
    va, vb = C.VIEWS
    fa = [(t, f) for t, f, _ in run.frames[va.serial]]
    fb = [(t, f) for t, f, _ in run.frames[vb.serial]]
    ta = np.array([t for t, _ in fa])
    start, end = H_[0]["t0"], H_[-1]["t1"]
    todo = [(t, f) for t, f in fb[::2] if start <= t <= end]
    todo = todo[ci * len(todo) // n:(ci + 1) * len(todo) // n]
    path = run.report_dir / f"_vid_{ci:02d}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1280x404", "-r", "15",
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-preset", "veryfast", str(path)],
                          stdin=subprocess.PIPE)
    for t, fnb in todo:
        fna = fa[int(np.argmin(np.abs(ta - t)))][1]
        tk, h = ticks_at(H_, t)
        q = {P.fin[s]["joint"]: joint_angle(P.fin[s], v) for s, v in tk.items()}
        tag = h["tag"]
        if isinstance(tag, dict) and "sid" in tag:
            e = P.fin[tag["sid"]]
            name = e["joint"].replace("right_", "")
            hc = C.CODE[name.split("_")[0]]
            txt = f"servo {e['servo_id']}  {NAMES[name]}:  {tk[tag['sid']]:.0f} ticks -> {math.degrees(q[e['joint']]):+.0f} deg"
        elif isinstance(tag, dict) and ("random" in tag or "random_back" in tag):
            hc, txt = None, "held-out check: random 16-joint poses (not used in the fit)"
        else:
            hc, txt = None, "neutral pose"
        tiles = []
        for v, fn in ((va, fna), (vb, fnb)):
            o, _, _ = P.draw(cv2.imread(fn), v, q, hc, thick=1 if hc is not None else 3)
            tiles.append(cv2.resize(o, (640, 360), interpolation=cv2.INTER_AREA))
        bar = np.zeros((44, 1280, 3), np.uint8)
        bar[:] = (40, 36, 32)
        pil = Image.fromarray(cv2.cvtColor(bar, cv2.COLOR_BGR2RGB))
        ImageDraw.Draw(pil).text((12, 9), txt, font=font, fill=(255, 255, 255))
        ff.stdin.write(np.vstack([cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR), np.hstack(tiles)]).tobytes())
    ff.stdin.close()
    ff.wait()
    return path


def video(run, procs=14):
    """Render in independent processes (a forked OpenGL context deadlocks), then join without re-encoding."""
    run.report_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    ps = [subprocess.Popen([sys.executable, "-m", "hand_align", "_video-chunk", str(run.root), str(i), str(procs)], env=env,
                           stdout=subprocess.DEVNULL) for i in range(procs)]
    if any(p.wait() for p in ps):
        raise RuntimeError("a video chunk failed")
    lst = run.report_dir / "_vid_list.txt"
    lst.write_text("".join(f"file '{run.report_dir / f'_vid_{i:02d}.mp4'}'\n" for i in range(procs)))
    out = run.report_dir / "fit_video.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-movflags", "+faststart", str(out)], check=True)
    for i in range(procs):
        (run.report_dir / f"_vid_{i:02d}.mp4").unlink(missing_ok=True)
    lst.unlink()
    return out
