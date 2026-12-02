"""One alignment run on disk.

    <run>/capture.json        holds written by `capture` (servo targets and settled encoder ticks, wall-clock times)
    <run>/joint_ranges.json   saved travel used for the capture (servo id, joint, min / neutral / max ticks)
    <run>/intrinsics.json     colour intrinsics per camera serial
    <run>/frames/             JPEGs + index.json written by the recorder
    <run>/scene.json          optional: static ignore polygons per view, {"static_ignore": {"c6": [[[x, y], ...]]}}
    <run>/fit/                intermediate files (tag corners, initial pose, bright zones, solver state, log)
    <run>/result/             final_mapping.json, final_registration.json, summary.json, compare_prior.json
    <run>/report/             overlay sheets and the fit video
"""
import json
from pathlib import Path

import numpy as np

from . import config as C


def _load(path):
    with open(path) as f:
        return json.load(f)


class Run:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.capture = _load(self.root / "capture.json")
        self.holds = self.capture["holds"]
        jr_path = self.root / "joint_ranges.json"
        if not jr_path.exists():                                  # name used by the first runs
            jr_path = self.root / "joint_ranges_used.json"
        self.jr = {j["servo_id"]: j for j in _load(jr_path)["joints"]}
        for s, j in C.SID2J.items():
            name = self.jr[s]["joint"]
            if (name if name.startswith("right_") else "right_" + name) != j:
                raise ValueError(f"servo {s} is {name} in {jr_path}, expected {j}")
        intr = _load(self.root / "intrinsics.json")
        self.K = {v.serial: np.array([[intr[v.serial]["fx"], 0, intr[v.serial]["ppx"]],
                                      [0, intr[v.serial]["fy"], intr[v.serial]["ppy"]], [0, 0, 1.0]]) for v in C.VIEWS}
        self.intrinsics = intr
        fdir = self.root / "frames"
        idx = _load(fdir / "index.json")
        # (RealSense global timestamp s, path, wall clock s), sorted per camera
        self.frames = {v.serial: sorted((x[3] / 1e3, str(fdir / x[5]), x[2]) for x in idx if x[0] == v.serial)
                       for v in C.VIEWS}
        self._ftimes = {s: np.array([t for t, _, _ in fr]) for s, fr in self.frames.items()}
        self.tref = np.array([self.jr[s]["neutral_ticks"] for s in range(1, 17)], float)
        scene = self.root / "scene.json"
        self.scene = _load(scene) if scene.exists() else {}
        self.fit_dir, self.result_dir, self.report_dir = self.root / "fit", self.root / "result", self.root / "report"

    # ---- frames ---------------------------------------------------------------------------------------------
    def frames_between(self, serial, t0, t1):
        fr, ts = self.frames[serial], self._ftimes[serial]
        i0, i1 = np.searchsorted(ts, t0, "left"), np.searchsorted(ts, t1, "right")
        return [(fr[i][0], fr[i][1]) for i in range(i0, i1)]

    def frame_for(self, serial, h, lead=C.FRAME_LEAD_S, tail=C.FRAME_TAIL_S):
        """The last frame of a hold once the servos have settled (None if the camera dropped it)."""
        c = self.frames_between(serial, h["t0"] + lead, h["t1"] - tail)
        return c[-1][1] if c else None

    # ---- holds ----------------------------------------------------------------------------------------------
    @staticmethod
    def ticks_of(h):
        return np.array([h["pos"][str(s)] for s in range(1, 17)], float)

    def neutral_hold(self):
        return next(h for h in self.holds if h["tag"] == "neutral")

    def kind(self, h):
        """neutral | level | random | None (moving / unsettled)."""
        t = h["tag"]
        if not isinstance(t, dict):
            return "neutral"
        if "frac" in t:
            return "level"
        if "random" in t:
            return "random"
        if np.abs(self.ticks_of(h) - self.tref).max() <= C.NEUTRAL_TOL:
            return "neutral"
        return None

    def level_ok(self, h):
        """A single-joint level is usable if the servo reached its target and no other joint was pushed."""
        t = h["tag"]
        if not isinstance(t, dict):
            return True, []
        if "frac" not in t:
            return False, ["back"]
        why, sid = [], t["sid"]
        if abs(h["pos"][str(sid)] - t["target"]) > C.REACH_TOL:
            why.append("not_reached")
        neu = self.holds[0]["pos"]
        for k, v in h["pos"].items():
            if int(k) != sid and abs(v - neu[k]) > C.PUSH_TOL:      # includes the held wrist (17)
                why.append(f"pushed_id{k}")
        return not why, why

    def neutral_like_holds(self):
        """Holds at the saved neutral (start, end, every return) - used to initialise the camera poses."""
        out = []
        for i, h in enumerate(self.holds):
            t = h["tag"]
            if t in ("neutral", "neutral_end") or (isinstance(t, dict) and ("back" in t or "random_back" in t)):
                out.append((i, h))
        return out
