"""Actuator bench: step, staircase and sine tests of every finger servo, one joint at a time.

    python actuator_bench.py --ranges ../../hardware/config/joint_ranges_example.json --out data/raw_new
    python actuator_bench.py --ranges my_ranges.json --joints 6 --no-sine

Each joint is moved inside the middle of its saved travel (15-90 %), never to the ends. Goals are streamed with a
broadcast SYNC_WRITE (no acknowledgement) and positions read back as fast as the bus allows (~1 kHz for one servo).
A current guard aborts a joint that stalls. Writes data/raw_new/joint_XX.npz (same format as data/raw); then run
analyze.py on that folder. Takes about 12 minutes for all 16 joints.
"""
import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sts3215"))
from sts3215.protocol import SerialBus, encode_position, error_labels, signed_magnitude  # noqa: E402

TL = 500                                   # RAM torque limit (per mille) during the tests
CUR_SUSTAIN_MA, CUR_SUSTAIN_S, CUR_PEAK_MA = 400, 0.03, 1200


class Abort(Exception):
    pass


class Bench:
    def __init__(self, port, ranges):
        self.bus = SerialBus(port, 1_000_000)
        self.R = ranges

    def bounds(self, sid):
        j = self.R[sid]
        return min(j["minimum_ticks"], j["maximum_ticks"]), max(j["minimum_ticks"], j["maximum_ticks"])

    def off_all(self):
        for _ in range(3):
            self.bus.write(254, 40, b"\x00", verify=False)
            time.sleep(0.004)

    def state(self, sid):
        for _ in range(4):
            d, e = self.bus.read(sid, 56, 15)
            if 100 <= d[6] <= 135:                    # plausible voltage byte: a clean frame
                return (signed_magnitude(int.from_bytes(d[0:2], "little"), 15), signed_magnitude(int.from_bytes(d[2:4], "little"), 15),
                        int.from_bytes(d[13:15], "little") * 6.5, d[6] / 10, d[9] | e)
        raise Abort(f"id{sid}: implausible frames")

    def profile(self, sid, pos, speed, acc):
        self.bus.write(sid, 41, bytes([acc]) + struct.pack("<HHH", encode_position(int(pos)), 0, speed), verify=False)
        time.sleep(0.003)

    def guard(self, sid):
        lo, hi = self.bounds(sid)
        since = [None]

        def check(pos, cur, err, t):
            if cur > CUR_PEAK_MA:
                raise Abort(f"id{sid} current peak {cur} mA")
            if cur > CUR_SUSTAIN_MA:
                since[0] = since[0] if since[0] is not None else t
                if t - since[0] > CUR_SUSTAIN_S:
                    raise Abort(f"id{sid} sustained current {cur} mA")
            else:
                since[0] = None
            if err & (8 | 32):
                raise Abort(f"id{sid} fault {error_labels(err)}")
            if pos < lo - 30 or pos > hi + 30:
                raise Abort(f"id{sid} position {pos} outside [{lo}, {hi}]")
        return check

    def move_slow(self, sid, target, timeout=5.0):
        check = self.guard(sid)
        self.profile(sid, target, 400, 20)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            pos, _, cur, _, err = self.state(sid)
            check(pos, cur, err, time.monotonic() - t0)
            if abs(pos - target) <= 6:
                return True
            time.sleep(0.01)
        return False

    def schedule(self, sid, fn, duration, cmd_rate=100.0):
        """Stream fn(t) as the goal at cmd_rate, read as fast as possible. Rows: wall, t, target, pos, speed, mA, V."""
        check, rows = self.guard(sid), []
        t0, w0, nxt, last = time.monotonic(), time.time(), 0.0, None
        while (t := time.monotonic() - t0) <= duration:
            if t >= nxt:
                tgt = int(round(fn(t)))
                if tgt != last:
                    self.bus.sync_positions({sid: tgt})
                    last = tgt
                nxt += 1.0 / cmd_rate
            pos, spd, cur, v, err = self.state(sid)
            check(pos, cur, err, t)
            rows.append((w0 + t, t, last, pos, spd, cur, v))
        return np.array(rows, float)

    def joint(self, sid, sine=True):
        lo, hi = self.bounds(sid)
        L = lambda f: lo + f * (hi - lo)                # noqa: E731
        mid = L(0.5)
        segs, p0 = {}, self.state(sid)[0]
        try:
            self.bus.write(sid, 48, struct.pack("<H", 300))
            self.profile(sid, p0, 300, 20)
            self.bus.write(sid, 40, b"\x01")
            self.move_slow(sid, int(mid))
            self.bus.write(sid, 48, struct.pack("<H", TL))
            self.profile(sid, int(mid), 0, 0)           # speed / acceleration 0 = firmware maximum
            segs["hold"] = self.schedule(sid, lambda t: mid, 1.0)
            levels = [0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 0.75, 0.6, 0.45, 0.3, 0.15]
            segs["stairs"] = self.schedule(sid, lambda t: L(levels[min(int(t / 0.8), len(levels) - 1)]), 0.8 * len(levels))
            strokes = [0.1, 0.9, 0.1, 0.9, 0.5]
            segs["stroke"] = self.schedule(sid, lambda t: L(strokes[min(int(t / 1.0), len(strokes) - 1)]), 1.0 * len(strokes))
            if sine:
                for amp, freqs in ((60, (1, 2, 3, 4, 6)), (150, (1, 2))):
                    a = min(amp, (hi - lo) * 0.35)
                    for f in freqs:
                        segs[f"sine_a{amp}_f{f}"] = self.schedule(sid, lambda t, f=f, a=a: mid + a * math.sin(2 * math.pi * f * t), 2.0)
                        segs[f"sine_a{amp}_f{f}_settle"] = self.schedule(sid, lambda t: mid, 0.3)
            self.bus.write(sid, 48, struct.pack("<H", 300))
            self.move_slow(sid, p0)
            abort = None
        except Exception as ex:                          # keep what was recorded, make the hand safe
            abort = repr(ex)
            self.off_all()
        finally:
            self.bus.write(sid, 40, b"\x00", verify=False)
            time.sleep(0.05)
        return segs, abort


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranges", required=True, help="saved joint travel: {joints: [{servo_id, joint, minimum_ticks, maximum_ticks, ...}]}")
    ap.add_argument("--out", default="data/raw_new")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--joints", help="comma-separated servo ids (default 1-16)")
    ap.add_argument("--no-sine", action="store_true")
    a = ap.parse_args()
    ranges = {j["servo_id"]: j for j in json.load(open(a.ranges))["joints"]}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b = Bench(a.port, ranges)
    try:
        b.off_all()
        for sid in ([int(x) for x in a.joints.split(",")] if a.joints else range(1, 17)):
            segs, abort = b.joint(sid, sine=not a.no_sine)
            t0 = segs["hold"][0, 0] if "hold" in segs else 0.0
            arrays = {}
            for k, v in segs.items():
                v = v.copy()
                v[:, 0] -= t0
                arrays["seg_" + k] = v.astype(np.float32)
            meta = dict(sid=sid, joint=ranges[sid]["joint"], range=list(b.bounds(sid)), abort=abort)
            np.savez_compressed(out / f"joint_{sid:02d}.npz", meta=np.array(json.dumps(meta)), **arrays)
            print(f"id{sid:2d} {ranges[sid]['joint']:16s} segments {len(segs):2d} {abort or 'ok'}", flush=True)
    finally:
        b.off_all()
        for sid in range(1, 18):
            try:
                b.bus.write(sid, 48, struct.pack("<H", 100))
            except Exception:
                pass
        b.bus.close()
        print("done; torque off, torque limit back to 10 %")


if __name__ == "__main__":
    main()
