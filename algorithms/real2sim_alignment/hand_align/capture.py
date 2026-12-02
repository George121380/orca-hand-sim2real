"""Bench capture: drive the hand through known poses while two cameras record.

All 16 finger joints start at their saved neutral (low torque). One joint at a time walks a staircase over 5..95 % of
its saved travel (10 levels up, 5 down, 0.6 s each) and returns to neutral. Then 24 random 16-joint poses are held
(1.4 s each, back to neutral every 6) - these are never used in the fit, only to check it. The wrist servo is held at
whatever position it is in. A current guard aborts a joint that pushes or stalls. About 4 minutes.

Needs exclusive access to the servo bus and both cameras.
"""
import json
import random
import struct
import subprocess
import sys
import time
from pathlib import Path

from . import config as C


class Abort(Exception):
    pass


def joint_ranges(cal_path=C.HARDWARE_CAL):
    """Saved travel per servo from the servo console's calibration file (panel_travel)."""
    cal = json.load(open(cal_path))["servos"]
    return {int(k): {"servo_id": int(k), "joint": v["joint"], "minimum_ticks": v["panel_travel"]["minimum"],
                     "maximum_ticks": v["panel_travel"]["maximum"], "neutral_ticks": v["panel_travel"]["neutral"]}
            for k, v in cal.items()}


def _port_holders(port):
    out = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            for fd in (p / "fd").iterdir():
                if str(fd.readlink()) == port:
                    out.append(int(p.name))
        except (PermissionError, FileNotFoundError, OSError):
            continue
    return out


class Recorder:
    def __init__(self, out_dir, serials, python=sys.executable):
        self.p = subprocess.Popen([python, "-m", "hand_align.recorder", str(out_dir), ",".join(serials)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if not line.startswith("READY "):
            raise RuntimeError(f"recorder failed: {line}")
        self.intrinsics = json.loads(line[6:])

    def _cmd(self, c, expect):
        self.p.stdin.write(c + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline().strip()
        if not line.startswith(expect):
            raise RuntimeError(f"recorder: {line}")
        return line

    def start(self):
        self._cmd("start", "RECORDING")

    def stop(self):
        line = self._cmd("stop", "DONE")
        self.p.wait(timeout=30)
        return int(line.split()[1])


def capture(run_dir, joints=None, random_poses=C.RANDOM_POSES, port=C.SERIAL_PORT, cal_path=C.HARDWARE_CAL, log=print):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/sts3215"))     # repo checkout
    from sts3215.protocol import Decoder, SerialBus, encode_position, error_labels, packet, signed_magnitude

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    holders = _port_holders(port)
    if holders:
        raise SystemExit(f"{port} is open in process(es) {holders}: stop the servo console first")
    R = joint_ranges(cal_path)
    json.dump({"source": str(cal_path), "joints": [R[i] for i in sorted(R)]}, open(run_dir / "joint_ranges.json", "w"), indent=1)
    ids = list(range(1, 17))
    only = joints or ids
    rec = Recorder(run_dir / "frames", [v.serial for v in C.VIEWS])
    json.dump(rec.intrinsics, open(run_dir / "intrinsics.json", "w"), indent=1)
    bus = SerialBus(port, C.BAUD)
    ser = bus.serial
    high = {}
    result = {"started": time.time(), "neutral_ticks": {s: R[s]["neutral_ticks"] for s in ids}, "holds": [], "aborts": []}

    def off_all():
        for _ in range(3):
            bus.write(254, 40, b"\x00", verify=False)
            time.sleep(0.004)

    def _sync_read(want):
        raw = packet(254, 0x82, bytes([56, 15]) + bytes(want))
        bus._send(raw)
        dec, got = Decoder(), {}
        deadline = time.monotonic() + 0.03
        while time.monotonic() < deadline and len(got) < len(want):
            for f in dec.feed(ser.read(max(1, ser.in_waiting))):
                if f.raw != raw and f.servo_id in want and len(f.data) == 15 and 100 <= f.data[6] <= 135:
                    d = f.data
                    got[f.servo_id] = (signed_magnitude(int.from_bytes(d[0:2], "little"), 15),
                                       int.from_bytes(d[13:15], "little") * 6.5, d[9] | f.error)
        return got

    def read_all(want=ids + [C.WRIST_ID]):
        """Position, current (mA) and error flags of every servo (sync read, single reads as fallback)."""
        got = {}
        for _ in range(4):
            missing = [i for i in want if i not in got]
            if not missing:
                break
            got.update(_sync_read(missing))
        for i in want:
            if i not in got:
                d, e = bus.read(i, 56, 15)
                got[i] = (signed_magnitude(int.from_bytes(d[0:2], "little"), 15), int.from_bytes(d[13:15], "little") * 6.5, d[9] | e)
        return got

    def bounds(sid):
        j = R[sid]
        return min(j["minimum_ticks"], j["maximum_ticks"]), max(j["minimum_ticks"], j["maximum_ticks"])

    def profile(sid, pos, speed, acc):
        bus.write(sid, 41, bytes([acc]) + struct.pack("<HHH", encode_position(pos), 0, speed), verify=False)
        time.sleep(0.003)

    def guard(st, t, moving):
        for sid, (pos, cur, err) in st.items():
            if sid == C.WRIST_ID:
                continue
            lim = C.CURRENT_MOVING_MA if sid == moving else C.CURRENT_OTHER_MA
            if cur > C.CURRENT_PEAK_MA:
                raise Abort(f"id{sid} current peak {cur}")
            if cur > lim:
                high.setdefault(sid, t)
                if t - high[sid] > 0.05:
                    raise Abort(f"id{sid} sustained current {cur} (moving id{moving})")
            else:
                high.pop(sid, None)
            if err & (8 | 32):
                raise Abort(f"id{sid} fault {error_labels(err)}")

    def hold(moving, dur, tag):
        t0, w0, rows = time.monotonic(), time.time(), []
        while time.monotonic() - t0 < dur:
            st = read_all()
            guard(st, time.monotonic() - t0, moving)
            rows.append((time.time(), {s: v[0] for s, v in st.items()}))
        tail = [r for r in rows if r[0] > rows[-1][0] - 0.2]          # settled estimate: last 0.2 s
        pos = {s: sum(r[1].get(s, 0) for r in tail) / max(1, len(tail)) for s in ids + [C.WRIST_ID]}
        result["holds"].append({"tag": tag, "t0": w0, "t1": time.time(), "pos": pos, "n": len(rows)})
        return pos

    try:
        off_all()
        st0 = read_all()
        result["start_ticks"] = {s: v[0] for s, v in st0.items()}
        for s in ids + [C.WRIST_ID]:                    # arm everything where it is, then go slowly to neutral
            bus.write(s, 48, struct.pack("<H", C.TORQUE_HOLD))
            profile(s, st0[s][0], 200, 10)
            bus.write(s, 40, b"\x01")
        result["wrist_hold_ticks"] = st0[C.WRIST_ID][0]
        for s in ids:
            profile(s, R[s]["neutral_ticks"], 250, 10)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 6:
            st = read_all()
            guard(st, time.monotonic() - t0, None)
            if all(abs(st[s][0] - R[s]["neutral_ticks"]) <= 8 for s in ids if s in st):
                break
        time.sleep(0.5)
        rec.start()
        hold(None, 1.5, "neutral")
        for sid in only:
            lo, hi = bounds(sid)
            try:
                bus.write(sid, 48, struct.pack("<H", C.TORQUE_MOVE))
                profile(sid, R[sid]["neutral_ticks"], 0, 0)
                for i, f in enumerate(C.LEVELS_UP + C.LEVELS_DOWN):
                    tgt = int(round(lo + f * (hi - lo)))
                    bus.sync_positions({sid: tgt})
                    hold(sid, C.LEVEL_HOLD_S, {"sid": sid, "frac": f, "target": tgt, "dir": "up" if i < len(C.LEVELS_UP) else "down"})
                profile(sid, R[sid]["neutral_ticks"], 400, 20)
                hold(sid, 1.2, {"sid": sid, "back": True})
                bus.write(sid, 48, struct.pack("<H", C.TORQUE_HOLD))
                log(f"id{sid:2d} {R[sid]['joint']} ok")
            except Abort as ex:
                result["aborts"].append({"sid": sid, "reason": str(ex)})
                log(f"id{sid:2d} abort: {ex}")
                profile(sid, R[sid]["neutral_ticks"], 300, 10)
                time.sleep(1.0)
                if any(v[1] > C.CURRENT_OTHER_MA for v in read_all().values()):
                    off_all()
                    raise
        rng = random.Random(C.RANDOM_SEED)
        for s in ids:
            bus.write(s, 48, struct.pack("<H", C.TORQUE_MOVE))
            profile(s, R[s]["neutral_ticks"], 700, 20)
        for k in range(random_poses):
            tg = {}
            for s in ids:
                lo, hi = bounds(s)
                u = rng.uniform(0.3, 0.7) if s in C.ABD_IDS else rng.uniform(0.1, 0.9)
                tg[s] = int(round(lo + u * (hi - lo)))
            try:
                bus.sync_positions(tg)
                hold(None, C.RANDOM_HOLD_S, {"random": k, "targets": tg})
            except Abort as ex:
                result["aborts"].append({"random": k, "reason": str(ex)})
                log(f"random {k} abort: {ex}")
            if k % 6 == 5 or (result["aborts"] and result["aborts"][-1].get("random") == k):
                bus.sync_positions({s: R[s]["neutral_ticks"] for s in ids})
                hold(None, 1.2, {"random_back": k})
        bus.sync_positions({s: R[s]["neutral_ticks"] for s in ids})
        hold(None, 1.5, "neutral_end")
    finally:
        try:
            result["frames"] = rec.stop()
        except Exception as ex:
            result["recorder_error"] = str(ex)
        off_all()
        for s in range(1, 18):
            try:
                bus.write(s, 48, struct.pack("<H", 100))          # back to the 10 % default
            except Exception:
                pass
        bus.close()
        json.dump(result, open(run_dir / "capture.json", "w"))
        log(f"done; torque off; holds {len(result['holds'])}, aborts {result['aborts']}")
    return result
