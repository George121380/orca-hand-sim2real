"""OrcaHand v1 serial IO for the cube runtime (17 Feetech STS3215 on /dev/ttyACM0, 1 Mbaud).

Modelled on the bench script that measured the servo response the policy was trained against
(tools/bench/actuator_bench.py): torque limit register 500, acceleration/speed registers 0 (= firmware
maximum, ~5000 ticks/s^2 and ~1900 ticks/s), Goal Position streamed with broadcast SYNC_WRITE (no ACK),
state read with SYNC_READ of registers 56..70. Uses the sts3215 driver in tools/sts3215. Nothing else may
hold the serial port (stop the servo console first).
"""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'tools/sts3215'))   # repo checkout without pip install
from sts3215.protocol import Decoder, SerialBus, error_labels, packet, signed_magnitude  # noqa: E402

ADDR_TORQUE, ADDR_ACC, ADDR_GOAL, ADDR_TL, ADDR_STATE = 40, 41, 42, 48, 56
WRIST_ID = 17
FAULT_ABORT = 4 | 8 | 32          # over-temperature, over-current, overload


class Abort(Exception):
    pass


class Guard:
    """Per-servo limits checked on every state read; any violation aborts the run (torque off)."""

    def __init__(self, n, lo_ticks, hi_ticks, temp_max=65, volt=(10.5, 13.6), range_margin=40,
                 cur_sustain_ma=1100, cur_sustain_s=1.5, cur_peak_ma=2200, missing_max=5):
        self.lo, self.hi = np.asarray(lo_ticks), np.asarray(hi_ticks)
        self.temp_max, self.volt, self.margin = temp_max, volt, range_margin
        self.cur_sustain, self.cur_sustain_s, self.cur_peak = cur_sustain_ma, cur_sustain_s, cur_peak_ma
        self.missing_max = missing_max
        self.high_since = [None] * n
        self.missing = np.zeros(n, int)
        # a single corrupted status frame must not stop a run: temperature has to be over the limit on 3 consecutive
        # reads, a fault bit or an out-of-range position on 2 (temperature rises over seconds, so this costs nothing)
        self.persist = dict(temp=3, fault=2, range=2)
        self.count = {k: np.zeros(n, int) for k in self.persist}

    def _strike(self, kind, i, bad, msg):
        self.count[kind][i] = self.count[kind][i] + 1 if bad else 0
        if self.count[kind][i] >= self.persist[kind]:
            raise Abort(msg + (f' ({self.count[kind][i]} reads in a row)' if self.persist[kind] > 1 else ''))

    def check(self, st, names, t):
        for i, name in enumerate(names):
            if not st['ok'][i]:
                self.missing[i] += 1
                if self.missing[i] >= self.missing_max:
                    raise Abort(f'{name}: no reply for {self.missing[i]} reads')
                continue
            self.missing[i] = 0
            self._strike('fault', i, bool(st['err'][i] & FAULT_ABORT), f'{name}: servo fault {error_labels(int(st["err"][i]))}')
            self._strike('temp', i, st['temp'][i] >= self.temp_max, f'{name}: temperature {st["temp"][i]} C')
            if not self.volt[0] <= st['volt'][i] <= self.volt[1]:
                raise Abort(f'{name}: voltage {st["volt"][i]:.1f} V')
            p = st['ticks'][i]
            self._strike('range', i, p < self.lo[i] - self.margin or p > self.hi[i] + self.margin,
                         f'{name}: position {p} outside usable [{self.lo[i]}, {self.hi[i]}] by > {self.margin} ticks')
            c = st['cur_ma'][i]
            if c > self.cur_peak:
                raise Abort(f'{name}: current peak {c:.0f} mA')
            if c > self.cur_sustain:
                self.high_since[i] = self.high_since[i] if self.high_since[i] is not None else t
                if t - self.high_since[i] > self.cur_sustain_s:
                    raise Abort(f'{name}: current > {self.cur_sustain} mA for {self.cur_sustain_s} s')
            else:
                self.high_since[i] = None


class HandIO:
    def __init__(self, joints, mapping_path, port='/dev/ttyACM0', baud=1_000_000, stop_margin=0):
        mp = json.loads(Path(mapping_path).read_text())
        m = {j['joint'].replace('right_', ''): j for j in mp['joints']}
        self.joints = list(joints)
        self.ids = [int(m[j]['servo_id']) for j in self.joints]
        self.slope = np.array([m[j]['rad_per_tick'] for j in self.joints], dtype=float)
        self.offset = np.array([m[j]['offset_rad'] for j in self.joints], dtype=float)
        ut = np.array([m[j]['usable_ticks'] for j in self.joints], dtype=float)
        self.lo_ticks, self.hi_ticks = ut.min(1).astype(int), ut.max(1).astype(int)
        # commands stay `stop_margin` ticks inside the usable range (usable = mechanical end stops when it comes from
        # the hand UI's saved travel), so a finger is never driven into its stop at full torque
        self.cmd_lo, self.cmd_hi = self.lo_ticks + int(stop_margin), self.hi_ticks - int(stop_margin)
        self.port, self.baud = port, baud
        self.bus = None
        self.all_ids = self.ids + [WRIST_ID]

    # ---------- connection ----------
    def open(self, transport=None):
        try:
            self.bus = SerialBus(self.port, self.baud, transport=transport)
        except Exception as ex:   # noqa: BLE001
            raise SystemExit(f'cannot open {self.port}: {ex}\n'
                             'The servo-studio service probably holds it: systemctl --user stop orcahand-servo-studio.service')
        return self

    def close(self):
        if self.bus is not None:
            self.bus.close(); self.bus = None

    # ---------- conversions ----------
    def ticks_to_rad(self, ticks):
        return self.slope * np.asarray(ticks, float) + self.offset

    def rad_to_ticks(self, rad):
        t = (np.asarray(rad, float) - self.offset) / self.slope
        return np.clip(np.round(t), self.cmd_lo, self.cmd_hi).astype(int)

    # ---------- reads ----------
    def _sync_read(self, ids, addr, size, wait=0.015):
        raw = packet(254, 0x82, bytes([addr, size]) + bytes(ids))
        ser = self.bus.serial
        if hasattr(ser, 'reset_input_buffer'):
            ser.reset_input_buffer()        # drop stale write acks so they cannot be mixed into this read
        self.bus._send(raw)
        dec, got = Decoder(), {}
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline and len(got) < len(ids):
            for f in dec.feed(ser.read(max(1, ser.in_waiting))):
                if f.raw != raw and f.servo_id in ids and len(f.data) == size:
                    got[f.servo_id] = (f.data, f.error)
        return got

    def read_state(self, include_wrist=True):
        """Positions (ticks, rad), voltage, temperature, current, fault bits of the 16 finger servos (+ wrist)."""
        ids = self.all_ids if include_wrist else self.ids
        got = self._sync_read(ids, ADDR_STATE, 15)
        n = len(self.ids)
        st = dict(ok=np.zeros(n, bool), ticks=np.zeros(n, int), volt=np.zeros(n), temp=np.zeros(n, int),
                  cur_ma=np.zeros(n), err=np.zeros(n, int), speed=np.zeros(n, int), load=np.zeros(n, int), wrist_ticks=None)
        for i, sid in enumerate(self.ids):
            if sid not in got:
                continue
            d, e = got[sid]
            if not 80 <= d[6] <= 140:         # implausible voltage byte = corrupted frame
                continue
            st['ok'][i] = True
            st['ticks'][i] = signed_magnitude(int.from_bytes(d[0:2], 'little'), 15)
            st['speed'][i] = signed_magnitude(int.from_bytes(d[2:4], 'little'), 15)
            st['load'][i] = signed_magnitude(int.from_bytes(d[4:6], 'little'), 10)
            st['volt'][i] = d[6] / 10; st['temp'][i] = d[7]; st['err'][i] = d[9] | e
            st['cur_ma'][i] = int.from_bytes(d[13:15], 'little') * 6.5
        if include_wrist and WRIST_ID in got:
            d, _ = got[WRIST_ID]
            st['wrist_ticks'] = signed_magnitude(int.from_bytes(d[0:2], 'little'), 15)
        st['rad'] = self.ticks_to_rad(st['ticks'])
        return st

    def read_registers(self, sid):
        """Torque enable, acceleration, goal, speed and torque-limit registers of one servo (read-only)."""
        d, _ = self.bus.read(sid, ADDR_TORQUE, 10)
        return dict(torque=d[0], acc=d[1], goal=signed_magnitude(int.from_bytes(d[2:4], 'little'), 15),
                    speed=int.from_bytes(d[6:8], 'little'), torque_limit=int.from_bytes(d[8:10], 'little'))

    # ---------- writes ----------
    def set_torque_limit(self, ids, tl):
        for sid in ids:
            self.bus.write(sid, ADDR_TL, struct.pack('<H', int(tl)), verify=True)

    def profile(self, sid, goal_ticks, speed, acc):
        """ACC, goal, time=0, speed in one write (as hand_explore.py)."""
        g = int(goal_ticks)
        enc = abs(g) | (0x8000 if g < 0 else 0)
        self.bus.write(sid, ADDR_ACC, bytes([int(acc)]) + struct.pack('<HHH', enc, 0, int(speed)), verify=False)
        time.sleep(.003)

    def torque_on(self, ids):
        for sid in ids:
            self.bus.write(sid, ADDR_TORQUE, b'\x01', verify=True)

    def off_all(self):
        for _ in range(3):
            self.bus.write(254, ADDR_TORQUE, b'\x00', verify=False)
            time.sleep(.004)

    def send_ticks(self, ticks):
        self.bus.sync_positions({sid: int(t) for sid, t in zip(self.ids, ticks)})

    def send_rad(self, rad):
        t = self.rad_to_ticks(rad)
        self.send_ticks(t)
        return t

    def restore_safe(self):
        """Torque off everywhere and put the torque-limit register back to 10 % (state the real2sim agent left)."""
        self.off_all()
        for sid in self.all_ids:
            try:
                self.bus.write(sid, ADDR_TL, struct.pack('<H', 100), verify=True)
            except Exception as ex:   # noqa: BLE001
                print(f'  restore torque limit failed on id {sid}: {ex}')

    # ---------- composite ----------
    def go_to(self, rad, guard, tl_move=300, speed=300, acc=20, timeout=4.0, tol_ticks=15):
        """Enable the finger servos where they are, then move slowly (300 ticks/s) to `rad` and wait."""
        st = self.read_state()
        if not st['ok'].all():
            missing = [self.joints[i] for i in np.nonzero(~st['ok'])[0]]
            raise Abort(f'no reply from {missing}')
        goal = self.rad_to_ticks(rad)
        self.set_torque_limit(self.ids, tl_move)
        for sid, p in zip(self.ids, st['ticks']):
            self.profile(sid, p, speed, acc)
        self.torque_on(self.ids)
        for sid, g in zip(self.ids, goal):
            self.profile(sid, g, speed, acc)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            st = self.read_state(include_wrist=False)
            guard.check(st, self.joints, time.monotonic() - t0)
            err = np.abs(st['ticks'] - goal)
            if st['ok'].all() and err.max() <= tol_ticks:
                return st, goal
            time.sleep(.02)
        return st, goal

    def arm_for_policy(self, goal_ticks, tl):
        """Switch to the configuration real2sim measured: torque limit `tl`, acc/speed registers 0 (= max)."""
        self.set_torque_limit(self.ids, tl)
        for sid, g in zip(self.ids, goal_ticks):
            self.profile(sid, g, 0, 0)
