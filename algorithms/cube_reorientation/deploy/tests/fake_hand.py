"""Fake Feetech STS bus (17 servos) and fake cube tracker for dry-running run.py without hardware.

The transport speaks the same byte protocol SerialBus uses (READ, WRITE, SYNC_READ 0x82, SYNC_WRITE 0x83),
keeps a register file per servo and moves each enabled servo toward its goal at a limited speed.
"""
import struct
import time

import numpy as np


def status(sid, err, data=b''):
    body = bytes([sid, len(data) + 2, err]) + data
    return b'\xff\xff' + body + bytes([(~sum(body)) & 255])


def enc(p):
    return abs(int(p)) | (0x8000 if p < 0 else 0)


def dec(v):
    return -(v & 0x7fff) if v & 0x8000 else v


class FakeServo:
    def __init__(self, sid, pos):
        self.sid, self.r = sid, bytearray(128)
        self.pos = float(pos)
        self.r[48:50] = struct.pack('<H', 100)
        self.r[42:44] = struct.pack('<H', enc(pos))
        self.r[62], self.r[63] = 122, 35
        self.t = time.monotonic()

    def update(self, fault=None):
        now = time.monotonic(); dt = now - self.t; self.t = now
        goal = dec(int.from_bytes(self.r[42:44], 'little'))
        err = goal - self.pos
        if self.r[40]:
            spd = int.from_bytes(self.r[46:48], 'little') or 1900
            self.pos += float(np.clip(err, -spd * dt, spd * dt))
        p = int(round(self.pos))
        self.r[56:58] = struct.pack('<H', enc(p))
        cur = (60 + 2.0 * min(abs(err), 400)) if self.r[40] else 0
        self.r[69:71] = struct.pack('<H', int(cur / 6.5))
        if fault:
            fault(self)


class FakeTransport:
    """Duck-types the pyserial object SerialBus needs."""

    def __init__(self, start_ticks: dict, fault=None):
        self.servos = {sid: FakeServo(sid, p) for sid, p in start_ticks.items()}
        self.out = bytearray()
        self.fault = fault
        self.log = dict(sync_writes=0, writes=[], torque_on_ever=False)

    @property
    def in_waiting(self):
        return len(self.out)

    def reset_input_buffer(self):
        self.out.clear()

    def flush(self):
        pass

    def close(self):
        pass

    def read(self, n=1):
        for s in self.servos.values():
            s.update(self.fault)
        b = bytes(self.out[:n]); del self.out[:n]
        return b

    def write(self, raw):
        assert raw[:2] == b'\xff\xff' and (~sum(raw[2:-1])) & 255 == raw[-1], 'bad checksum'
        sid, ln, ins, prm = raw[2], raw[3], raw[4], raw[5:-1]
        assert len(prm) == ln - 2
        for s in self.servos.values():
            s.update(self.fault)
        if ins == 2:          # READ
            a, n = prm[0], prm[1]
            if sid in self.servos:
                self.out += status(sid, self.servos[sid].r[65], bytes(self.servos[sid].r[a:a + n]))
        elif ins == 3:        # WRITE
            a, data = prm[0], prm[1:]
            targets = self.servos.values() if sid == 254 else [self.servos[sid]] if sid in self.servos else []
            for s in targets:
                s.r[a:a + len(data)] = data
                if a == 40 and data[0]:
                    self.log['torque_on_ever'] = True
            self.log['writes'].append((sid, a, bytes(data)))
        elif ins == 0x82:     # SYNC READ
            a, n, ids = prm[0], prm[1], prm[2:]
            for i in ids:
                if i in self.servos:
                    self.out += status(i, self.servos[i].r[65], bytes(self.servos[i].r[a:a + n]))
        elif ins == 0x83:     # SYNC WRITE
            a, n = prm[0], prm[1]
            body = prm[2:]
            for k in range(0, len(body), n + 1):
                i, data = body[k], body[k + 1:k + 1 + n]
                if i in self.servos:
                    self.servos[i].r[a:a + n] = data
            self.log['sync_writes'] += 1
        return len(raw)


class FakeTracker:
    """Static cube at a given pose, fresh poses at `hz` with small noise."""

    def __init__(self, pos, quat, hz=30, noise=(0.0005, 0.005)):
        self.pos, self.quat, self.hz, self.noise = np.array(pos), np.array(quat), hz, noise
        self.t0 = None

    def start(self):
        self.t0 = time.monotonic()

    def stop(self):
        pass

    def latest(self):
        seq = int((time.monotonic() - self.t0) * self.hz)
        rng = np.random.default_rng(seq)
        q = self.quat + rng.normal(0, self.noise[1], 4); q /= np.linalg.norm(q)
        return dict(seq=seq, t_capture=time.monotonic(), pos=self.pos + rng.normal(0, self.noise[0], 3), quat=q, ntags=2,
                    cams={}, disagree_mm=None, disagree_deg=None)
