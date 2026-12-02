"""Feetech STS/SMS serial-bus protocol (STS3215): little endian, one's-complement checksum, sign-magnitude feedback.

Register definitions cross-checked against ORCA Core's sms_sts.py and LeRobot's Feetech tables. This is an
independent implementation; no vendor SDK is needed. Tested on 17 STS3215 (firmware 3.10) at 1 Mbps.
"""

import struct
import time
from dataclasses import dataclass

import serial

# Feetech's multi-turn absolute position range; bit 15 carries the sign.
POSITION_MIN = -32766
POSITION_MAX = 32766


def hardware_position_range(config):
    if config["hardware_min"] == config["hardware_max"] == 0:
        return (POSITION_MIN, POSITION_MAX) if config.get("phase", 0) & 0x10 else (0, 4095)
    return max(0, config["hardware_min"]), min(4095, config["hardware_max"])


class BusError(RuntimeError):
    pass


class BusTimeout(BusError):
    pass


def packet(servo_id: int, instruction: int, parameters: bytes = b"") -> bytes:
    if not 0 <= servo_id <= 254 or len(parameters) > 244:
        raise ValueError("invalid servo id or packet too long")
    body = bytes([servo_id, len(parameters) + 2, instruction]) + parameters
    return b"\xff\xff" + body + bytes([(~sum(body)) & 255])


def signed_magnitude(value: int, bit: int) -> int:
    return -(value & ~(1 << bit)) if value & (1 << bit) else value


def encode_position(position: int) -> int:
    if type(position) is not int or not POSITION_MIN <= position <= POSITION_MAX:
        raise ValueError(f"position must be an integer in {POSITION_MIN}..{POSITION_MAX}")
    return abs(position) | (0x8000 if position < 0 else 0)


@dataclass
class Frame:
    servo_id: int
    error: int
    data: bytes
    raw: bytes


class Decoder:
    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes) -> list[Frame]:
        self.buffer.extend(data)
        frames = []
        while len(self.buffer) >= 4:
            start = self.buffer.find(b"\xff\xff")
            if start < 0:
                self.buffer[:] = self.buffer[-1:] if self.buffer[-1] == 255 else b""
                break
            del self.buffer[:start]
            if len(self.buffer) < 4:
                break
            length = self.buffer[3]
            if self.buffer[2] > 254 or length < 2 or length > 246:
                del self.buffer[0]
                continue
            total = length + 4
            if len(self.buffer) < total:
                break
            raw = bytes(self.buffer[:total])
            if sum(raw[2:]) & 255 != 255:
                del self.buffer[0]
                continue
            del self.buffer[:total]
            frames.append(Frame(raw[2], raw[4], raw[5:-1], raw))
        return frames


ERRORS = {1: "voltage", 2: "sensor", 4: "overheat", 8: "overcurrent", 16: "angle", 32: "overload"}


def error_labels(bits: int) -> list[str]:
    result = [label for mask, label in ERRORS.items() if bits & mask]
    if bits & ~63:
        result.append(f"unknown fault bits 0x{bits & ~63:02X}")
    return result


def decode_telemetry(data: bytes, error: int = 0) -> dict:
    """Decode a 31-byte read starting at register 40; current is unsigned raw."""
    if len(data) != 31:
        raise BusError("unexpected telemetry length")

    def word(offset):
        return int.from_bytes(data[offset : offset + 2], "little")

    position = signed_magnitude(word(16), 15)
    bits = error | data[25]
    return {
        "torque": data[0] == 1,
        "goal": signed_magnitude(word(2), 15),
        "position": position,
        "degrees": round(position * 360 / 4096, 2),
        "speed": signed_magnitude(word(18), 15),
        "load_percent": round(signed_magnitude(word(20), 10) / 10, 1),
        "voltage": data[22] / 10,
        "temperature": data[23],
        "moving": bool(data[26]),
        "current_raw": word(29),
        "current_ma": round(word(29) * 6.5, 1),
        "torque_limit_percent": word(8) / 10,
        "error_bits": bits,
        "faults": error_labels(bits),
    }


class SerialBus:
    def __init__(self, port: str, baudrate: int, timeout: float = 0.06, transport=None):
        self.timeout = timeout
        self.serial = transport or serial.Serial(
            port=port,
            baudrate=baudrate,
            bytesize=8,
            parity="N",
            stopbits=1,
            timeout=0.008,
            write_timeout=0.15,
            exclusive=True,
        )

    def _send(self, raw: bytes):
        self.serial.reset_input_buffer()
        if self.serial.write(raw) != len(raw):
            raise BusError("incomplete serial write")
        self.serial.flush()

    def read(self, servo_id: int, address: int, size: int) -> tuple[bytes, int]:
        if not 0 <= servo_id <= 253 or not 1 <= size <= 240 or not 0 <= address <= 255:
            raise ValueError("invalid read range")
        raw = packet(servo_id, 2, bytes([address, size]))
        self._send(raw)
        deadline = time.monotonic() + self.timeout
        decoder = Decoder()
        while time.monotonic() < deadline:
            for frame in decoder.feed(self.serial.read(max(1, self.serial.in_waiting))):
                # Bridges may echo TX; status replies also carry an error byte.
                if frame.raw == raw or frame.servo_id != servo_id or len(frame.data) != size:
                    continue
                return frame.data, frame.error
        raise BusTimeout(f"id {servo_id}: no reply (check power, baud rate, wiring or a duplicate id)")

    def write(self, servo_id: int, address: int, data: bytes, verify: bool = True):
        if not 0 <= servo_id <= 254 or not 0 <= address <= 255 or not data:
            raise ValueError("invalid write range")
        self._send(packet(servo_id, 3, bytes([address]) + data))
        # Do not depend on status-return level: verify ordinary writes with READ.
        if verify and servo_id != 254:
            time.sleep(0.008)
            actual, error = self.read(servo_id, address, len(data))
            if actual != data:
                raise BusError(f"id {servo_id}: register {address} did not read back what was written")
            if error and data != b"\x00":
                raise BusError(" / ".join(error_labels(error)))

    def config(self, servo_id: int) -> dict:
        data, error = self.read(servo_id, 0, 40)
        return {
            "model": int.from_bytes(data[3:5], "little"),
            "firmware": f"{data[0]}.{data[1]}",
            "mode": data[33],
            "hardware_min": int.from_bytes(data[9:11], "little"),
            "hardware_max": int.from_bytes(data[11:13], "little"),
            "phase": data[18],
            "angle_feedback_mode": (data[18] >> 4) & 1,
            "temperature_limit": data[13],
            "voltage_max": data[14] / 10,
            "voltage_min": data[15] / 10,
            "resolution_multiplier": data[30],
            "pid": {"p": data[21], "d": data[22], "i": data[23]},
            "error_bits": error,
        }

    def telemetry(self, servo_id: int) -> dict:
        data, error = self.read(servo_id, 40, 31)
        return decode_telemetry(data, error)

    def move(self, servo_id: int, position: int, speed: int, acceleration: int):
        encoded = encode_position(position)
        self.write(servo_id, 41, bytes([acceleration]) + struct.pack("<HHH", encoded, 0, speed))

    def sync_move(self, commands):
        """One STS SYNC_WRITE at ACC=41, seven bytes per ID. No broadcast ACK."""
        if not isinstance(commands, dict) or not 1 <= len(commands) <= 30:
            raise ValueError("sync_move needs 1..30 distinct servo ids")
        parameters = bytearray([41, 7])
        for sid, (position, speed, acceleration) in sorted(commands.items()):
            if type(sid) is not int or not 0 <= sid <= 253 or type(speed) is not int or not 1 <= speed <= 1000:
                raise ValueError("invalid id or speed in sync_move")
            if type(acceleration) is not int or not 1 <= acceleration <= 50:
                raise ValueError("invalid acceleration in sync_move")
            parameters.extend(bytes([sid, acceleration]) + struct.pack("<HHH", encode_position(position), 0, speed))
        self._send(packet(254, 0x83, bytes(parameters)))

    def off(self):
        # Broadcast writes have no acknowledgement. UI must say "sent", not "confirmed".
        self.write(254, 40, b"\x00", verify=False)

    def sync_positions(self, positions):
        """Stream only Goal Position; do not re-arm speed/acceleration profiles."""
        if not isinstance(positions, dict) or not 1 <= len(positions) <= 30:
            raise ValueError("sync_positions needs 1..30 distinct servo ids")
        parameters = bytearray([42, 2])
        for sid, position in sorted(positions.items()):
            if type(sid) is not int or not 0 <= sid <= 253:
                raise ValueError("invalid id in sync_positions")
            parameters.extend(bytes([sid]) + struct.pack("<H", encode_position(position)))
        self._send(packet(254, 0x83, bytes(parameters)))

    def sync_read(self, ids, address=56, size=15, wait=0.03):
        """One SYNC_READ (0x82) for several servos; returns {id: data} for the replies that arrived in time.

        17 servos x 15 bytes from register 56 (position .. current) run at ~345 Hz on a 1 Mbps bus.
        """
        raw = packet(254, 0x82, bytes([address, size]) + bytes(ids))
        self._send(raw)
        decoder, got = Decoder(), {}
        deadline = time.monotonic() + wait
        while time.monotonic() < deadline and len(got) < len(ids):
            for f in decoder.feed(self.serial.read(max(1, self.serial.in_waiting))):
                if f.raw != raw and f.servo_id in ids and len(f.data) == size:
                    got[f.servo_id] = (f.data, f.error)
        return got

    def change_id(self, old_id: int, new_id: int):
        """Write a new id to EEPROM. Only one servo may be on the bus: two servos with the same id answer together."""
        if not 0 <= old_id <= 253 or not 0 <= new_id <= 253 or new_id == old_id:
            raise ValueError("ids must differ and be in 0..253")
        self.write(old_id, 40, b"\x00")
        try:
            self.write(old_id, 55, b"\x00")                  # unlock EEPROM
            self.write(old_id, 5, bytes([new_id]), verify=False)
            time.sleep(0.03)
            if self.read(new_id, 5, 1)[0] != bytes([new_id]):
                raise BusError("new id did not read back")
        finally:
            for candidate in (new_id, old_id):                # relock whichever id answers
                try:
                    self.write(candidate, 55, b"\x01")
                    break
                except BusTimeout:
                    continue

    def close(self):
        self.serial.close()
