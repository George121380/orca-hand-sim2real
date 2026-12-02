import struct

import pytest

from sts3215.protocol import (
    BusError,
    BusTimeout,
    Decoder,
    SerialBus,
    decode_telemetry,
    encode_position,
    packet,
)


def test_packets_match_published_protocol_vectors():
    assert packet(1, 1).hex(" ") == "ff ff 01 02 01 fb"
    assert packet(1, 2, bytes([56, 2])).hex(" ") == "ff ff 01 04 02 38 02 be"
    assert packet(254, 3, bytes([40, 0])).hex(" ") == "ff ff fe 04 03 28 00 d2"
    params = bytes([41, 50]) + struct.pack("<HHH", 1000, 0, 1000)
    assert packet(1, 3, params).hex(" ") == "ff ff 01 0a 03 29 32 e8 03 00 00 e8 03 c0"


def test_decoder_recovers_from_noise_bad_checksum_and_fragmentation():
    correct = packet(1, 0, b"\x18\x05")
    damaged = correct[:-1] + b"\x00"
    decoder = Decoder()
    assert decoder.feed(b"noise" + damaged + correct[:3]) == []
    frames = decoder.feed(correct[3:6]) + decoder.feed(correct[6:])
    assert len(frames) == 1
    assert frames[0].servo_id == 1
    assert frames[0].data == b"\x18\x05"


def test_signed_feedback_voltage_current_and_fault_bits():
    raw = bytearray(31)
    raw[0] = 1
    raw[2:4] = struct.pack("<H", 2048)
    raw[8:10] = struct.pack("<H", 100)
    raw[16:18] = struct.pack("<H", 2048)
    raw[18:20] = struct.pack("<H", 0x8000 | 200)
    raw[20:22] = struct.pack("<H", 0x400 | 250)
    raw[22:24] = bytes([120, 33])
    raw[25] = 32
    raw[26] = 1
    raw[29:31] = struct.pack("<H", 20)
    telemetry = decode_telemetry(bytes(raw), error=4)
    assert telemetry["position"] == 2048
    assert telemetry["degrees"] == 180
    assert telemetry["speed"] == -200
    assert telemetry["load_percent"] == -25
    assert telemetry["current_ma"] == 130
    assert telemetry["voltage"] == 12
    assert telemetry["torque_limit_percent"] == 10
    assert telemetry["faults"] == ["overheat", "overload"]


class FakeSerial:
    """Device emulator including TX echo and optional write acknowledgements."""

    def __init__(self, ack=True, discard_writes=False):
        self.rx = bytearray()
        self.memory = bytearray(256)
        self.memory[56:58] = bytes([0x18, 0x05])
        self.ack = ack
        self.discard_writes = discard_writes
        self.error = 0

    @property
    def in_waiting(self):
        return len(self.rx)

    def reset_input_buffer(self):
        self.rx.clear()

    def write(self, raw):
        servo_id, instruction = raw[2], raw[4]
        self.rx.extend(raw)
        if servo_id == 254:
            return len(raw)
        if instruction == 2:
            address, size = raw[5:7]
            self.rx.extend(packet(servo_id, self.error, bytes(self.memory[address : address + size])))
        elif instruction == 3:
            address, data = raw[5], raw[6:-1]
            if not self.discard_writes:
                self.memory[address : address + len(data)] = data
            if self.ack:
                self.rx.extend(packet(servo_id, self.error))
        return len(raw)

    def read(self, count):
        # Fragment every response so parsing is independent of serial chunk boundaries.
        result = bytes(self.rx[: min(count, 3)])
        del self.rx[: len(result)]
        return result

    def flush(self):
        pass

    def close(self):
        pass


@pytest.mark.parametrize("ack", [True, False])
def test_readback_verified_writes_work_with_either_status_return_level(ack):
    device = FakeSerial(ack=ack)
    bus = SerialBus("fake", 1000000, transport=device)
    assert bus.read(1, 56, 2)[0] == bytes([0x18, 0x05])
    bus.write(1, 40, b"\x01")
    assert device.memory[40] == 1
    bus.off()  # No reply is expected for a broadcast write.


def test_rejected_write_is_not_reported_as_success():
    bus = SerialBus("fake", 1000000, transport=FakeSerial(discard_writes=True))
    with pytest.raises(BusError, match="read back"):
        bus.write(1, 40, b"\x01")


def test_read_preserves_device_fault_instead_of_treating_it_as_transport_failure():
    device = FakeSerial()
    device.error = 4
    bus = SerialBus("fake", 1000000, transport=device)
    data, error = bus.read(1, 56, 2)
    assert len(data) == 2 and error == 4


def test_missing_device_times_out():
    device = FakeSerial()
    device.read = lambda count: b""
    bus = SerialBus("fake", 1000000, timeout=0.001, transport=device)
    with pytest.raises(BusTimeout):
        bus.read(1, 56, 2)


@pytest.mark.parametrize("phase,feedback_mode", [(0, 0), (8, 0), (16, 1), (48, 1)])
def test_phase_feedback_mode_is_read_instead_of_inferred_from_limits(phase, feedback_mode):
    device = FakeSerial()
    device.memory[18] = phase
    config = SerialBus("fake", 1000000, transport=device).config(1)
    assert config["phase"] == phase
    assert config["angle_feedback_mode"] == feedback_mode


@pytest.mark.parametrize("position, encoded", [(0, 0), (-1, 0x8001), (-500, 0x81F4), (-32766, 0xFFFE), (32766, 0x7FFE)])
def test_signed_position_command_matches_feetech_sign_magnitude(position, encoded):
    device = FakeSerial()
    bus = SerialBus("fake", 1000000, transport=device)
    bus.move(1, position, 200, 5)
    assert encode_position(position) == encoded
    assert device.memory[42:44] == struct.pack("<H", encoded)
    assert bus.telemetry(1)["goal"] == position


@pytest.mark.parametrize("position", [-32767, 32767, True, 1.5])
def test_unrepresentable_or_invalid_position_is_rejected_before_bus_write(position):
    device = FakeSerial()
    bus = SerialBus("fake", 1000000, transport=device)
    before = bytes(device.memory)
    with pytest.raises(ValueError, match="position must be"):
        bus.move(1, position, 200, 5)
    assert bytes(device.memory) == before


def test_position_stream_writes_only_goal_position_and_preserves_signed_ticks():
    bus=SerialBus('fake',1000000,transport=FakeSerial());sent=[]
    bus._send=sent.append
    bus.sync_positions({7:4300,15:-900})
    expected=bytes([42,2,7])+struct.pack('<H',4300)+bytes([15])+struct.pack('<H',0x8000|900)
    assert sent==[packet(254,0x83,expected)]


@pytest.mark.parametrize('values',[{1:0,2:40000},{True:30},{254:30},{}])
def test_position_stream_validates_entire_packet_before_writing(values):
    bus=SerialBus('fake',1000000,transport=FakeSerial());sent=[];bus._send=sent.append
    with pytest.raises(ValueError):
        bus.sync_positions(values)
    assert not sent


def test_change_id_unlocks_writes_verifies_and_relocks():
    fake = FakeSerial()
    fake.memory[5] = 1
    bus = SerialBus("unused", 1_000_000, transport=fake)
    bus.change_id(1, 7)
    assert fake.memory[5] == 7
    assert fake.memory[55] == 1          # EEPROM locked again
    assert fake.memory[40] == 0          # torque off during the change


def test_change_id_rejects_same_or_out_of_range_ids():
    bus = SerialBus("unused", 1_000_000, transport=FakeSerial())
    for old, new in ((3, 3), (1, 254), (-1, 2)):
        with pytest.raises(ValueError):
            bus.change_id(old, new)
