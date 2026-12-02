**English** · [中文](README.zh-CN.md)

# Bench tools

## `sts3215`: servo bus driver and CLI

A small, dependency-free driver for Feetech STS/SMS serial-bus servos (only `pyserial`), written from the protocol
tables rather than wrapping the vendor SDK. It is what every other tool in this repository uses to talk to the hand.

- every ordinary write is verified by reading the register back (works with any status-return level);
- a stream decoder that survives noise, bad checksums, fragmented reads and adapters that echo TX;
- broadcast `SYNC_WRITE` for streaming goals and `SYNC_READ` for state: 17 positions at **345 Hz** on a 1 Mbps bus
  (59 Hz when reading the servos one by one);
- sign-magnitude positions for multi-turn mode, telemetry decoding (current in mA, load, fault bits);
- a guarded id change (EEPROM unlock, write, read back, relock whichever id answers).

```bash
pip install -e tools/sts3215
orca-servo scan                     # ids 1-17: model, firmware, position, voltage, temperature, faults
orca-servo monitor                  # live table from SYNC_READ
orca-servo info 3                   # configuration registers + telemetry of one servo
orca-servo set-id 1 7               # only that servo on the bus
orca-servo off                      # broadcast torque off
```

Tests run against an emulated servo (`tests/test_sts3215.py`), including published protocol vectors.

## `bench`: what the STS3215 really does in this hand

[`bench/actuator_bench.py`](bench/actuator_bench.py) drives one finger joint at a time through a staircase, a full
stroke (10 % <-> 90 % of travel) and sine sweeps, recording position, speed, current and voltage at about 1 kHz.
[`bench/analyze.py`](bench/analyze.py) turns the recordings into step and sine metrics and
[`bench/plot.py`](bench/plot.py) draws the figures below. The recordings of all 16 joints are in
[`bench/data/raw`](bench/data/raw) (3.8 MB), so the analysis can be re-run without the hand.

![Step response](../docs/media/actuator_step.png)

![Tracking bandwidth](../docs/media/actuator_bandwidth.png)

All 16 finger servos behave the same; the firmware, not the load, sets the limits (unloaded, 12 V, firmware 3.10):

| | |
|---|---|
| Dead time before visible motion | 80 ms (74-85 ms across joints) |
| Acceleration | capped at about 5000 ticks/s²; the acceleration register makes no difference |
| Peak speed on a full stroke | 1800-1900 ticks/s (abduction joints 1450-1600, shorter travel) |
| 80 % stroke, time to 90 % | 470-710 ms |
| Final position | 1-6 ticks short of the target, no overshoot |
| Sine ±60 ticks, amplitude kept | 0.96 at 1 Hz, 0.78 at 2 Hz, 0.30 at 3 Hz, 0.06 at 6 Hz |
| Sine ±150 ticks | 0.97 at 1 Hz, 0.24 at 2 Hz |
| Eight fingers moving together | same speed; supply sags from 12.3 to 11.9 V |

The amplitude loss grows with amplitude, so the servo is rate-limited rather than a linear filter. A model with a 45 ms
delay followed by the acceleration and speed limits reproduces it: the extra 35 ms of "dead time" is simply how long
it takes to cover the first 3 ticks at 5000 ticks/s². That model is what the cube policy is trained with
([`algorithms/cube_reorientation/orca_rl/servo.py`](../algorithms/cube_reorientation/orca_rl/servo.py)).

```bash
python bench/actuator_bench.py --ranges ../hardware/config/joint_ranges_example.json --out bench/data/raw_new
python bench/analyze.py bench/data/raw_new       # -> report.json, per_joint.csv
python bench/plot.py                             # figures from bench/data
```

## Camera recorder

[`hand_align/recorder.py`](../algorithms/real2sim_alignment/hand_align/recorder.py) streams several RealSense cameras
and saves JPEGs with both the host time and the camera's global timestamp, so photos can be matched to servo readings
afterwards. The alignment capture runs it as a child process.
