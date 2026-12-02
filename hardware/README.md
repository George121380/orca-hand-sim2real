**English** · [中文](README.zh-CN.md)

# Hardware

A right-hand ORCA Hand v1 rebuilt around 17 Feetech STS3215 serial-bus servos. The fingers, palm and carpals are the
original ORCA parts; the actuator side is new: a servo housing for the STS3215, a modified tower, and a ratchet
tensioner on every tendon pair.

![Printed parts](../docs/media/hardware_parts.jpg)

| | |
|---|---|
| Degrees of freedom | 17 (16 finger joints + wrist), tendon driven |
| Actuators | 17 x Feetech STS3215, 12 V, one half-duplex bus at 1 Mbps |
| Cost of bought parts | about CNY 2,230 (servos are 80 % of it); printed parts not included |
| Tendons | braided PE line #6 in PTFE sheaths |

## What is in this folder

| Path | Content |
|---|---|
| [`bom.csv`](bom.csv) | bill of materials (20 lines) |
| [`stl/`](stl) | the 9 printed parts specific to this build; the quantity is in the file name (`_x16` = print 16) |
| [`servo_map.csv`](servo_map.csv) | servo ID -> MuJoCo joint -> tendon pair, saved travel and measured degrees per tick |
| [`config/`](config) | register snapshot of all 17 servos and an example of saved joint travel |

The finger, palm, carpal/wrist and mold files are not copied here. Get them from the
[ORCA Hand project](https://www.orcahand.com) (CC BY-NC-SA 4.0), together with their tendon routing guide.

## Printed parts

| File | Qty | Part |
|---|---:|---|
| `servo_housing_x2.stl` | 2 | holds the 17 servos |
| `tower_top_x1.stl` | 1 | tower body with enlarged tendon holes (mesh decimated from the 1.1 M-triangle CAD export; max deviation 0.025 mm) |
| `tower_motor_gear_x1.stl` | 1 | tower drive gear |
| `tower_motor_clip_x1.stl` | 1 | tower servo clip |
| `tower_motor_adapter_x1.stl` | 1 | tower servo adapter |
| `bearing_cap_mk3_x2.stl` | 2 | bearing cap |
| `ratchet_gear_x16.stl` | 16 | tensioner gear |
| `ratchet_connector_x16.stl` | 16 | tensioner hub |
| `ratchet_cover_x16.stl` | 16 | tensioner cover |

Load-bearing parts (housing, ratchets, tower) need dimensional accuracy more than looks. Tendon and sheath holes come
out undersized on most printers: test-fit a PTFE tube in every hole before assembly and ream where needed.

## Servo IDs and tendons

Every servo pulls one tendon pair: one end is wound on the ratchet, the other on the servo horn. The full table with
directions and the saved travel of this build is [`servo_map.csv`](servo_map.csv).

| ID | Joint | ID | Joint | ID | Joint |
|---:|---|---:|---|---:|---|
| 1 | index PIP | 7 | pinky MCP | 13 | thumb MCP |
| 2 | index MCP | 8 | middle PIP | 14 | thumb abduction |
| 3 | index abduction | 9 | middle MCP | 15 | thumb DIP |
| 4 | middle abduction | 10 | ring MCP | 16 | thumb PIP |
| 5 | pinky abduction | 11 | ring PIP | 17 | wrist |
| 6 | pinky PIP | 12 | ring abduction | | |

## Build order

1. Order servos, driver board, supply, line, bearings, pins and screws; print the parts at the same time.
2. Clean the prints, test-fit every bearing and pin, ream tendon holes.
3. Set the servo IDs **one servo at a time** (two new servos on the bus share ID 1), label each servo and its cable.
4. Assemble fingers, palm and wrist; check every joint moves freely before any tendon goes in.
5. Mount the servos in the housings, plan the cable run before fixing them, then fit the tower and the 16 ratchets.
6. Route the PTFE sheaths first, then the line; leave 10-20 cm spare on every tendon.
7. Pre-tension each pair only until it stops sagging; check with small moves at a low torque limit.
8. Test in four rounds: servos unloaded, one tendon pair, one finger, whole hand.

Then record the travel of every joint and run the camera calibration in
[`algorithms/real2sim_alignment`](../algorithms/real2sim_alignment) to get the ticks -> joint-angle map.

## Lessons from this build

- **Undersized holes.** Sheaths would not pass and the line rubbed. Ream before assembly and deburr.
- **Tower servo mounting is fiddly.** Dry-fit the housing without tendons and plan the cable direction first.
- **Coarse ratchet steps.** One tooth is often too loose and the next too tight; fine-tune with the knot position
  and the horn angle. A finer ratchet is the obvious next revision.
- **Tight cable space.** Group the servo cables by ID and keep them clear of the ratchets.
- **Tendons stretch.** Under load a finger can be pushed back while its encoder still reads "in position". This is
  the main gap between simulation and the real hand found so far.
- **Re-seating a horn shifts the joint by whole spline teeth** (164 ticks per tooth on the STS3215). After any
  re-assembly, re-record the travel and redo the calibration.

Measured actuator behaviour (dead time, speed and acceleration limits, tracking bandwidth) is in
[`tools/bench`](../tools/bench).

## License

The files in this folder are a derivative of the ORCA Hand design and are released under
[CC BY-NC-SA 4.0](LICENSE). The code elsewhere in this repository is MIT.
