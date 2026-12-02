"""orca-servo: bench commands for a bus of Feetech STS3215 servos.

    orca-servo scan                    which ids answer, model, firmware, position, voltage, temperature
    orca-servo info 3                  configuration + live telemetry of one servo
    orca-servo monitor                 live table of all servos (sync read)
    orca-servo dump 3 > regs.json      raw registers 0..69
    orca-servo set-id 1 7              change an id (only that servo on the bus!)
    orca-servo off                     torque off on every servo (broadcast)
"""
import argparse
import json
import sys
import time

from .protocol import BusTimeout, SerialBus, decode_telemetry, error_labels, signed_magnitude


def ids_arg(text):
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part:
            out.append(int(part))
    return out


def open_bus(a):
    return SerialBus(a.port, a.baud, timeout=a.timeout)


def cmd_scan(a):
    bus = open_bus(a)
    found = 0
    print(f"{'id':>3} {'model':>5} {'fw':>5} {'pos':>6} {'volt':>5} {'temp':>4}  faults")
    for sid in ids_arg(a.ids):
        try:
            cfg = bus.config(sid)
            t = bus.telemetry(sid)
        except BusTimeout:
            continue
        found += 1
        print(f"{sid:3d} {cfg['model']:5d} {cfg['firmware']:>5} {t['position']:6d} {t['voltage']:5.1f} {t['temperature']:4d}  "
              f"{','.join(t['faults']) or '-'}")
    print(f"{found} servo(s) found")
    bus.close()


def cmd_info(a):
    bus = open_bus(a)
    print(json.dumps({"config": bus.config(a.id), "telemetry": bus.telemetry(a.id)}, indent=1))
    bus.close()


def cmd_monitor(a):
    bus = open_bus(a)
    ids = ids_arg(a.ids)
    try:
        while True:
            t0 = time.monotonic()
            got = bus.sync_read(ids, 56, 15)
            rows = []
            for sid in ids:
                if sid not in got:
                    rows.append(f"{sid:3d}      -")
                    continue
                d, err = got[sid]
                pos = signed_magnitude(int.from_bytes(d[0:2], "little"), 15)
                cur = int.from_bytes(d[13:15], "little") * 6.5
                rows.append(f"{sid:3d} {pos:6d} {cur:6.0f}mA {d[6] / 10:4.1f}V {d[7]:3d}C {','.join(error_labels(d[9] | err)) or ''}")
            sys.stdout.write("\x1b[H\x1b[2J" + "\n".join(rows) + f"\n{1 / max(time.monotonic() - t0, 1e-3):.0f} Hz  (Ctrl-C to quit)\n")
            sys.stdout.flush()
            time.sleep(max(0.0, 1 / a.rate - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        bus.close()


def cmd_dump(a):
    bus = open_bus(a)
    data, err = bus.read(a.id, 0, 70)
    print(json.dumps({"id": a.id, "registers": list(data), "error_bits": err,
                      "telemetry": decode_telemetry(data[40:71] if len(data) >= 71 else bus.read(a.id, 40, 31)[0])}, indent=1))
    bus.close()


def cmd_set_id(a):
    if not a.yes:
        ans = input(f"Only the servo with id {a.old} may be connected. Change it to {a.new}? [y/N] ")
        if ans.strip().lower() != "y":
            return
    bus = open_bus(a)
    bus.change_id(a.old, a.new)
    print(f"id {a.old} -> {a.new}; power-cycle and scan again to confirm it was saved")
    bus.close()


def cmd_off(a):
    bus = open_bus(a)
    for _ in range(3):
        bus.off()
        time.sleep(0.005)
    print("torque-off broadcast sent (broadcasts are not acknowledged)")
    bus.close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="orca-servo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=1_000_000)
    ap.add_argument("--timeout", type=float, default=0.03)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scan")
    p.add_argument("--ids", default="1-17")
    p.set_defaults(fn=cmd_scan)
    p = sub.add_parser("info")
    p.add_argument("id", type=int)
    p.set_defaults(fn=cmd_info)
    p = sub.add_parser("monitor")
    p.add_argument("--ids", default="1-17")
    p.add_argument("--rate", type=float, default=20)
    p.set_defaults(fn=cmd_monitor)
    p = sub.add_parser("dump")
    p.add_argument("id", type=int)
    p.set_defaults(fn=cmd_dump)
    p = sub.add_parser("set-id")
    p.add_argument("old", type=int)
    p.add_argument("new", type=int)
    p.add_argument("--yes", action="store_true")
    p.set_defaults(fn=cmd_set_id)
    p = sub.add_parser("off")
    p.set_defaults(fn=cmd_off)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
