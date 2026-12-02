"""Step and sine metrics from actuator_bench.py recordings.

    python analyze.py data/raw            -> data/report.json + data/per_joint.csv

Each recording holds, per joint, segments of rows (wall_s, t_s, target, position, speed, current_mA, volt) sampled as
fast as the bus allows (~1 kHz with single-servo reads): a staircase, a full stroke (10 % <-> 90 % of travel) and
sine sweeps at +-60 ticks (1, 2, 3, 4, 6 Hz) and +-150 ticks (1, 2 Hz).
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np


def load(path):
    """-> dict(sid, joint, range, segments {name: (n, 7) array})."""
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        return dict(meta, segments={k[4:]: z[k] for k in z.files if k.startswith("seg_")})
    r = json.load(open(path))
    segs = {k: np.array([[x[0], x[1], np.nan if x[2] is None else x[2], *x[3:7]] for x in v], float) for k, v in r["segments"].items()}
    return dict(sid=r["sid"], joint=r["joint"], range=r["range"], segments=segs)


def steps_metrics(a):
    """Split at target changes; per step: dead time, rise, t90, settle, final error, peak speed, peak current."""
    out = []
    t, tgt, pos = a[:, 1], a[:, 2], a[:, 3]
    ch = [0] + [i for i in range(1, len(a)) if tgt[i] != tgt[i - 1]] + [len(a)]
    for k in range(1, len(ch) - 1):
        i0, i1 = ch[k], ch[k + 1]
        start, target = pos[i0 - 1], tgt[i0]
        A = target - start
        if abs(A) < 10:
            continue
        s = np.sign(A)
        prog = (pos[i0:i1] - start) * s
        tt = t[i0:i1] - t[i0]

        def first(cond):
            idx = np.nonzero(cond)[0]
            return float(tt[idx[0]]) if len(idx) else None
        dead, t10, t90 = first(prog > 3), first(prog >= 0.1 * abs(A)), first(prog >= 0.9 * abs(A))
        err = np.abs(pos[i0:i1] - target)
        bad = np.nonzero(err > 4)[0]
        settle = float(tt[bad[-1] + 1]) if len(bad) and bad[-1] + 1 < len(tt) else (0.0 if not len(bad) else None)
        v, j = [], i0
        for i in range(i0, i1):                       # speed over 10 ms windows
            while j < i1 - 1 and t[j] - t[i] < 0.010:
                j += 1
            if t[j] - t[i] >= 0.009:
                v.append((pos[j] - pos[i]) * s / (t[j] - t[i]))
        tail = pos[i0:i1][tt > tt[-1] - 0.15]
        out.append({"amp": float(A), "dead_ms": None if dead is None else round(dead * 1e3, 1),
                    "t90_ms": None if t90 is None else round(t90 * 1e3, 1),
                    "rise_ms": None if (t10 is None or t90 is None) else round((t90 - t10) * 1e3, 1),
                    "settle_ms": None if settle is None else round(settle * 1e3, 1),
                    "final_err": round(float(np.mean(tail) - target), 1), "overshoot": round(float(prog.max() - abs(A)), 1),
                    "vpeak": round(float(max(v)) if v else 0.0, 0), "imax": float(a[i0:i1, 5].max()),
                    "vmin_volt": float(a[i0:i1, 6].min())})
    return out


def sine_fit(a, f):
    """Least-squares sinusoid at f for command and response -> gain, lag (ms)."""
    t, tgt, pos = a[:, 1], a[:, 2], a[:, 3]
    m = t > 0.5                                       # skip the start transient
    w = 2 * math.pi * f
    X = np.column_stack([np.sin(w * t[m]), np.cos(w * t[m]), np.ones(m.sum())])
    cp = np.linalg.lstsq(X, tgt[m], rcond=None)[0]
    pp = np.linalg.lstsq(X, pos[m], rcond=None)[0]
    ca, ph_c = math.hypot(cp[0], cp[1]), math.atan2(cp[1], cp[0])
    pa, ph_p = math.hypot(pp[0], pp[1]), math.atan2(pp[1], pp[0])
    lag = ((ph_c - ph_p) % (2 * math.pi)) / w         # response lags the command: phase in [0, 2 pi)
    resid = pos[m] - X @ pp
    return {"cmd_amp": round(ca, 1), "gain": round(pa / ca, 3), "lag_ms": round(lag * 1e3, 1),
            "resid_rms": round(float(np.sqrt(np.mean(resid ** 2))), 1), "imax": float(a[m, 5].max())}


def analyze(raw_dir):
    report = {}
    for p in sorted(Path(raw_dir).glob("joint_*.np*")) or sorted(Path(raw_dir).glob("joint_*.json")):
        r = load(p)
        segs = r["segments"]
        out = {"joint": r["joint"], "range": r["range"]}
        for name in ("stroke", "stairs"):
            if name in segs:
                out[name] = steps_metrics(segs[name])
        out["sine"] = {k: sine_fit(v, int(k.split("_f")[1])) for k, v in segs.items() if k.startswith("sine") and not k.endswith("settle")}
        report[r["sid"]] = out
    return report


def table(report):
    rows = []
    for sid, r in sorted(report.items()):
        big = [s for s in r.get("stroke", []) if abs(s["amp"]) > 0.6 * (r["range"][1] - r["range"][0])]
        sine = r["sine"]
        row = {"servo_id": sid, "joint": r["joint"],
               "dead_ms": round(float(np.median([s["dead_ms"] for s in r.get("stroke", []) if s["dead_ms"]])), 1),
               "t90_full_stroke_ms": round(float(np.median([s["t90_ms"] for s in big if s["t90_ms"]])), 0) if big else None,
               "peak_speed_ticks_s": round(float(np.median([s["vpeak"] for s in big])), 0) if big else None,
               "final_error_ticks_max": max(abs(s["final_err"]) for s in r.get("stroke", []))}
        for k in sorted(sine, key=lambda x: (int(x.split("_a")[1].split("_")[0]), int(x.split("_f")[1]))):
            row[f"{k}_gain"] = sine[k]["gain"]
            row[f"{k}_lag_ms"] = sine[k]["lag_ms"]
        rows.append(row)
    return rows


if __name__ == "__main__":
    raw = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "data/raw")
    rep = analyze(raw)
    json.dump(rep, open(raw.parent / "report.json", "w"), indent=1)
    rows = table(rep)
    with open(raw.parent / "per_joint.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r["servo_id"], r["joint"], r["dead_ms"], r["t90_full_stroke_ms"], r["peak_speed_ticks_s"],
              r.get("sine_a60_f1_gain"), r.get("sine_a60_f2_gain"), r.get("sine_a60_f3_gain"))
