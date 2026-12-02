"""Turn the solver state into the published files.

result/final_mapping.json       per joint: rad_per_tick, offset_rad, usable_ticks, confidence and diagnostics
result/final_registration.json  T_cam_palm per view (palm = MuJoCo body right_palm), intrinsics, wrist-tag corners
result/summary.json             outline / fingertip errors (px) overall, per view, neutral, held-out random, per joint
result/compare_prior.json       change against the prior mapping, and how well the prior mapping alone still fits
result/report.txt               the same in a few readable lines
"""
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from . import config as C
from .linmap import usable_ticks
from .solver import summarize


def export(run, D, prior=None, xml=C.MODEL_XML):
    out = run.result_dir
    out.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(str(xml))
    a, b, tref = D["a"], D["b"], D["tref"]
    exc, free = D["EXC"], D["free"]
    con2 = {o["hi"]: o for o in D["con2"]}
    (a5, b5), (a6, b6) = (D["per_view"][v.key] for v in C.VIEWS)
    pm = prior["mapping"] if prior else None
    final = {"created": time.strftime("%Y-%m-%d %H:%M"), "run": run.root.name,
             "model": "qpos_rad = rad_per_tick * ticks + offset_rad (official ORCA v1 MuJoCo model; valid inside usable_ticks)",
             "method": "two-camera full-resolution silhouette bundle adjustment (hand_align)",
             "prior": Path(prior["source"]).name if prior else None, "joints": []}
    for k, j in enumerate(C.JOINTS16):
        sid = k + 1
        r = run.jr[sid]
        lo, hi = m.jnt_range[m.joint(j).id]
        bb, cc = float(b[k]), float(a[k] - b[k] * tref[k])
        lo_t, hi_t = sorted([r["minimum_ticks"], r["maximum_ticks"]])
        levels = [(hi_, h) for hi_, h in enumerate(run.holds) if isinstance(h["tag"], dict) and h["tag"].get("sid") == sid
                  and "frac" in h["tag"]]
        used, skipped, dev = 0, [], []
        for hi_, h in levels:
            ok, why = run.level_ok(h)
            o = con2.get(hi_)
            if hi_ in exc:
                why = why + ["model_finger_contact" if o and o["dist_mm"] < C.CONTACT_MM else "beyond_mujoco_range"]
                ok = False
            if ok:
                used += 1
                if hi_ in free:
                    dev.append(math.degrees(free[hi_]["q"][k] - free[hi_]["q_map"][k]))
            else:
                skipped.append(dict(ticks=round(h["pos"][str(sid)]), dir=h["tag"]["dir"], why=sorted(set(why)),
                                    model_finger_distance_mm=round(o["dist_mm"], 2) if o else None,
                                    mapped_deg=round(o["q_deg"], 1) if o else None,
                                    image_free_fit_deg=round(math.degrees(free[hi_]["q"][k]), 1) if hi_ in free else None))
        tt = np.linspace(lo_t, hi_t, 20) - tref[k]
        dmax = float(np.max(np.abs(np.degrees((a5[k] + b5[k] * tt) - (a6[k] + b6[k] * tt)))))
        doff = abs(math.degrees(a5[k] - a6[k]))
        dslope = abs(b5[k] - b6[k]) / abs(bb) * 100
        sr = sorted([math.degrees(bb * lo_t + cc), math.degrees(bb * hi_t + cc)])
        e = dict(servo_id=sid, joint=j, status="measured" if dmax <= C.LOW_CONFIDENCE_DEG else "measured_low_confidence",
                 rad_per_tick=bb, deg_per_tick=math.degrees(bb), offset_rad=cc,
                 saved_neutral_ticks=r["neutral_ticks"], deg_at_saved_neutral=math.degrees(a[k]),
                 saved_range_ticks=[lo_t, hi_t], saved_range_deg_by_mapping=[round(x, 1) for x in sr],
                 mujoco_range_deg=[math.degrees(lo), math.degrees(hi)],
                 real_exceeds_mujoco_by_deg=[round(max(0.0, math.degrees(lo) - sr[0]), 1), round(max(0.0, sr[1] - math.degrees(hi)), 1)],
                 usable_ticks=usable_ticks(bb, cc, (lo_t, hi_t), (lo, hi)), levels_used=used, levels_total=len(levels),
                 excluded_levels=skipped,
                 per_level_free_vs_line_median_abs_deg=round(float(np.median(np.abs(dev))), 2) if dev else None,
                 per_level_free_vs_line_max_abs_deg=round(float(np.max(np.abs(dev))), 2) if dev else None,
                 cam5_only_vs_cam6_only=dict(deg_per_tick=[round(math.degrees(b5[k]), 4), round(math.degrees(b6[k]), 4)],
                                             deg_at_saved_neutral=[round(math.degrees(a5[k]), 1), round(math.degrees(a6[k]), 1)],
                                             max_angle_diff_over_saved_range_deg=round(dmax, 1)),
                 hysteresis_down_minus_up_deg=round(math.degrees(D["hyst"][k]), 2),
                 suggested_randomization=dict(offset_deg=round(max(1.5, doff), 1), scale_pct=round(max(2.0, dslope), 1)))
        if pm:
            p = pm[j]
            e["prior"] = dict(deg_per_tick=p["deg_per_tick"] if "deg_per_tick" in p else math.degrees(p["rad_per_tick"]),
                              offset_rad=p["offset_rad"])
        final["joints"].append(e)
    json.dump(final, open(out / "final_mapping.json", "w"), indent=1)
    xm, lay = D["xm"], D["lay"]
    tags_path = run.fit_dir / "tag_corners.json"
    reg = {"T_cam_palm": {v.key: np.asarray(D["Ts"][s]).tolist() for s, v in enumerate(C.VIEWS)},
           "neutral_fit_rad": {j: float(a[k]) for k, j in enumerate(C.JOINTS16)},
           "boundary_bias_px": {v.key: float(xm[lay.beta - 24 + s]) for s, v in enumerate(C.VIEWS)},
           "cameras": {v.key: v.serial for v in C.VIEWS}, "intrinsics": run.intrinsics,
           "tag_corners": json.load(open(tags_path)) if tags_path.exists() else {},
           "palm": "MuJoCo body right_palm of the official ORCA v1 model", "created": final["created"]}
    json.dump(reg, open(out / "final_registration.json", "w"), indent=1)
    S = summarize(run, D)
    json.dump(S, open(out / "summary.json", "w"), indent=1)
    lines = [f"run {run.root.name}",
             f"fitted levels ({S['levels']['n']} photos): outline {S['levels']['outline'][0]} / {S['levels']['outline'][1]} px, "
             f"fingertip {S['levels']['tip'][0]} / {S['levels']['tip'][1]} px (median / p90)",
             f"held-out random poses ({S['random']['poses']}): outline {S['random']['outline'][0]} px, fingertip {S['random']['tip'][0]} px",
             f"neutral: outline {S['neutral']['outline'][0]} px, fingertip {S['neutral']['tip'][0]} px"]
    if prior and D.get("prior"):
        Sp = summarize(run, D, D["prior"]["met"])
        cmp = {"prior": Path(prior["source"]).name, "prior_map_fixed_cameras_refit": {k: Sp[k] for k in ("levels", "random", "neutral")},
               "joints": {}}
        for e in final["joints"]:
            p = pm[e["joint"]]
            t = np.linspace(*e["saved_range_ticks"], 50)
            d = np.degrees((e["rad_per_tick"] * t + e["offset_rad"]) - (p["rad_per_tick"] * t + p["offset_rad"]))
            cmp["joints"][e["joint"].replace("right_", "")] = dict(
                max_abs_diff_deg=round(float(np.abs(d).max()), 2),
                neutral_diff_deg=round(float(np.degrees((e["rad_per_tick"] - p["rad_per_tick"]) * e["saved_neutral_ticks"]
                                                        + e["offset_rad"] - p["offset_rad"])), 2),
                slope_change_pct=round((e["rad_per_tick"] / p["rad_per_tick"] - 1) * 100, 1))
        json.dump(cmp, open(out / "compare_prior.json", "w"), indent=1)
        big = sorted(((k, v["max_abs_diff_deg"]) for k, v in cmp["joints"].items() if v["max_abs_diff_deg"] >= 2.5), key=lambda x: -x[1])
        lines += [f"prior mapping kept fixed, cameras refit: outline {Sp['levels']['outline'][0]} px, fingertip {Sp['levels']['tip'][0]} / "
                  f"{Sp['levels']['tip'][1]} px  -> " + ("the hand changed: re-use the new mapping" if Sp['levels']['tip'][0] >
                                                          S['levels']['tip'][0] + 0.5 else "the prior mapping still holds"),
                  "joints that moved >= 2.5 deg vs the prior: " + (", ".join(f"{k} {d:.1f}" for k, d in big) or "none")]
    lines.append("")
    lines.append(f"{'joint':14s} {'deg/tick':>9s} {'@neutral':>9s} {'c5/c6 diff':>10s} {'free-vs-line':>12s} {'hyst':>6s}  status")
    for e in final["joints"]:
        lines.append(f"{e['joint'].replace('right_', ''):14s} {e['deg_per_tick']:+9.4f} {e['deg_at_saved_neutral']:+9.1f} "
                     f"{e['cam5_only_vs_cam6_only']['max_angle_diff_over_saved_range_deg']:10.1f} "
                     f"{e['per_level_free_vs_line_median_abs_deg'] if e['per_level_free_vs_line_median_abs_deg'] is not None else float('nan'):12.2f} "
                     f"{e['hysteresis_down_minus_up_deg']:+6.2f}  {e['status']}")
    (out / "report.txt").write_text("\n".join(lines) + "\n")
    return final, reg, S
