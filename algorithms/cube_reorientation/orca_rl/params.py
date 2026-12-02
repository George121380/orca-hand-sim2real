"""Hand parameters for simulation, read from the real2sim handoff package.

Measured (real2sim, unloaded): joint mapping (ticks <-> model qpos rad), usable ranges, servo delay,
firmware acceleration cap, peak speed, deadband and backlash. Everything else is NOT measured and
is given a nominal value plus a wide randomization range; `unmeasured` lists those explicitly.

Joint order used everywhere in orca_rl (16 finger joints, wrist excluded/locked):
spec order of assets/v1_right.json without 'wrist'.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKAGE = ROOT / 'params/hand_20261130'


def _model_path():
    """Palm-up v1 scene of orcahand/orca_sim (fetched by scripts/bootstrap.py at the pinned commit)."""
    env = os.environ.get('ORCA_SIM_MODEL')
    if env:
        return Path(env)
    for p in ROOT.parents:
        cand = p / '.upstream/orca_sim/src/orca_sim/models/v1/right_cube_orientation.mjcf'
        if cand.exists():
            return cand
    return ROOT.parents[1] / '.upstream/orca_sim/src/orca_sim/models/v1/right_cube_orientation.mjcf'


MODEL = _model_path()
JOINTS = ['thumb_mcp', 'thumb_abd', 'thumb_pip', 'thumb_dip',
          'index_abd', 'index_mcp', 'index_pip',
          'middle_abd', 'middle_mcp', 'middle_pip',
          'ring_abd', 'ring_mcp', 'ring_pip',
          'pinky_abd', 'pinky_mcp', 'pinky_pip']

# Floor on the per-joint encoder randomization: the mapping changed by up to ~9 deg / 14 % between the
# 22:20 handoff and the 23:32 independent review, so keep at least this much spread.
ENCODER_OFFSET_FLOOR_DEG = 2.5
ENCODER_SCALE_FLOOR = .04

# Servo numbers from the handoff README (identical across joints; ticks units).
SERVO_TICKS = dict(delay_s=.045, delay_range_s=(.030, .070), accel_ticks_s2=5000., accel_rel=.20,
                   vmax_rel=.15, deadband_ticks=3., backlash_ticks=5.)

# Not measured by real2sim: nominal value and randomization range. Units SI (joint space).
UNMEASURED = {
    'kp_nm_per_rad': dict(nominal=8.0, range=(4.0, 16.0),
                          note='servo position stiffness at the joint; 8 matches the unloaded replay (scripts/servo_check.py)'),
    'force_limit_nm': dict(nominal=0.30, range=(0.15, 0.60),
                           note='depends on the servo RAM torque limit used at deployment (default 10%)'),
    'joint_damping': dict(nominal=0.03, range=(0.015, 0.06),
                          note='MJCF default 0.1 lags the encoder by ~25 ms; cameras saw fingers within 20 ms of it'),
    'joint_armature': dict(nominal=0.001, range=(0.0005, 0.004), note='MJCF default 0.001'),
    'joint_frictionloss': dict(nominal=0.001, range=(0.0005, 0.02), note='MJCF default 0.001'),
    'object_friction': dict(nominal=0.8, range=(0.5, 1.2), note='measure with a tilt test after printing'),
    'object_mass_rel': dict(nominal=1.0, range=(0.7, 1.3), note='weigh the printed object'),
}


@dataclass
class HandParams:
    joints: list
    lower: np.ndarray            # usable range, model qpos rad (intersected with the model range)
    upper: np.ndarray
    rad_per_tick: np.ndarray     # |slope|
    offset_rad: np.ndarray       # signed mapping offset (ticks -> rad)
    slope_signed: np.ndarray
    accel: np.ndarray            # rad/s^2, nominal
    vmax: np.ndarray             # rad/s, nominal
    deadband: np.ndarray         # rad
    backlash: np.ndarray         # rad (full width)
    delay_s: float
    delay_range_s: tuple
    accel_rel: float
    vmax_rel: float
    encoder_offset_rad: np.ndarray   # suggested randomization half-width
    encoder_scale_rel: np.ndarray
    confidence: list
    unmeasured: dict = field(default_factory=lambda: json.loads(json.dumps(UNMEASURED)))
    source: dict = field(default_factory=dict)

    def to_json(self):
        out = {}
        for k, v in asdict(self).items():
            out[k] = v.tolist() if isinstance(v, np.ndarray) else v
        return out

    def ticks_to_rad(self, joint, ticks):
        i = self.joints.index(joint)
        return self.slope_signed[i] * np.asarray(ticks, dtype=float) + self.offset_rad[i]

    def rad_to_ticks(self, joint, rad):
        i = self.joints.index(joint)
        return (np.asarray(rad, dtype=float) - self.offset_rad[i]) / self.slope_signed[i]


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(package=DEFAULT_PACKAGE, model_ranges=None) -> HandParams:
    """Read joint_mapping.json and per_joint_response.csv; model_ranges = {joint: (lo, hi)} to clip."""
    package = Path(package)
    mapping_path = package / 'joint_mapping/joint_mapping.json'
    response_path = package / 'actuator_response/per_joint_response.csv'
    mapping = {j['joint'].replace('right_', ''): j for j in json.loads(mapping_path.read_text())['joints']}
    response = {r['joint'].replace('right_', ''): r for r in csv.DictReader(response_path.open())}
    lo, hi, rpt, off, slope, acc, vmax, eo, es, conf = ([] for _ in range(10))
    for name in JOINTS:
        mj = mapping[name]
        a = mj['rad_per_tick'] * mj['usable_ticks'][0] + mj['offset_rad']
        b = mj['rad_per_tick'] * mj['usable_ticks'][1] + mj['offset_rad']
        l, h = sorted((a, b))
        if model_ranges is not None:
            ml, mh = model_ranges[name]
            l, h = max(l, ml), min(h, mh)
        lo.append(l); hi.append(h)
        rpt.append(abs(mj['rad_per_tick'])); off.append(mj['offset_rad']); slope.append(mj['rad_per_tick'])
        rr = response[name]
        acc.append(float(rr['accel_limit_rad_s2'])); vmax.append(float(rr['peak_speed_rad_s']))
        rnd = mj.get('suggested_randomization', {})
        eo.append(np.deg2rad(max(rnd.get('offset_deg', 3.0), ENCODER_OFFSET_FLOOR_DEG)))
        es.append(max(rnd.get('scale_pct', 5.0) / 100, ENCODER_SCALE_FLOOR))
        conf.append(mj.get('status', ''))
    rpt = np.array(rpt)
    return HandParams(
        joints=list(JOINTS), lower=np.array(lo), upper=np.array(hi), rad_per_tick=rpt,
        offset_rad=np.array(off), slope_signed=np.array(slope),
        accel=np.array(acc), vmax=np.array(vmax),
        deadband=SERVO_TICKS['deadband_ticks'] * rpt, backlash=SERVO_TICKS['backlash_ticks'] * rpt,
        delay_s=SERVO_TICKS['delay_s'], delay_range_s=SERVO_TICKS['delay_range_s'],
        accel_rel=SERVO_TICKS['accel_rel'], vmax_rel=SERVO_TICKS['vmax_rel'],
        encoder_offset_rad=np.array(eo), encoder_scale_rel=np.array(es), confidence=conf,
        source=dict(package=str(package), mapping_sha256=_sha(mapping_path),
                    response_sha256=_sha(response_path), created=json.loads(mapping_path.read_text()).get('created')))


def main():
    import argparse
    import mujoco
    ap = argparse.ArgumentParser(description='Print / save resolved hand parameters')
    ap.add_argument('--package', default=str(DEFAULT_PACKAGE))
    ap.add_argument('--save')
    a = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(str(MODEL))
    ranges = {j: tuple(m.joint('right_' + j).range) for j in JOINTS}
    p = load(a.package, ranges)
    for i, j in enumerate(p.joints):
        print(f'{j:12s} usable [{np.rad2deg(p.lower[i]):7.1f}, {np.rad2deg(p.upper[i]):6.1f}] deg  '
              f'vmax {p.vmax[i]:4.2f} rad/s  acc {p.accel[i]:5.1f} rad/s2  backlash {np.rad2deg(p.backlash[i]):4.2f} deg  {p.confidence[i]}')
    if a.save:
        Path(a.save).write_text(json.dumps(p.to_json(), indent=1))


if __name__ == '__main__':
    main()
