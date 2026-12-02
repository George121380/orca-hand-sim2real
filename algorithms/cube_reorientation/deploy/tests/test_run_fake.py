"""Dry-run run.py end to end against a fake servo bus and a fake tracker (no hardware is opened).

  cd ~/cube_deploy && .venv/bin/python tests/test_run_fake.py
"""
import json
import struct
import time
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'tests'))
import run  # noqa: E402
from cube_deploy.core import load_constants  # noqa: E402
from fake_hand import FakeTracker, FakeTransport, dec  # noqa: E402

const = load_constants()
mp = {j['joint'].replace('right_', ''): j for j in json.loads(run.DEFAULT_MAPPING.read_text())['joints']}
start = {mp[j]['servo_id']: int(np.mean(mp[j]['usable_ticks'])) for j in const['joints']}
start[17] = 3592
settled = const['settled_start']['randomize_0']
results = {}


def fresh(fault=None):
    t = FakeTransport(dict(start), fault)
    run.FAKE.clear(); run.FAKE['transport'] = t
    run.FAKE['tracker'] = FakeTracker(settled['pos_mean'], settled['quat_mean'])
    return t


def regs(t, sid, a, n):
    return bytes(t.servos[sid].r[a:a + n])


def final_safe(t):
    """After every moving mode: torque off on all 17, torque limit 100."""
    return all(t.servos[s].r[40] == 0 and struct.unpack('<H', regs(t, s, 48, 2))[0] == 100 for s in t.servos)


# 1 check (read-only): must not write anything
t = fresh()
run.main(['check'])
results['check_no_writes'] = (len(t.log['writes']) == 0 and t.log['sync_writes'] == 0)

# 2 rest: moves to rest, holds, restores
t = fresh()
run.main(['rest', '--hold-seconds', '2'])
from cube_deploy.hand import HandIO  # noqa: E402
h = HandIO(const['joints'], run.DEFAULT_MAPPING, stop_margin=20)
rest_ticks = h.rad_to_ticks(const['rest'])
pos = np.array([dec(int.from_bytes(regs(t, s, 56, 2), 'little')) for s in h.ids])
results['rest_reached_max_err_ticks'] = int(np.abs(pos - rest_ticks).max())
results['rest_final_safe'] = final_safe(t)
results['rest_wrist_untouched'] = not any(w[0] == 17 and w[1] == 40 and w[2] != b'\x00' for w in t.log['writes'])

# 3 shadow: torque must never be enabled, no goal streaming
t = fresh()
m = run.main(['shadow', '--seconds', '2', '--yes'])
results['shadow_never_torque'] = (not t.log['torque_on_ever']) and t.log['sync_writes'] == 0
results['shadow_overruns'] = m.get('overruns')

# 4 live: 4 s, primitive task, static fake cube (no success expected), clean finish
t = fresh()
m = run.main(['live', '--seconds', '4', '--auto-start', '1', '--prims', 'yaw_plus'])
results['live_meta'] = {k: m.get(k) for k in ('reached', 'seconds', 'overruns', 'abort')}
results['live_sync_writes'] = t.log['sync_writes']
results['live_final_safe'] = final_safe(t)
tl_writes = [struct.unpack('<H', w[2])[0] for w in t.log['writes'] if w[1] == 48 and len(w[2]) == 2]
results['live_torque_limits_written'] = sorted(set(tl_writes))

# 5 live with an over-temperature fault after ~1.5 s of policy: must abort and restore
T0 = [None]


def hot(s):
    if s.r[40] and T0[0] is None:
        T0[0] = time.monotonic()
    if T0[0] and time.monotonic() - T0[0] > 3.0 and s.sid == 9:
        s.r[63] = 70


t = fresh(hot)
m = run.main(['live', '--seconds', '10', '--yes'])
results['fault_abort'] = m.get('abort')
results['fault_final_safe'] = final_safe(t)

# 6 cube guard: cube slides 40 mm off-centre at 1.0-2.0 s, back after -> hold, resume; then off for good -> give up
class DriftTracker(FakeTracker):
    def latest(self):
        c = super().latest(); el = time.monotonic() - self.t0 - self.t_go
        if self.t_go and (1.0 < el < 2.0 or el > 4.5):
            c["pos"] = c["pos"] + np.array([0.07, 0.0, 0.0])
        return c


t = fresh()
dt_ = DriftTracker(settled["pos_mean"], settled["quat_mean"]); dt_.t_go = 0
run.FAKE["tracker"] = dt_
orig_ctl_reset = run.Controller.reset
def _reset(self, *a, **k):
    dt_.t_go = time.monotonic() - dt_.t0      # drift clock starts when the policy starts
    return orig_ctl_reset(self, *a, **k)
run.Controller.reset = _reset
m = run.main(["live", "--seconds", "12", "--yes", "--prims", "yaw_plus"])
run.Controller.reset = orig_ctl_reset
logdir = sorted((HERE / "runs").glob("live-*"))[-1]
ev = [e["msg"] for e in json.loads((logdir / "events.json").read_text())["events"]]
results["guard_events"] = [e for e in ev if "guard" in e]
results["guard_final_safe"] = final_safe(t)
results["guard_meta"] = {k: m.get(k) for k in ("seconds", "abort")}

print(json.dumps(results, indent=1))
ok = (results['check_no_writes'] and results['rest_reached_max_err_ticks'] <= 15 and results['rest_final_safe']
      and results['rest_wrist_untouched'] and results['shadow_never_torque'] and results['live_final_safe']
      and results['live_meta']['abort'] is None and results['live_sync_writes'] >= 70
      and 'temperature' in str(results['fault_abort']) and results['fault_final_safe']
      and any('back to the cupped' in e for e in results['guard_events']) and any('resumes' in e for e in results['guard_events'])
      and any('gives up' in e for e in results['guard_events']) and results['guard_final_safe'])
print('PASS' if ok else 'FAIL')
